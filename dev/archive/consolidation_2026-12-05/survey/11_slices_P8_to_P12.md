# Survey 11: the records of slices P8 to P12 (and the corewise plan update)

Surveyor: an agent, 2026-12-05, read-only. All 34 assigned files read: design notes, design reviews and handovers in
full; review rounds and responses for their verdicts, headings and anything deferred, disputed or explained (the
coordinator's change of depth, mid-survey). Paths are relative to `dev/graded_messages/implementation/` unless they
start with `dev/`, `t3toolbox/` or `tests/`. Facts about the code today were checked by `grep` / `git log` on
2026-12-05 (branch `graded-messages`), and are marked "(code today)".

**Private vocabulary used below** (defined once here):
- **the engine**: `t3toolbox/backend/sampling_variables.py`, whose function `sampling_variables(kind, frame, sample,
  want, ...)` computes any named "sample variable" of a T3 at a set of samples by walking a declared graph of rows; the
  per-site and per-sweep contractions are in `t3toolbox/backend/sampling_steps.py`. "Engine A to G" are slices P5 to
  P11, which built it. **The additive phase** = P5 to P11 (the engine built beside the old code, nothing rerouted).
- **row / route**: one declared way to compute a named variable, `Rule(name, step, reads, needs, carries_K, start)`.
  A name can have several route rows; the first whose `needs` are all present wins (**precedence**).
- **`needs` / `present`**: the arguments (or call-type tokens `'_manifold'`, `'_corewise'`, or `'held:Jp'`) a row
  requires / that a call has.
- **grades**: plain (`xi` leaf, `mu` left message, `nu` right message, `eta` the "hole", output `z`); **tilde** (the
  adjoint, seeded by the turned residual `w_tilde`; gradient blocks `V_tilde`, `H_tilde`, gradient `g`); **dot**
  (derivative along a direction; `Jp`); **tilde-dot** (both; the curvature product `Kp`).
- A **subscript names the frame store a sweep runs through**: `nu_L` is the right sweep through the left-orthogonal
  cores `L`; `eta_D` the hole in the `D` basis. A `T3Frame` is `(D, U, L, R)` (down/up Tucker, left/right TT).
- **frame form** of a direction = tangent variations `(V, H)`; **raw form** = core directions `(D_dot, L_dot)`.
- **`Jp`, `JtJp`, `Kp`**: Jacobian times direction; the Gauss-Newton product `Jᵀ(ω² J p)`; the curvature (two-hole)
  term of the exact Hessian along the lifted direction. **`Jp_norm_sq`** = `‖ω J p‖²`.
- **twins / `_jp_twins`**: private rows `'_Jp.<name>'` derived mechanically from the tilde rows, seeded by `Jp`
  instead of the residual, giving `JtJp` (P7's rule). **The twin path**: the names on that path (`_JP_PATHS`).
- **short node** (`_eta_tilde_top`, `_eta_D_tilde_dot_top`, ...): a private node holding only the "corner" slots of a
  jet variable that a readout needs (P6's device), instead of the full jet.
- **corewise call / corewise point**: a call on a 2-store `(B, G)` (a plain T3's cores; the engine binds `D = B`,
  `L = G`); **manifold call**: on a 4-store `T3Frame`.
- **kinds**: `probe`, `apply`, `entries`. **seed**: what starts the tilde grade (`w_tilde`, from the residual, or `Jp`).
- **stacks** `W` (samples), `K` (directions), `C` (frames), laid out `J + W + [K] + C + core`, `J` the jet axes.
  (Renamed `P` in M0: the records' strings `'JWKCi,...'` are `'PWKCi,...'` today.)
- **O-n / N-n**: open points and proposed names of `dev/graded_messages/PART1_PLAN.md` (sections 11.1 to 11.5).
  **O-12**: with both direction forms given, the public dot names are the raw form. **O-13**: names carrying a basis
  (`nu_L`, `eta_D_dot`, ...) are not accepted on a corewise call. **O-18**: "the engine checks what it needs to run,
  and nothing more". **O-22**: the transposes' residual and AD tests. **N16**: the argument-order rule (object,
  sample, residual, directions, `order`, sum flag).
- **rulings**: decisions by the coordinator (the orchestrator, Claude) between a design review and the build, logged
  in `LOG.md` (another surveyor's set) and summarized in each slice's "Design, settled before the build" paragraph of
  `PART1_PLAN.md`.
- **the gate**: `run_gate.sh` (full suite, module doctests, quickstart, doc pages, examples, Sphinx `-W`).
- **the bridge**: `tests/bridge/test_old_kernels_bridge.py`, a temporary test comparing the engine with the old
  kernels (deleted at K0, 2026-11-25).
- **the reference**: `t3toolbox/backend/sampling_definitions.py` (`sdef`), the by-definition (dense) module.
- **the second planned pause**: the maintainer's review stop after P11 (2026-11-20, 17:13 to evening).

## 1. Inventory

All 34 files were committed once each, on 2026-11-20 or 21, with the slice they describe (dates from `git log`).
No scripts, logs or data in this set: the reviewers' check scripts (`p8_check.py` ... `p12b_check.py`) and gate logs
lived in a scratchpad and are not in the repository.

| path | what it is | dates | status | disposition |
| --- | --- | --- | --- | --- |
| `P8_DESIGN_NOTE.md` | Implementer's design of Engine D: raw dots, tilde-dot grade, `Kp`, the corewise call | 2026-11-20 | RECORD | FOLD (corewise derivation, O-12 in practice) |
| `P8_DESIGN_REVIEW.md` | Review of P8's design: tilde-dot terms derived; corewise-direction options (a)/(b)/(c) | 2026-11-20 | RECORD | FOLD (why `core_directions` only) |
| `P8_HANDOVER.md` | What P8 built; 20 mutants; gate 1,734; memory rise to 13.4 GB | 2026-11-20 | RECORD | ARCHIVE |
| `P8_REVIEW_r1.md` | SIGN OFF; one minor (`assert` to `raise`); memory note | 2026-11-20 | RECORD | ARCHIVE |
| `P9_DESIGN_NOTE.md` | Apply and entries: seed at bond `d`, row blocks, `_deps`, scatter, zero names | 2026-11-20 | RECORD | FOLD (seed-at-bond-`d` fact; zero names) |
| `P9_DESIGN_REVIEW.md` | Review: math with tails, `_JP_PATHS` table, scatter with `keep_W`, split P9a/P9b | 2026-11-20 | RECORD | FOLD (zero-names reasoning) |
| `P9a_HANDOVER.md` | Apply kind built: row blocks, `_deps`, `close_step`, `start_node`; gate 1,755 | 2026-11-20 | RECORD | ARCHIVE |
| `P9a_REVIEW_r1.md` | SIGN OFF, no finding; probe graphs unchanged row for row | 2026-11-20 | RECORD | ARCHIVE |
| `P9b_HANDOVER.md` | Entries kind derived from apply; gather/scatter; first gate at `-n 2` | 2026-11-20 | RECORD | ARCHIVE |
| `P9b_REVIEW_r1.md` | NOT YET: `'w'` on entries must be the one-hot vectors | 2026-11-20 | RECORD | ARCHIVE |
| `P9b_RESPONSE_r1.md` | One-hot `'w'` built as an entries row | 2026-11-20 | RECORD | ARCHIVE |
| `P9b_REVIEW_r2.md` | SIGN OFF; `w` not a held slot (stated exception); a note for P11 | 2026-11-20 | RECORD | ARCHIVE |
| `P10_DESIGN_NOTE.md` | Stacks `W`/`K`/`C`, six unsummed literals, stack check, dtype matrix, test tiers | 2026-11-20 | RECORD | FOLD (test strategy for stacks) |
| `P10_DESIGN_REVIEW.md` | Review: the flattened-`W` gap in the oracle; maximal case per kind | 2026-11-20 | RECORD | FOLD (a testing lesson) |
| `P10_HANDOVER.md` | Built; first gate failed on the literal guard, two bodies; gate 1,782 | 2026-11-20 | RECORD | ARCHIVE |
| `P10_REVIEW_r1.md` | SIGN OFF, no finding | 2026-11-20 | RECORD | ARCHIVE |
| `P11_DESIGN_NOTE.md` | Uniform layout: entry/exit masks, `len_J` packing, covering design, sharding | 2026-11-20 | SUPERSEDED in part by K5 (packed only) and M0 (`J` to `P`) | FOLD (mask table) |
| `P11_DESIGN_REVIEW.md` | Review findings A (`N` mask), B (held masked), C (index check); infer layout | 2026-11-20 | RECORD | FOLD (why each mask exists) |
| `P11_HANDOVER.md` | Built; table of mask families load-bearing vs layered; gate 1,799 | 2026-11-20 | RECORD | FOLD (the mask-layer table) |
| `P11_REVIEW_r1.md` | NOT YET: entries index's leading `d`; layering judged sound | 2026-11-20 | RECORD | ARCHIVE |
| `P11_RESPONSE_r1.md` | Index `d` check on both layouts; docstring nits | 2026-11-20 | RECORD | ARCHIVE |
| `P11_REVIEW_r2.md` | SIGN OFF; additive phase closes | 2026-11-20 | RECORD | ARCHIVE |
| `PLAN_UPDATE_corewise.md` | Account of the plan change making corewise first-class (second pause) | 2026-11-20 | SUPERSEDED by `PART1_PLAN.md` head, 11.1, 11.5 and `TARGET_DECISIONS.md` l. 728-761 | ARCHIVE |
| `PLAN_UPDATE_corewise_REVIEW.md` | Critic r1 NOT YET: the optimizer bridge must go through the geometry | 2026-11-20 | RECORD | ARCHIVE (reasoning is in plan N47) |
| `PLAN_UPDATE_corewise_RESPONSE_r1.md` | Writer takes all six points | 2026-11-20 | RECORD | ARCHIVE |
| `PLAN_UPDATE_corewise_REVIEW_r2.md` | AGREED; tied gradient is the group mean, not the sum | 2026-11-20 | RECORD | ARCHIVE (folded into N47) |
| `P12_DESIGN_NOTE.md` | Backend functions as one engine call each; residual with `K`; bridge rewiring | 2026-11-20 | RECORD | FOLD (function-to-engine-call table) |
| `P12_DESIGN_REVIEW.md` | Review: held-`Jp` contract and its conditions; razor checks; plan-tidy blocker | 2026-11-20 | RECORD | FOLD (held-`Jp` contract) |
| `P12a_HANDOVER.md` | Ragged functions on the engine; `held:Jp` route; 21 malformed inputs; gate 1,816 | 2026-11-20 | RECORD | ARCHIVE |
| `P12a_REVIEW_r1.md` | NOT YET: direction core-size check; residual-with-`K` tests | 2026-11-20 | RECORD | ARCHIVE |
| `P12a_RESPONSE_r1.md` | Both done; full gate re-run | 2026-11-20 | RECORD | ARCHIVE |
| `P12a_REVIEW_r2.md` | SIGN OFF; MemAvailable 2.6 GB "worth watching" | 2026-11-20 | RECORD | ARCHIVE |
| `P12b_HANDOVER.md` | Uniform twins' signatures, `*_corewise_tangent`, Hessian flag; gate 1,824 | 2026-11-20/21 | RECORD (its mirroring superseded by K5) | ARCHIVE |
| `P12b_REVIEW_r1.md` | SIGN OFF | 2026-11-21 | RECORD | ARCHIVE |

## 2. What was done

All on 2026-11-20 unless stated; one implementer agent, one reviewer agent, the coordinator (Claude) ruling between
steps. Each slice: design note, design review, rulings, build, handover with a mutation pass, review rounds, gate,
commit. Environment of every gate: python 3.11.15, numpy 2.4.6, jax 0.10.2; reviewers also ran the floor env `tttt`
(py3.9, numpy 1.22, jax 0.4.30).

**Suite counts at each gate** (P7 had 1,722):

| Slice | Commit (time) | Suite passed | Subtests | Module doctests | Suite time | Workers | Lowest MemAvailable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P8 | `c0bae86b` (06:33) | 1,734 | 76,616 | 314 | 1,258 s | `-n 3` | 1.9 GB (peak RSS sum 13.4 GB) |
| P9a | `81e1174a` (07:59) | 1,755 | 80,852 | 314 | 1,367 s | `-n 3` | 1.56 GB |
| P9b | `9c8bab25` (09:21) | 1,770 (1,771 after r1) | 81,705 | 314 | 1,804 s | `-n 2` | 4.14 GB |
| P10 | `fcb20bcd` (14:15) | 1,782 | 87,350 | 314 | 1,870 s | `-n 2` | 3.81 GB |
| P11 | `e34f7ca7` (17:13) | 1,799 | 89,969 | 315 | 1,936 s | `-n 2` | 3.69 GB |
| P12a | `5905b733` (22:49) | 1,816 | 90,237 | 324 | 2,109 s | `-n 2` | 2.56 GB |
| P12b | `df7422eb` (11-21, 00:21) | 1,824 | 90,351 | 327 | 2,063 s | `-n 2` | 3.93 GB |

Every gate also passed: quickstart, 48 doc pages, 14 examples, Sphinx with 0 warnings; 5 skipped and 1 xfailed
throughout.

### P8, Engine D: raw dots, the tilde-dot grade, `Kp`, the corewise point (05:12 to 06:33)
- `sampling_steps.py`: a section "The tilde-dot grade (5.4)": `xi_tilde_dot_step`, `mu_tilde_dot_step` and
  `nu_tilde_dot_step` (six terms each), `eta_tilde_dot_step`, `eta_tilde_dot_top_step` (the short node; one new
  literal `'JWCa,KCaib,JWCb->WKCi'`, 32 strings in `STRINGS` of `tests/_jet_contract_cases.py`), `V_tilde_dot_step`,
  `H_tilde_dot_step` (nine readouts). The raw dots reuse P7's dot steps.
- `sampling_variables.py`: raw dot rows `xi_dot`, `mu_dot`, `_raw.nu_L_dot`, `_raw.eta_D_dot` (need
  `core_directions`); O-12 route rows; a raw route for `Jp`; the tilde-dot rows and `Kp`; `nu_L_tilde`,
  `eta_D_tilde`, `_eta_D_tilde_top`; `_read_K` (one `K` checked on `V`, `H`, `D_dot`, `L_dot`); the corewise point
  (`_corewise` derivation, `_COREWISE_RENAME`, `_jp_twins` taking the call type); `_GRAPHS` keyed `(kind, call)`:
  56 manifold rows, 41 corewise; `_DIRECTION_MASKS`; inputs `D_dot`, `L_dot`; `HeldVariables` 40 slots.
- Tests: new `tests/test_sampling_corewise.py` (8); additions in `test_sampling_variables.py`,
  `test_sampling_graph.py`, `test_held_variables.py`, `test_sampling_identities.py` (`TestTheTwoFormsOfADirection`),
  the bridge (`test_Kp_against_the_old_corewise_hessian`), `test_dispatch.py`, `test_jax_absent.py`. Verified by
  script first (worst 1.6e-15; bridge 6.5e-16). 20 mutants killed; the "`needs` not rewritten" mutant was first
  equivalent, then killed by a synthetic surviving row (`P8_HANDOVER.md` §1).
- Review: r1 SIGN OFF (`Kp` against the reviewer's own dense second derivative, 8.8e-15). One minor: the import-time
  invariants were `assert`s; changed to `raise RuntimeError` (code today: `sampling_variables.py:719`). Memory note:
  P8's own files peak at 0.68 GB, so the rise to 13.4 GB was the workers together (`P8_REVIEW_r1.md`).

### P9 design, then the split (07:00 approx.)
- `P9_DESIGN_NOTE.md` proposed apply and entries together and offered a split; the review agreed (P9a apply, P9b
  entries; `P9_DESIGN_REVIEW.md` §7). Ruled by the coordinator; the plan's P9 paragraph records "P9 is split in two
  commits".

### P9a, Engine E: the apply kind on both call types (to 07:59)
- `sampling_steps.py`: `nu_step` and `eta_step` carry `K` on the right side (strings already in `STRINGS`; the plain
  literals left the source); new `eta_top_step`, `eta_dot_top_step`, `V_top_step`, `H_readout_step`; every whole step
  takes `kind` (private `_modes`); `close_step` (sums bond `d` over its last axis); `start_node`.
- `sampling_variables.py`: rows split into blocks `_PLAIN_ROWS`, `_RESIDUAL_ROWS`, `_DOT_ROWS`, `_DOT_SUM_ROWS`, and
  per kind (`_PROBE_*`, `_APPLY_*`); `_PROBE_ROWS` row for row the P8 graph (checked against `HEAD`, 97 rows);
  `_deps(rule)`; `_JP_PATHS` (one table keyed `(kind, call)`, replacing `_JP_PATH` and `_JP_PATH_COREWISE`);
  `_corewise(rows, kind)` and new `_manifold(rows, kind)`; four graphs (probe 56/41, apply 49/35); `_ZERO_NAMES`
  and `_ZERO_REASON`; private `_names(kind, call)`; `_KIND_SHAPES`. Two doctest examples in the engine docstring.
- Tests: new `tests/test_sampling_apply.py` (13), graph tests (6), bridge `TestTheApplyKind`, a jit test. 20 mutants
  killed (two equivalent first, then killed by synthetic rows).
- Review: r1 SIGN OFF, no finding (dense value, gradient, `Jp`, `Kp` on a frame with tails at both ends, 8.5e-15).

### P9b, Engine E: the entries kind (to 09:21)
- `sampling_steps.py`: `xi_gather_step` (a slice `B[..., index]`), `V_scatter_step(eta, index, D, keep_W=False)`
  (scatter-add; `keep_W=True` written for P10, not yet wired), `w_one_hot_step` (round 1).
- `sampling_variables.py`: `_entries(rows)` derives entries from apply by `_ENTRIES_STEPS` (`xi_step` and
  `xi_dot_step` to the gather, `V_top_step` to the scatter), `_ENTRIES_SIZED`, `_ENTRIES_FULL` (short nodes replaced by
  full nodes); `_ENTRIES_OWN_ROWS = ('w',)`; `'index'` in `_ARGUMENTS`, `_INTEGER_ARGUMENTS`; six graphs (entries
  46/33); the `NotImplementedError` for an unbuilt kind removed.
- Tests: new `tests/test_sampling_entries.py` (11), a derivation test, bridge `TestTheEntriesKind` (incl. "entry 120's
  migration": the old entries derivatives against the apply kind at one-hot jets), a jit test with repeated traced
  indices. 12 mutants killed.
- The gate moved to `-n 2` (see §4, the memory rule).
- Reviews: r1 NOT YET for the coordinator's ruling that `'w'` on entries is the one-hot vectors (not the integer
  index); response built it as a row `w_one_hot_step(index, D)`; r2 SIGN OFF, noting `w` is the one stated exception
  to "every public computed variable is a held slot".

### Paused by the maintainer mid-P10 (11:31 to early afternoon)
For a meeting (`LOG.md`, "Paused by the maintainer mid-P10"; outside this set). The P10 gate was allowed to finish.

### P10, Engine F: the stacks, unsummed blocks, the dtype matrix (to 14:15)
- `sampling_steps.py`: the six readout steps take a static `keep_W` and have two bodies each (six new `'->WKC...'`
  literals; 38 strings).
- `sampling_variables.py`: `sum_over_samples` read (`_Setting.keep_W`), passed only to block rows (`_is_block`, from
  the shape table), joins the memo key; `_check_stacks(setting, stores, sample, Vc)` (removable); docstring "The
  stacks".
- Tests: new `tests/test_sampling_stacks.py` (11, 30.4 s single-process): the stack matrix (54 calls, covering design
  against the unstacked engine with `W` flattened), a maximal case per kind, a held stacked variable, the unsummed
  tier, a thin reference anchor, `TestTheStackCheck`, the dtype matrix on four backends. Counts in the
  jet-contract, sharding and interpreter tests follow (interpreter strings 24 to 30). 13 mutants killed (the `keep_W`
  grid mutant first survived on a square `W`; the test moved to `W = (2, 3)`).
- An earlier gate failed (26 failures in `test_contractions_interpreter.py`): the first build passed the chosen
  literal by name, against the guard that every jet literal is the first argument of its `jet_contract` call. Fixed
  by two bodies per step.
- Review: r1 SIGN OFF, no finding.

### P11, Engine G: the uniform layout, sharding over `W` (to 17:13); the additive phase closes
- `sampling_variables.py`: structures read by layout then count; mask families (`_families`), one entry table
  `_UNIFORM_MASKS`, `_masked`, `_mask_variable`, `_SIZE_MASKS`, `_STORE_FAMILY` (start masks), exit masking of every
  output; the engine packs a ragged sample (`pack_if_ragged(..., len_J=len(order))`); `_uniform_index`; the entries
  index's leading `d` check (round 1); `_check_stacks` uniform branch; `get_backend(uniform, ...)` with `xmap`/`xscan`;
  the uniform `NotImplementedError` removed; docstring "The uniform layout".
- `sampling_steps.py`: the whole steps infer the layout from their operands (no `layout` static).
- `ut3_operations.py`: `pack_vectors(..., len_J=0)`, `pack_if_ragged(..., len_J=0)` (N41) with a doctest.
- Tests: new `tests/test_sampling_uniform.py` (15 with round 1: 81 uniform calls with 1e3 garbage in every masked
  slot, maximal cases, packed jet zeros, held garbage, the index, `TestKpAtTTSlack` with two permanent negative
  controls, the stack check's uniform branch); `test_dispatch.py` (jitted uniform engine; jaxpr the same size at
  `(2,)` and `(6,)`; an eager second call compiles nothing); `test_contractions_sharding.py`
  (`TestTheEngineShardsOverW`, four programs, no all-gather). 23 implementer mutants; 26 reviewer mutants over two
  rounds (one, `one_hot_not_packed`, survived round 1).
- Reviews: design review findings A, B, C adopted; r1 NOT YET (index's leading `d`: a uniform leading 1 broadcast to
  `T[i, i, i]` silently; a ragged leading 4 silently cut since P9b; and the surviving mutant); r2 SIGN OFF. Round 1
  ran no gate, "as ruled".

### The second planned pause and the corewise plan update (17:13 to 19:51)
- The maintainer's answers are in `dev/graded_messages/TARGET_DECISIONS.md` l. 728-761 (outside this set; used here
  for attribution): see §4.
- `PLAN_UPDATE_corewise.md` (writer: the implementer; critic: the reviewer) edited only `PART1_PLAN.md`: 173 lines
  inserted, 19 changed. Critic r1 NOT YET (four findings, all taken), r2 AGREED with one amendment folded in (the
  tied gradient is the group mean). Commits `34b2aed6` (19:19), `f0d352dc` (19:19, "the corewise call takes
  core_directions only" confirmed), `0710c3c6` (19:51, O-48 decided `_corewise_tangent`).

### P12 design (to 19:57, `e2623c75`)
- `P12_DESIGN_NOTE.md` written against `0710c3c6`. The design review found a blocker in the coordinator's
  uncommitted plan tidy: it deleted `PART1_PLAN.md` sections 11.3 and 11.4 (names N31 to N42, some already in code);
  restored verbatim in P12a. Split ruled: P12a ragged plus the engine change, P12b uniform plus the new functions.

### P12a: the ragged backend sampling functions on the engine (to 22:49)
- Engine: a second `JtJp` route needing `'held:Jp'` (`_HELD_JP`), `K` read off a held `Jp`; `_check_stacks` gains the
  ragged mode-size check (`w[i].shape[-1] == N_i`) and, in round 1, the core sizes of `V`, `H`, `Vc`, `D_dot`,
  `L_dot` against the stores.
- `probing.py`, `apply.py`, `entries.py`: 15 functions, each one engine call, merged signatures (N16), `order=()`
  (none for entries), `sum_over_samples=True` on the transposes; the three ambient transposes take
  `(sample, [shape,] residual, sum_over_samples=False)`. Each has a doctest. Old kernels untouched.
- `ut3_sampling.py`, `utv_sampling.py`: bodies only, now calling the engine on full uniform `.data`.
- Call sites: `backend/fitting.py` (plain kinds' `point_forward`), `tucker_tensor_train.py`, `manifold.py`; the
  frontend keeps `sum_over_probes=False`, passing `sum_over_samples=sum_over_probes` until P13.
- Tests: new `tests/test_sampling_functions.py` (15 after round 1, incl. `TestTheCoreSizesOfTheDirections`,
  `TestAResidualWithAStack`); the bridge's order-0 rows rewired to old code under a guard `old_side()` that patches
  the engine to raise; call sites moved in `test_dispatch`, `test_manifold`, `test_from_sweep_reuse`,
  `test_probe_derivatives`, `test_curvature`, `test_uniform_curvature`, `test_uniform_probing`; some bitwise
  comparisons relaxed to rounding (1e-13, 1e-12 relative). 17 mutants killed.
- First gate: 1 failure (`test_the_rename_table` pinned `JtJp` to one route), fixed; r1 required a full re-run.
- Reviews: r1 NOT YET (the coordinator-ruled core-size check; tests of a residual with `K` on the corewise
  transposes, three surviving mutants; a nit; a record for P20); r2 SIGN OFF.

### P12b: uniform twins, the corewise tangent, the Hessian's flag (to 2026-11-21 00:21)
- New `t3_{probe,apply,entries}_corewise_tangent(x, ww | index, core_directions, order=())` (N43): one engine call
  wanting `Jp` on the corewise point; no sum flag; doctest of Euler's identity `J x = 2d z`.
- The three corewise Hessians gain `sum_over_samples=True`.
- Uniform twins with merged signatures (18 functions incl. `ut3_*_corewise_tangent`); probe outputs mirror the
  sample's form (ragged in, tuple out); a `Vectors` alias in signatures. Call sites in
  `uniform_tucker_tensor_train.py`, `uniform_manifold.py`, `backend/uniform_fitting.py`.
- Tests: `TestTheCorewiseTangent` (numpy dense oracle first, bitwise against the old substitution, adjoint pair,
  structural step count: 9 rows each once), `TestTheCorewiseHessianFlag`, `TestAgainstAutomaticDifferentiation`
  (`jax.jvp`, `jvp(grad)`), `TestTheUniformTwins` (18 twins, garbage, exact zero padding), signatures, a dispatch test
  jitting every function. 15 implementer mutants, 5 reviewer mutants, all killed.
- Review: r1 SIGN OFF.

### What later arcs changed in what these slices built (code today)
- **M0** (`64465d8b`): the jet group letter `J` became `P`; `len_J` became `len_P`; input jet sizes `F_in`.
- **K0** (`282b46a9`, 2026-11-25): the old sampling kernels deleted (`backend/sampling_derivatives.py`, 161 names),
  with the bridge test and the old plain-kind two-hole control: the P20 deletion done early.
- **K5** (`9bf45937`, 2026-12-04): "the uniform backend takes packed only": the uniform engine and the 19 uniform twins
  refuse a ragged sample, index, data, weight or direction; masking by `where(mask, x, 0)` instead of multiplying;
  `is_packed`, `pack_if_ragged`, `pack_sample` deleted; `pack_vectors` now in `backend/packing.py`; new public
  `sampling_variables.frame_padded_width`; `test_sampling_uniform.py` moved to the slow tier; the `Vectors` alias is
  gone.

## 3. The design as it stands

Each item is what these records established, checked against the code where marked; "superseded" notes say what a
later arc changed.

### 3.1 The engine's graph
- **Rows, routes, precedence.** A variable may have several route rows; a call takes the first whose `needs` are all
  in `present`. Call types are `present` tokens (`'_manifold'`, `'_corewise'`), not fields (`P8_HANDOVER.md` §3.2).
- **Each row declares its start** (`'ones'`, `'zeros'`, or a node name; P6 ruling). A start node is not a read
  (reads are sliced per site), so **`_deps(rule)` = reads plus a start node**, and every graph walk uses it: the
  closure, the last-read drop, the dtype count, the corewise drop and both renames (`P9_DESIGN_NOTE.md` §2,
  `P9a_HANDOVER.md` §1). `start_node(node, size)` is the node times the closing ones of the sweep's end bond.
- **Rows in shared blocks** (`_PLAIN_ROWS`, `_RESIDUAL_ROWS`, `_DOT_ROWS`, `_DOT_SUM_ROWS`) plus each kind's own;
  apply is built, entries is derived from apply by a declared step table, the corewise graph of each kind is derived
  from its manifold graph. **Six graphs**, `_GRAPHS[(kind, call)]`: probe 56/41 rows, apply 49/35, entries 46/33
  (P9b; P12a added a second `JtJp` row to each).
- **One table of twin paths**, `_JP_PATHS[(kind, call)]`, each in its graph's own names; an import-time check that
  every path name is made by its graph (P9 review §2). Entries' twin path goes through the full `eta_tilde` (no short
  nodes at `order = ()`).
- **Import-time invariants raise `RuntimeError`, never `assert`** (P8 review minor; P9 ruling).
- **Whole steps** (acting on whole variables: `r`, `f`, `w_tilde`, `g`, `close_step`, ...) all take `kind` as a
  static string; since P11 they infer ragged/uniform from their operands (no `layout` flag; the library's dispatch
  convention, `docs/contributor/uniform_polymorphism.md`).
- **One step function per operation, reused with different arguments** ("the maintainer's rule: no extra step
  function when it does the same thing with different arguments", `P9_DESIGN_NOTE.md` §0; source of the rule not
  given in this set).

### 3.2 The two forms of a direction (O-12) and the one `K`
- With `variations` (frame form) and `core_directions` (raw form) both given: the public `nu_L_dot` and `eta_D_dot`
  are the raw form (raw route rows first); `Jp`, `Jp_norm_sq` and `JtJp` read the private frame nodes
  `_frame.*`; `Kp` reads the raw nodes `_raw.*`. Both families run once each.
- **`Jp` has a raw route** after the frame route: `z_term(_raw.eta_D_dot, D) + z_term(eta_D, D_dot)`, the derivative
  of `z` at the base point (`subtree_gauge_check.py`'s `Jp_base`); on a manifold call reached only without
  `variations`. Apply's raw `Jp` is `close_step` of `mu_dot`.
- **`JtJp` is unreachable from `core_directions` alone on a manifold call**: its blocks are the frame's, so seeding
  them from a raw `Jp` would give a mixed product `J_frameᵀ(ω² J_raw p)` with no use (`P8_DESIGN_REVIEW.md` §2).
- **One `K` per call**, read off `V[0]` (or `D_dot[0]`, or since P12a a held `Jp`), shared by `V`, `H`, `D_dot`,
  `L_dot`: the exact Hessian pairs element `k` of a direction with element `k` of its lift. A mismatch is a
  structural `ValueError` naming the operand and where `K` was read.

### 3.3 The corewise point
- A ragged 2-store frame `(B, G)` (uniform: `(B, G, shape, masks)`) is a corewise call: `D = B`, `L = G`; there is no
  `U` or `R`. Sizes `rR`, `rL` come from `G`, `nU`, `nD` from `B`.
- **Its graph is derived at import** (`_corewise(rows, kind)`): drop every row that reads `U`, `R`, `V`, `H`, `Vc`, a
  `_frame.*` node or a dropped name (transitively, by `_deps`), or needs `'_manifold'`; rename names, reads, starts
  AND `needs` by `_COREWISE_RENAME` (`nu_L`→`nu`, `eta_D`→`eta`, their tilde/dot/tilde-dot forms, the `_raw.*` and
  short nodes, `'variations'`→`'core_directions'`); then add the twins through the renamed path. Two invariants
  raise: a rename never lands on a surviving name; every twin-path name exists. A reachability loop at import reaches
  every public corewise name. The corewise routes of `V_tilde` and `H_tilde` are manifold-graph rows needing
  `'_corewise'`, placed first, renamed into the corewise `g`.
- **Consequences, by construction:** each sweep runs once (one `nu`, through `G`); the basis names (`nu_L`,
  `eta_D_dot`, `xi_U_dot`, `mu_R_dot`) are unknown names on a corewise call (O-13); the corewise-only public names
  (`nu_dot`, `eta_dot`, `nu_tilde_dot`, `eta_tilde_dot`) are held slots (40 slots at P8).
- **The direction on a corewise call is `core_directions` only; `variations` raises** ("a corewise point has one form
  of a direction, the raw one: pass it as core_directions"). Reason: at the frame `(B, G, G, G)` the frame form is the
  raw form, and accepting both would run two identical raw families. **The least-squares oracle maps it**: on a
  corewise frame it passes the direction as `core_directions`, telling the call type from the frame's structure
  (code today: `backend/fitting.py:670`, which also accepts `variations` there and raises only if both are given and
  differ).

### 3.4 The tilde-dot grade and `Kp`
- A tilde-dot variable sums over the place of the direction (carry, leaf, or core) and of the seed (carry or leaf):
  six terms per sweep step (`mu_tilde_dot`, `nu_L_tilde_dot`, `eta_D_tilde_dot`); `xi_tilde_dot` is `D_dot` applied to
  the seed (`K` on the core, not the seed); `H_tilde_dot` is nine readouts (the tilde and the dot each on one of
  `mu`, `xi`, `nu_L`); `V_tilde_dot` is the corner of `V_term(eta_D_tilde_dot, w) + V_term(eta_D_dot, w_tilde)`
  through a short node. `Kp = g_step(V_tilde_dot, H_tilde_dot)`. The raw tilde-dot rows have no twins (`Kp` is seeded
  by the residual only). Table of the six terms: `P8_DESIGN_REVIEW.md` §1.
- **Cost of the short node**: on a line input, 12 readouts per site against `6(n + 1)` contractions; parity with the
  old two-hole kernel expected, not measured (§5).
- **Bridge conversion** (verified, now historical since K0): the old `corewise_hessian` is the Hessian of
  `Σ_t <c_t, t! z_t>`; given `c_t = ω_t² r_t / t!` in forward order it equals `Kp`.

### 3.5 Apply and entries
- **The seed sits on the ones that close bond `d`.** So the right sides and trunks of the tilde grade are the plain
  recurrences started from `s ⊗ ones` (`nu_tilde = nu_step` from `start_node(w_tilde)`, `eta_tilde = eta_step`), and
  the left sides and leaves have no tilde: `xi_tilde`, `mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot` are zero for apply
  and entries (`P9_DESIGN_NOTE.md` §0; `SAMPLE_VARIABLES.md` 5.3). `nu_tilde` equals the jet product `w_tilde · nu`.
- **The zero names are not on apply's and entries' graphs**: asking for one raises an "unknown variable" error whose
  message says it is zero there and why (`_ZERO_NAMES`, `_ZERO_REASON`). To switch to zero rows: delete the entry and
  add four rows. No public reader of a call's names; the private `_names(kind, call)` serves the unknown-name check
  and a test against the reference's names.
- **`close_step` sums the end bond** (a sum, not a squeeze: with tails `rL_d ≠ rR_d`): `z` closes `mu[d]` with
  `rL_d` ones, `Jp` closes `mu_R_dot[d]` with `rR_d` ones (the tangent's right boundary is the `R` store's).
- **Entries is apply at `order = ()` with three step substitutions**: the gather `B[..., index]` (a slice, no
  contraction) for the leaves, a **scatter-add** for `V` (`np.add.at` / `.at[index].add`, duplicates added; memory
  `W × n`, not the one-hot product's `W × N`; `N` read off `D`), and no short nodes. No reshape: `W` is never
  flattened.
- **`'w'` means its definition**: for entries, the one-hot vectors `e_index`, a row `w_one_hot_step(index, D)` built
  only when wanted, in the result dtype (`jets.index_to_one_hot` semantics: a numpy index out of `[-N, N)` raises
  `IndexError`); for probe and apply, the sample as given. `w` is **not** a `HeldVariables` slot, the one stated
  exception to "every public computed variable is a slot".
- **`index`** is `(d,) + W`, integer, neither counted for the dtype nor cast. Its leading axis must be `d` on both
  layouts (P11 round 1), a check outside the removable `_check_stacks` (it is the sample's length).
- **A `Vc` given to apply or entries** is read by nothing and accepted silently, like any unread argument; "`Vc` is
  read only by the probe kind's `z`".

### 3.6 Stacks and `sum_over_samples`
- Every variable is laid out `J + W + [K] + C + (edge,)`; a block `[W] + [K] + C + core`. Each stack is read once
  from one operand (`W` from `w[0]` or `index`, `C` from `D[0]`, `K` from a direction); the steps see only
  `GroupLengths`; nothing reshapes. Start values and the seed broadcast over any stack lengths.
- **`sum_over_samples=False` touches only the core-shaped outputs** `g`, `JtJp`, `Kp` (blocks keep `W` first);
  `z`, `r`, `Jp` and the edge variables are always per sample; `f`, `r_block_sumsq`, `Jp_norm_sq` always summed.
  `f` keeps `C`; `Jp_norm_sq` keeps `K + C`; `r_block_sumsq` sums `C` too (the weight's shape). Confirmed by the
  maintainer at the second pause as "aligned with his intent"; **the oracle does not ask for unsummed blocks**.
- **Six unsummed readout literals** (three `V`, three `H`; `K` is a group, so its placements are not extra strings).
  Each readout step has **two bodies** (`if keep_W:` and the summed one), because the interpreter test requires every
  jet literal to be the first argument of its `jet_contract` call (statically readable for the sharding and
  identifiability sweeps). `keep_W` goes only to block rows, read off the shape table, and joins the memo key.
- **The dtype rule** (O-11), proved by a matrix on four backends: counted are the arrays the closure reads plus held
  variables read or wanted; never the integer index or an unread argument; `use_jax` reads every array input.

### 3.7 Structural checks (kept by the maintainer)
- `_check_stacks` (exact tuple equality, never broadcast compatibility): `C` as the prefix of every store core and
  `Vc`; `W` after the jet axes of every `w[i]`; ragged `w[i].shape[-1] == N_i` (P12a); the trailing core axes of `V`,
  `H`, `Vc`, `D_dot`, `L_dot` against the stores (P12a round 1; padded sizes on uniform); uniform: every mask's `C`, the
  packed sample's `d` and `N`. Written as removable (one function, one call, one test class) while O-18 was open;
  **kept** at the second pause, with O-18 read to include "when the engine reads a group's size from one operand, it
  checks that every other operand carrying the group agrees". Reason throughout: a size-1 axis broadcasts silently in
  `einsum` into a wrong answer.
- `_read_K` (the `K + C` prefix of every direction) and the entries index's `d` sit outside `_check_stacks`.
- Not checked by the engine: `y`, the weight, the jet sizes (the `jets` checkers, the caller's, O-18); the point's own
  cores against each other (the frontend's `validate()`); values of any kind.

### 3.8 The uniform layout (P11; parts superseded by K5)
- **Structure by layout, then count**: ragged 2 or 4 elements; uniform 4 `(B, G, shape, masks)` or 6
  `(D, U, L, R, shape, masks)`; other counts raise naming the layout.
- **Mask families**: `down`, `up`, `left`, `right` (on a point, `up` the Tucker mask, `right` the TT one) and `N`, the
  shape mask from the static `shape`. Masks and `shape` are host numpy, static; a traced mask raises
  (`require_concrete_masks`); under `jit` a backend user passes the frame object (masks in `aux_data`) or closes over
  them.
- **Entry masks, one table `_UNIFORM_MASKS`**: stores with their own; `V`, `H`, `Vc` with the frame's variation masks;
  `D_dot`, `L_dot` with the **frame's** `D` and `L` masks, never the point's (at TT slack the point's are a strict
  superset and a padded direction slot would reach real slots: the one place masks are correctness, not hygiene);
  the shape mask on `N` for every Tucker-shaped input and the sample; probe's `y` on `N` (it reaches `f`); **held
  variables masked by their table** (a held `r` or `z` with garbage padding would otherwise change `f`).
- **Start values** carry ones on real bond slots only; **every output is masked on exit**. Result: every variable has
  exactly zero padding, not "don't care".
- **Which layers are load-bearing** (`P11_HANDOVER.md` §1 table, `P11_REVIEW_r1.md` §2): the stores', directions',
  `y`'s and held variables' masks are each load-bearing alone; the sample's `N` mask, the start masks and the exit
  masks are redundant with one another for real parts and are kept deliberately (one multiply each, fused under jit;
  the exit mask guarantees zero padding whatever a future step does). Permanent negative controls in
  `TestKpAtTTSlack` pin each layer alone.
- **The index on uniform**: a numpy index is checked against the real `N_i` (`IndexError`, as ragged); a negative
  index counts from `N_i`; a jax index is wrapped but not checked (out of range reads a zero column; documented).
- **Sites through `xmap`, sweeps through `xscan` (a real `lax.scan`), the jet terms with `over_orders='scan'`**: the
  compiled program does not grow with the order (jaxpr lines equal at `(2,)` and `(6,)`). Sharding over `W` works
  with no all-gather.
- **Packed jet zeros are coefficients, not padding** (O-45): input jets of different sizes per mode are brought to
  the largest size with zeros, the same polynomial; no mask on a jet axis.
- **Superseded by K5** (2026-12-04): the engine no longer packs a ragged sample (`pack_if_ragged` deleted; a ragged
  input to the uniform backend is refused with a message naming `packing.pack_vectors` / `pack_index`); masking is by
  selection `where(mask, x, 0)` (so `inf`/`nan` padding cannot leak), not multiplication. `len_J` is `len_P` (M0) and
  `pack_vectors` lives in `backend/packing.py`.

### 3.9 The backend sampling functions on the engine (P12)
- **Each backend function is one engine call**; nothing checked beyond the engine:

| Function | Engine call |
| --- | --- |
| `t3_<kind>(x, sample, order)` | want `z` on the corewise point |
| `tv_<kind>(frame, variations, sample, order)` | want `Jp` |
| `t3_<kind>_corewise_tangent(x, sample, core_directions, order)` | want `Jp` with `core_directions` on the corewise point (raw route); no sum flag |
| `tv_<kind>_transpose(frame, sample, residual, order, sum_over_samples=True)` | want `JtJp`, residual held as `Jp` |
| `t3_<kind>_corewise_transpose(x, sample, residual, ...)` | the same on the corewise point |
| `t3_<kind>_corewise_hessian(x, sample, residual, core_directions, order, sum_over_samples=True)` | want `Kp`, residual held as `r` |
| ambient transposes `(sample, [shape,] residual, sum_over_samples=False)` | (default does not sum) |

  Entries has no `order`.
- **The held-`Jp` contract** (P12a): `JtJp` has a second route needing `'held:Jp'` (in `present` only when `Jp` is
  held); `K` may be read off the held `Jp` (a direction's `K` wins; disagreement raises). **Holding any vector `c` of
  `Jp`'s type as `Jp`, with no direction, gives `Jᵀ(weight² c)`**: the twin path is linear in what is held. This is
  how a residual with a stack `K` gets per-element transposes without running the plain sweeps `K` times. Stated in
  the module docstring, `HeldVariables` and the plan's P12. P8's "`JtJp` needs `variations`" message is unchanged
  for a call with neither.
- **Reuse at one frame** (the role of the deleted `*_from_sweep` functions) is the engine with `held=`; the
  transposes', Hessians' and tangent's docstrings say so (the razor's corollary).
- **Uniform twins** pass the uniform `.data` straight to the engine; `utv_*` mask the variations with the frame's
  masks and ignore the variations' own (derived from the frame anyway). In P12b probe outputs mirrored the sample's
  form; **since K5 the uniform backend takes packed only**, so the mirror is gone.
- **Nothing lost by the move** (`P12a_HANDOVER.md` §2, 21 malformed inputs against `HEAD`): every former error still
  raises (now with the engine's message), and silent broadcasts closed (`ww[i]` with `N_i = 1` or `W = 1`; a residual
  likewise; `index` with `d - 1` rows; direction core axes of size 1).
- **The corewise trio at a point** `x = (B, G)`: `*_corewise_tangent` (`J x_dot`), `*_corewise_transpose`
  (`Jᵀ c`), `*_corewise_hessian` (`∇²<c, z> x_dot`). Euler's identity `J x = 2d z` is the tangent's doctest.

### 3.10 The corewise surface (the plan update at the second pause)
- **Corewise is first-class**, no longer a substitution `t3_corewise_frame(x) = (B, G, G, G)` into the manifold code.
- **Names** (O-48): `t3_<kind>_corewise_tangent`, `ut3_<kind>_corewise_tangent`, frontend `<kind>_corewise_tangent`;
  `_hessian` kept on the frontend (not `_hvp`). The trio reads tangent / transpose / hessian.
- **A direction at a corewise point is the pair of core tuples only, never a `TuckerTensorTrain`** (O-49): its `+`
  concatenates ranks.
- **Frontend methods** (P13): `TuckerTensorTrain` 15 methods after the refactor, `UniformTuckerTensorTrain` 12 (three
  `*_corewise_tangent` and three `*_corewise_hessian` each). The removal table's counts (166 / 30 / 5 / 131) did not
  change.
- **The external-optimizer bridge goes through the geometry** (O-50, N47): `point_value_and_gradient(geom, oracle,
  batch, x_cores, regularizer=None) -> (f, g)` beside `point_objective`, frontend
  `fitting.point_value_and_gradient(...)`; `g` in the geometry's coordinates as the pair of core tuples; on a shared
  geometry the **mean over each group, replicated** (the projection onto the tied subspace; the sum would overstate
  the slope by the group size). Why through the geometry: a raw `oracle.query` flattened by hand is right only for
  plain `COREWISE`, full batch, no regularizer; otherwise it unties shared factors, gets the regularizer's form wrong
  (weight decay on `COREWISE`, the HS ridge on `MANIFOLD`) and misses the minibatch rule for the regularizer.
- **`t3_corewise_frame` / `ut3_corewise_frame`**: kept until a check-in with the maintainer between P19 and P20.

### 3.11 Test practice these slices established
- **Dense oracles independent of the engine**: the reviewer's roots-of-unity contraction of `to_dense()`; `Kp` by the
  exact `ε¹` coefficient of a degree-`2d` polynomial interpolated on `2d + 1` points; the corewise tangent by `T_dot`,
  the sum of the `2d` one-core-replaced dense tensors (exact at every order, numpy-only, the primary check;
  `jax.jvp` second).
- **`Kp` against the reference exactly, not by a central difference of `g`** (`g` has degree `d - 1`; a central
  difference is exact only to degree 2).
- **Covering designs, not full products**, to keep the suite affordable: the stack matrix against the unstacked
  engine element by element, with a multi-axis `W` compared against `W` flattened to one axis (a same-`W` oracle would
  let a `W` bug cancel), plus one maximal case per kind for three-factor interactions, plus a thin reference anchor.
- **Uniform tests run garbage-padded only** (1e3 in every masked slot), with the expected zero padding derived from
  the ragged ranks, never from the engine's masks; permanent negative controls (a mask switched off by
  `unittest.mock.patch` must turn the test red).
- **Every slice ran a mutation pass**; an equivalent mutant is answered by a test of the property that will matter
  later (synthetic rows), not by weakening the claim.
- **Structural step counts** (rows run, each sweep once), not timing.

## 4. Decisions

"Rulings" are the coordinator's (Claude); their numbers are those the handovers cite, recorded in `LOG.md` and in
each slice's "Design, settled before the build" paragraph of `PART1_PLAN.md` (l. 1666-1761 for P8 to P10). The
maintainer's words come from `TARGET_DECISIONS.md` l. 728-761 (second pause, 2026-11-20 evening), quoted where the
records here point to them.

| source | decision | who | how firm | purpose and limit | in force? |
| --- | --- | --- | --- | --- | --- |
| `P8_DESIGN_NOTE.md` §2; P8 ruling 1 | O-12 in practice: raw route rows in front (need `core_directions`), frame routes behind; `Jp`/`JtJp` read `_frame.*`, `Kp` reads `_raw.*` | orchestrator (Claude), applying O-12 (maintainer's, earlier) | not recorded | one name, one meaning; no public name moves between slices | yes |
| `P8_DESIGN_NOTE.md` §2 | A raw route for `Jp` (`Jp_base`) after the frame route | agent (implementer), ratified by ruling | not recorded | needed by the corewise call | yes |
| P8 ruling 1; `P8_DESIGN_REVIEW.md` §2 | `JtJp` unreachable from `core_directions` alone on a manifold call; the docstring says why | orchestrator, on the reviewer's argument | not recorded | a mixed product with no use | yes (P12a added a `held:Jp` route, not a raw one) |
| P8 ruling 2 | One `K` per call, shared by `V`, `H`, `D_dot`, `L_dot`; mismatch raises | orchestrator; then Nick, his own words: "Yes, keep the checks. Strongly agree." (2026-11-20) | firm | curvature pairs element `k` with element `k`; size-1 broadcast hazard | yes |
| P8 rulings 3-4; `P8_DESIGN_REVIEW.md` §4 | Corewise call takes `core_directions` only; `variations` raises; the oracle maps (option a of three) | orchestrator ruled first ("reversible"); then Nick, agreeing: "agree, keep core_directions only for corewise and refuse variations" (2026-11-20) | firm | one argument, one meaning; avoids two identical raw families | yes (oracle today also accepts identical `variations`) |
| `P8_DESIGN_NOTE.md` §3; review finding A, safeguards 1-2 | Corewise graph derived at import by drop and rename (names, reads, needs, starts); collision and path invariants | agent (implementer and reviewer), ruled by orchestrator | not recorded | each sweep once and O-13 by construction | yes |
| `P8_HANDOVER.md` §3 | Call type is a `present` token, not a field; `_jp_twins` takes the call type | agent | not recorded | | yes |
| P8 ruling 5 | `_DIRECTION_MASKS`: one table of every direction operand for P11's masks | agent (reviewer), ruled by orchestrator | not recorded | one place for P11 | yes |
| P8 ruling 6 | `Kp` tested exactly against the reference, not by a central difference of `g` | agent (reviewer), ruled | not recorded | central difference exact only to degree 2 | yes |
| `LOG.md` l. 750, 792 (pointer) | Gate memory rule: below 1.5 GB lowest MemAvailable the gate moves to `-n 2`; applied from P9b | orchestrator | firm in practice | the 13 GB laptop | yes (see §7: applied at 1.56 GB) |
| `P9_DESIGN_NOTE.md` §1; P9 ruling | Rows in shared blocks; apply built; entries derived by a step table; six graphs; one `_JP_PATHS` table | agent, ruled | not recorded | one derivation mechanism, one place for paths | yes |
| `P9_DESIGN_NOTE.md` §0 | Reuse existing steps with different arguments; no new step function for the same operation | "the maintainer's rule" per the implementer (source not in this set) | unclear | simplicity | yes |
| `P9_DESIGN_NOTE.md` §2; P9a ruling 1 | **REVISIT** Zero tilde names (`xi_tilde`, `mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot`) left off apply/entries graphs: unknown names whose message says they are zero | agent recommended; orchestrator ruled "pending the maintainer"; Nick, agreeing: "I'm ambivalent ... let's go with your recommendation" (2026-11-20) | tentative (his word: ambivalent) | zero rows need a false shape read or a new driver; easy to switch | yes. REVISIT: a tentative agreement now fixed; defines "the names of a kind" for the docs (P19) |
| `P9_DESIGN_REVIEW.md` §3; P9a ruling 1 | No public reader of a call's names; a private `_names` | Nick, agreeing: "not now; maybe later if a need arises" | tentative | | yes |
| `P9_DESIGN_NOTE.md` §3; review §4 | Entries' `V` block by scatter-add (`W × n` memory), not the one-hot product (`W × N`); `keep_W` built in from the start | agent, ruled; matches Nick's standing memory-over-compute preference | not recorded | memory; numpy `np.add.at` slow (Part 2) | yes |
| `P9_DESIGN_REVIEW.md` §1 | `close_step` sums the end bond; `z` with `rL_d`, `Jp` with `rR_d` | agent (mathematics) | firm (derived) | tails | yes |
| `P9_DESIGN_NOTE.md` §7.5; P9a ruling 3 | **REVISIT** A `Vc` given to apply or entries is read by nothing and accepted silently | agent, ruled by orchestrator | not recorded | the oracle passes centers without knowing the kind | yes. REVISIT: an orchestrator call on how strict the engine is with unused structural input; worth a look in the matcher/validator arc |
| P9 ruling (plan l. 1718) | Split P9 into P9a (apply) and P9b (entries) | agent proposed, orchestrator ruled | not recorded | reviewable units | done |
| `P9b_REVIEW_r1.md` finding 1 | `'w'` on entries is the one-hot vectors (a row reading `index`, `D`); `w` not a held slot | orchestrator ("the coordinator's ruling", round 1) | not recorded | a name means its definition | yes |
| `P9b_HANDOVER.md` §1 | The integer `index` is neither counted for the dtype nor cast | agent, per plan P10 | not recorded | | yes |
| `P10_DESIGN_NOTE.md` §3; P10 ruling | Six unsummed literals; readout steps with a static `keep_W`; two bodies after the gate failure | agent; the two bodies forced by the interpreter test's guard | firm (guard) | literals statically readable | yes |
| `P10_DESIGN_NOTE.md` §3 | `f`, `r_block_sumsq`, `Jp_norm_sq` ignore `sum_over_samples` | agent; Nick at the pause: "aligned with his intent" (paraphrase in `TARGET_DECISIONS.md`) | firm | the flag is for core-shaped outputs | yes |
| `P10_DESIGN_NOTE.md` §2; P10 ruling | `_check_stacks`, exact tuple equality, removable pending O-18 | agent, ruled; then Nick, his own words: "Yes, keep the checks. Strongly agree." | firm | silent size-1 broadcasts | yes |
| `P10_DESIGN_NOTE.md` §5; plan l. 1754-1761 | **REVISIT** The stack matrix tested against the unstacked engine on a covering design (flattened `W`, maximal case, thin anchor) instead of the plan's full product against the reference | agent proposed, reviewer amended, orchestrator ruled ("The tests depart from the letter above") | not recorded | the full product would cost 2 to 20 minutes | yes. REVISIT (d): departs from the letter of a maintainer-signed plan on the orchestrator's authority; recorded as a departure, not put to him |
| `P11_DESIGN_REVIEW.md` §3; P11 ruling 3 | Whole steps infer ragged/uniform from their operands; no `layout` static | agent (reviewer, against the implementer), ruled | not recorded | the library's dispatch convention | yes |
| `P11_DESIGN_REVIEW.md` findings A, B | Shape mask on `N` for every Tucker-shaped input and the sample; held variables masked on entry; start values masked; every output masked on exit | agent (reviewer findings; exit-mask-everything a builder departure), ruled | not recorded | exact zero padding; held garbage would change `f` | yes, rewritten as selection by K5. REVISIT (b): three redundant layers kept on purpose; candidate for the simplification pass |
| `P11_DESIGN_REVIEW.md` finding C | Uniform numpy index checked against real `N_i`; jax index unchecked | agent, ruled, on the coordinator's earlier P4b ruling for `index_to_one_hot` | not recorded | equivalence with ragged | yes |
| `P11_REVIEW_r1.md` finding 1 | Entries index's leading axis must be `d`, both layouts, outside `_check_stacks` | agent (reviewer), ruled | not recorded | the sample's length, not a stack | yes |
| `P11_DESIGN_NOTE.md` §6.3 | The engine returns the uniform layout on a uniform call; the twins mirror the sample's form | agent | not recorded | mirror in one place | SUPERSEDED by K5 (packed only) |
| plan l. 1767-1777 (N41) | `pack_vectors` / `pack_if_ragged` gain `len_J`, a count of leading jet axes | plan (maintainer-approved name N41) | firm | | renamed `len_P` (M0); `pack_if_ragged` deleted (K5) |
| `PLAN_UPDATE_corewise.md` "The change" | Corewise first-class: forward derivative (P12), frontend methods for it and the corewise Hessian (P13, reversing "the corewise Hessian has no frontend method"), the optimizer bridge (P17/P19), the `t3_corewise_frame` check-in (P19/P20) | Nick, his own words: "a feature people expect, and it should work well rather than be an afterthought" (2026-11-20) | firm | each user can do everything in their own layer | yes |
| `PLAN_UPDATE_corewise.md` N43; plan 11.1 O-48 | **REVISIT** The forward derivative's stem is `_corewise_tangent` | Nick, his own decision after a signature prototype he asked for (neither the critic's `_jacobian` nor the writer's `_jvp`) | firm | the function probes a tangent vector of the corewise geometry; fits the documented `_tangent` stem | yes. REVISIT (c): two agents argued at length for other names and he overruled both; the naming doc's `_tangent` entry still owes the new examples (P19) |
| plan 11.1 O-49 | A frontend corewise direction is the pair of core tuples only | Nick, his own words: "Although the arrays are the same, the meaning is different." (2026-11-20) | firm | a `TuckerTensorTrain`'s `+` concatenates ranks | yes |
| plan 11.1 O-50; N47 | Helper `point_value_and_gradient(geom, oracle, batch, x_cores, regularizer=None)` through the geometry | Nick, agreeing to a recommendation | firm | the tie, the regularizer's form, the minibatch rule | yes (owed to P17) |
| `PLAN_UPDATE_corewise_REVIEW_r2.md` | On a shared geometry N47's gradient is the group mean replicated, not the sum | agent (critic), folded in by the writer, under the approved O-50 | not recorded | true slope for an external line search | yes (owed to P17) |
| `PLAN_UPDATE_corewise_REVIEW.md` C | `sum_over_samples=True` on the six corewise Hessians; the tangent has none, on purpose | agent (critic), adopted by writer and orchestrator | not recorded | parallel to the transposes | yes |
| `PLAN_UPDATE_corewise_REVIEW.md` §3 | Numpy dense oracle primary; `jax.jvp` second; structural step count; Hessian symmetry and polynomial-exact quotient (P13) | agent (critic) | not recorded | house rule: correctness numpy-only | yes |
| `P12_DESIGN_NOTE.md` §1; P12 ruling 1 | **REVISIT** A residual with `K` through a second `JtJp` route from a held `Jp` (`'held:Jp'`); holding any `c` of `Jp`'s type gives `Jᵀ(weight² c)` | agent recommended (option a of three), reviewer set three conditions, orchestrator ruled | not recorded | one route for `K = ()` and `K`; plain sweeps once | yes. REVISIT (d): widens what "held" means (from "computed earlier here" to an arbitrary input vector) on the orchestrator's authority |
| `P12_DESIGN_REVIEW.md` §2; P12 ruling 2 | The bridge's order-0 rows rewired to old code under a guard that makes the engine raise | agent, ruled | not recorded | keep the bridge independent until P20 | moot: bridge deleted at K0 |
| P12 ruling 3 | `utv_*` mask variations with the frame's masks, ignoring their own | agent, ruled | not recorded | | yes |
| P12 ruling 4 | Split P12a (ragged + engine change) / P12b (uniform, tangent, flag, AD tests) | agent, ruled | not recorded | | done |
| P12 ruling 5; `P12a_REVIEW_r1.md` finding 1 | Ragged `N_i` check and the directions' core-size check, inside the removable `_check_stacks` | orchestrator ("the coordinator's ruled check") | not recorded | silent broadcasts at `HEAD` (pre-refactor) closed | yes |
| `P12_DESIGN_NOTE.md` §1 | Backend functions check nothing beyond the engine; jets checkers stay the caller's | agent, per O-18 and the razor | not recorded | | yes |
| `P12_DESIGN_NOTE.md` §3.3 | The frontend keeps `sum_over_probes` until P13 | agent, ruled | not recorded | suite green per slice | resolved in P13 (no `sum_over_probes` in `t3toolbox/*.py` today) |
| `P12b_HANDOVER.md` §1 | A `Vectors` alias in the uniform twins' signatures | agent | not recorded | aligned columns | removed at K5; would conflict with the later "spell out types" rule |
| Routine, all slices | Error-message wordings, docstring tables generated from data, test tolerances relaxed from bitwise to 1e-13/1e-12 where old and new code now differ, jax dtype column under `jit` (speed), jaxpr lines (not HLO text) for program size | agents | not recorded | | yes |

## 5. Open items

Status checked against the code on 2026-12-05 where possible; "unknown" otherwise.

**Owed to P17 (the optimizer bridge):**
1. **`point_value_and_gradient` (N47, O-50)**, backend in `backend/optimizers.py` beside `point_objective`, frontend
   `fitting.point_value_and_gradient(geometry, oracle, batch, x, regularizer=None)`; returns `f` with the
   regularizer's term (scaled by the library's minibatch rule on a drawn batch) and `g` as the pair of core tuples in
   the geometry's coordinates; on a shared geometry `g` is the **group mean, replicated** (not the sum). Not in the code
   today (no `def point_value_and_gradient`). Tests in the suite, each against the library's own objective: plain
   `COREWISE` with L-BFGS-B and optax (skipped where absent); shared factors (the tie kept by a step, plus a gradient
   check along a **tied** random direction, which fails for the sum); regularized (value equals `point_objective`,
   gradient check); a drawn batch (equals `mc_sgd`'s step objective). The lbfgs and optax examples move to the helper.
   If the helper were declined the recipe would be written out through the same geometry calls. Sources:
   `PLAN_UPDATE_corewise.md` N47, `PLAN_UPDATE_corewise_RESPONSE_r1.md` A, `PLAN_UPDATE_corewise_REVIEW_r2.md`.

**Owed to P19 (documentation):**
2. Pages steering corewise users to the corewise functions: `entries_apply_probe.md`, `transposes.md` (the trio
   tangent/transpose/hessian), `fitting_and_optimization.md` (the external-optimizer recipe as a doctest, saying why a
   raw flattened query is wrong in the three cases: tie, regularizer form, minibatch rule), `naming_conventions.md`
   (the `_tangent` entry). No doc page names `corewise_tangent` today, and the `_tangent` entry of
   `docs/naming_conventions.md` (l. 161-165) still cites kernel pieces (`compute_tau_tilde_tangent_jets`,
   `compute_dxi_tilde_tangent`, ...) that K0 deleted: stale now. Source: `PLAN_UPDATE_corewise.md` table rows "P19",
   "8"; plan l. 2512.
3. The docs pages that name the reworked backend functions in prose (`P12a_HANDOVER.md` §6a, `P12b_HANDOVER.md` §7).
4. What "the names of a kind" means in the docs: the zero tilde names are unknown names for apply and entries (with
   a reason), and entries' `w` is not a held slot (`P9_DESIGN_REVIEW.md` §3, `P9b_REVIEW_r2.md`).
5. **P19 ends with a note to the maintainer listing every remaining use of `t3_corewise_frame` and
   `ut3_corewise_frame`.** Uses today: `t3toolbox/manifold.py:1408`, `t3toolbox/fitting.py:1025-1027`,
   `t3toolbox/uniform_manifold.py:1176` (the frontend `COREWISE` geometry's frame, O-4, as predicted).

**Owed between P19 and P20 / at P20:**
6. **Check-in with the maintainer on `t3_corewise_frame`** before deleting it; delete if nothing needs it, else keep
   with the reason (`PART1_PLAN.md` section 10, item 3; plan 5.4 row).
7. The `_by_old_order` adapter in `tests/backend/test_uniform_curvature.py` (l. 487) was to go at P20 with the
   `*_from_sweep` functions it paired with (`P12b_HANDOVER.md` §7). K0 deleted those functions but the adapter
   remains, now only re-ordering the test's own arguments. Small cleanup, unscheduled.
8. The P20 deletion of `test_uniform_curvature`'s plain two-hole direction-mask control (`P12a_HANDOVER.md` §6) and of
   the bridge: done early at K0 (the test is gone). Listed so the central log's P20 list can be reconciled.

**Owed to Part 2 (performance):**
9. **`Kp`'s cost against the old two-hole kernel was never measured**; parity was "expected" at a line input ("the
   benchmark is Part 2's", `P8_DESIGN_NOTE.md` §5). With the old kernel deleted (K0), the comparison now needs a record
   of the old timings or a checkout.
10. **Entries' scatter on numpy (`np.add.at`) is slow**; "Part 2 can swap in a faster numpy form behind the step
    (`np.bincount` per column, or a sort and `add.reduceat`)" (`P9_DESIGN_REVIEW.md` §4).
11. Memory headroom of the gate: lowest MemAvailable fell to 2.56 GB at P12a round 1 at `-n 2` ("worth watching as the
    suite grows", `P12a_REVIEW_r2.md`). Not a Part 2 item by name; an ongoing watch.

**Unscheduled, or "later if a need arises":**
12. **A public reader of a call's names** (`sampling_variables_names(kind, call)` was suggested): "not now; maybe
    later if a need arises" (the maintainer). Today only private `_names`.
13. **Unsummed blocks through the oracle**: the oracle does not ask for them; "wait for a use case", hooks probably
    another way than through the oracle; the low-rank structure of per-sample blocks filed in `dev/HANDOFF.md`'s
    backlog (pointer: `TARGET_DECISIONS.md` l. 730-735; commit `36fc2e69`). Possible Part 3.
14. **Re-gauging for corewise optimization** (period, modes `'orthogonalize'` and `'balance'`), agreed with Claude's
    recommendation at the second pause, "for after the refactor", in `dev/HANDOFF.md`'s backlog (pointer:
    `TARGET_DECISIONS.md` l. 741-743). Possible Part 3.
15. **Unsummed blocks in the sharding test**: P10 asked that P11's sharding test include the unsummed blocks
    (`P10_DESIGN_NOTE.md` §6, `P10_DESIGN_REVIEW.md` §6, `P10_HANDOVER.md` §3.6). P11's `TestTheEngineShardsOverW`
    shards `g` and `Kp`; `tests/test_contractions_sharding.py` has no `sum_over_samples` today, so this looks not done.
    The six unsummed literals are swept for sharding individually by the contract tests. Unscheduled.
16. **Caveats a backend user must respect** (documented, not to be "fixed" without a decision):
    - a jax entries index is not range-checked on uniform; out of range it reads a zero column (ragged jax clamps);
    - the engine does not check the point's own cores against each other (a `G[1]` of rank 1 against 2 broadcasts
      silently in `t3_apply`); only the frontend's `validate()` does (`P12a_HANDOVER.md` §2). A raw-`.data` user is
      unprotected; candidate for the matcher/validator arc;
    - the engine does not check `y`, the weight or the jet sizes (O-18: the `jets` checkers are the caller's);
    - under `jit` on raw `.data`, the masks **and `shape`** must be static (closed over or inside the frame object);
    - a `Vc` given to apply or entries, or any unread argument, is accepted silently.
17. **Redundant mask layers** (the sample's `N` mask, the start masks and the exit masks cover one another;
    `_STORE_FAMILY` couples the start mask to `rule.reads[0]`, loud `KeyError` if it breaks): kept on purpose
    (`P11_REVIEW_r1.md` §2, "No change requested"). A simplification-pass candidate; K5 rewrote the masking, so
    whether all three layers survive is unknown from these records.

**Resolved later (listed so another survey can cross off):**
- the corewise direction in the oracle and its P14 test (a corewise `JtJp` and `Kp` from one query): done
  (`backend/fitting.py:670`; `tests/test_least_squares_oracle.py`);
- frontend methods `*_corewise_tangent` / `*_corewise_hessian` and the frontend's own sum flag (P13): present in
  `tucker_tensor_train.py` and `uniform_tucker_tensor_train.py`; `sum_over_probes` gone;
- O-18's stack checks, the zero names, the corewise direction: answered at the second pause;
- the `assert` invariants: now `raise RuntimeError`;
- the plan's sections 11.3 and 11.4, deleted by the coordinator's tidy: restored in P12a.

## 6. Story material

- **Pace.** P8 to P12b, eight commits plus a plan revision, ran in about 19 hours: P7 committed 05:12 on 2026-11-20,
  P12b at 00:21 on 2026-11-21. One implementer agent, one reviewer agent, the coordinator; the plan update used the
  same two agents as writer and critic. Each slice went design note, design review, rulings, build, mutation pass,
  review rounds, gate (a gate took 35 to 70 minutes).
- **The maintainer's interruptions.** A pause mid-P10 for a meeting ("I need to use this laptop for a meeting in 30
  minutes from now. Please pause and we will resume in a couple hours.", 11:31, `LOG.md`); the second planned pause
  after P11, where four questions gathered by the coordinator were answered and corewise was promoted to a
  first-class feature ("a feature people expect, and it should work well rather than be an afterthought").
- **Memory on a 13 GB laptop** shaped the process: P8's suite peak rose to 13.4 GB summed RSS; the coordinator set a
  rule (move to `-n 2` below 1.5 GB free) and applied it after P9a reached 1.56 GB; the suite then took about 30
  minutes instead of 21.
- **Silent wrong answers found by reviewers**, each a size-1 or out-of-range axis broadcasting in `einsum`: a uniform
  entries index of leading size 1 returned `T[i, i, i]`; a ragged index with an extra row was silently cut (since P9b);
  a uniform index `≥ N_i` read a padded zero where ragged raises; and two that predated the refactor (`HEAD`): direction
  cores of size 1 in `tv_apply` and `t3_apply_corewise_hessian`, and samples or residuals with a size-1 mode or
  sample axis. All became structural errors; the maintainer's "Yes, keep the checks. Strongly agree." settled their
  place.
- **Equivalent mutants as a lesson.** Three times a mutant first survived because no real row yet exercised the
  mechanism (the `needs` rewrite, start nodes in the corewise drop and rename); the answer each time was a test on
  synthetic rows pinning the contract for later kinds. Other first-survivors: a `keep_W` grid transposing samples on a
  square `W`; an index mode size taken as `max(N, n)`; the engine not packing jet axes; a one-hot `'w'` returned as a
  tuple.
- **A gate failure that taught a rule.** P10's first build chose a literal by name; the interpreter test's guard
  (every jet literal at its call site) failed 26 tests; the fix was two bodies per step, the library's old
  `_summed`/`_unsummed` shape.
- **A coordinator slip caught by a reviewer**: the plan tidy before P12 deleted sections 11.3 and 11.4 of the plan,
  including names already in code; restored verbatim.
- **Naming.** Two agents argued `_jacobian` against `_jvp` at length; the maintainer asked for a signature prototype
  and chose a third, `_corewise_tangent`. On the direction type: "Although the arrays are the same, the meaning is
  different." On the zero names: "I'm ambivalent ... let's go with your recommendation."
- **Short-lived design.** Two P11/P12 features, the engine packing a ragged sample and the twins mirroring ragged in /
  ragged out, were removed two weeks later by K5 ("the uniform backend takes packed only"), after a released silent
  wrong answer in that packing path.

## 7. Doubts

1. **The `-n 2` rule was applied above its threshold.** The rule said "below 1.5 GB"; P9a's lowest was 1.56 GB, and
   the gate moved anyway (`LOG.md` l. 792). Harmless, but the rule as written and as applied differ.
2. **Counts that differ by one.** P9b's gate counted 1,770 tests; P10's handover uses 1,771 as P9b's committed state
   (round 1 added one test after the gate). P11's handover says `test_sampling_uniform.py` has 15 tests in §1 and 14
   in the gate's increment (the 15th came in round 1).
3. **The P8 review recommended `_DIRECTION_STORE`**; the build named it `_DIRECTION_MASKS` and it still exists beside
   P11's `_UNIFORM_MASKS` "as the record of which object each direction is masked by". Two tables with overlapping
   content. Code today: `_DIRECTION_MASKS` (`sampling_variables.py:771`) is read only by a test
   (`tests/test_sampling_graph.py:173-177`), not by the library: a record kept as code. Simplification candidate.
4. **The oracle's corewise direction** today accepts `variations` on a corewise point and maps it (raising only when
   both are given and differ), while the engine refuses `variations`. That matches ruling (a) in spirit but is softer
   than "`variations` raises"; I could not tell from these records whether the softening was decided.
5. **The records' notation is out of date**: the jet group `J` (now `P`, M0), `len_J` (now `len_P`), `pack_vectors` in
   `ut3_operations.py` (now `backend/packing.py`), `pack_if_ragged` and `is_packed` (deleted, K5), the mirroring of
   probe outputs (gone, K5), the multiply-masks (now selection, K5). A design document written from these records
   must take the K5 statement, not P11's.
6. **The bridge test's independence guard** (`old_side()`) did not wrap every old call (some derivative-kernel calls
   ran outside it); the claim was reworded. Moot since K0, but the bridge results of P8 to P12 rest on it.
7. **"The maintainer's rule: no extra step function when it does the same thing with different arguments"**
   (`P9_DESIGN_NOTE.md` §0) is cited without a source in this set; I could not confirm it is his.
8. **P12a moved the directions' core-size check into `_check_stacks`**, which was written "removable pending O-18". The
   maintainer kept the checks, so nothing was lost, but the core-size check is not a stack check, and its placement in
   the removable function is the reviewer's observation ("if O-18 removes the stack checks, this goes with them by
   design"), not a decision anyone revisited.
9. **Whether the unsummed blocks are covered by a sharding test** (item 15 of §5): the records ask for it and I found
   no trace of it in the test file; I may have missed an indirect coverage.
