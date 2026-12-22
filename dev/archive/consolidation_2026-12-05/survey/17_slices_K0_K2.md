# Survey 17: slices K0 and K2 of the packing arc

Surveyor: Claude (Opus 5.5), 2026-12-05. Read-only survey of the K0 and K2 records in
`dev/graded_messages/implementation/` (prefix `K0_`, `K2_`, and the folders `k0/`, `k2/`). Brief:
`dev/consolidation_work/SURVEY_BRIEF.md`. Paths below are relative to `dev/graded_messages/implementation/` unless they
start with `t3toolbox/`, `tests/`, `docs/` or `dev/`.

**Terms used below** (the refactor's private vocabulary):

- **slice**: one reviewed unit of work (design note, design review rounds, build, build review, commit). The packing
  arc has slices K0 to K7.
- **the engine**: `t3toolbox/backend/sampling_variables.sampling_variables`, the one function that computes every
  sampling variable (`z`, `g`, `Jp`, `JtJp`, `Kp`, ...) of probe, apply and entries, with its step functions in
  `sampling_steps.py`. Built in Part 1 (P0 to P16).
- **the old kernels**: the pre-engine sampling code: `backend/sampling_derivatives.py` (the jet / derivative kernels),
  the `compute_*` / `assemble_*` helper chain of `probing`, the `*_from_sweep` and `tv_precompute_*_frame_sweep`
  functions, the chunk-size estimator.
- **the old kinds**: the `SamplingKind` classes of `backend/fitting.py` and `backend/uniform_fitting.py` (`APPLY`,
  `ENTRIES`, `PROBE`, `ProbeKind`, the derivative kinds, their uniform twins). Replaced in P16 by the **oracle**
  (`LeastSquaresOracle`, what an optimizer asks of the data) and the **batch** (`LeastSquaresBatch`, the data).
- **the bridge**: tests that compared the engine against the old kernels (temporary by design).
- **re-base**: keep a test but move its oracle (or subject) off deleted code onto an independent one (the dense
  reference `sampling_definitions`, jax AD, a dense einsum).
- **two-hole / `Kp`**: the corewise Hessian action of a sampling kind (the curvature term of the exact Hessian).
- **the translation**: `t3toolbox/optimizers.py` accepting the 2026.5.0 call form of the optimizers and translating it
  to the new one; P17 removes it.
- **per-mode (per-site) object**: a tuple of `d` arrays, one per tensor mode (input jets `ww`, data `y`, a full weight,
  `z`, `r`, `c`). **Ragged form**: a tuple or list of `d` arrays of different widths `N_i`. **Packed form**: one array
  `(d,) + ... + (N,)`, each mode zero-padded on its last axis (the "edge") to the padded width `N`.
- **Axis blocks**: `F` jet axes (sizes `n+1` per entry of the jet shape `order`), `W` the sample stack, `C` the stack
  of base points (frames), `K` a stack of directions.
- **full weight / block weight**: the two parts of the data metric `M` (K1 / the M arc): a full weight has the type of
  `z` (each `W`, `C` axis 1 or full); a block weight acts on the jet axes.
- **TT slack**: a uniform point whose TT rank masks are wider than its real ranks (where direction masks matter).
- **the gate**: `run_gate.sh` (suite, module doctests, quickstart, pages, examples, Sphinx `-W`) plus the slow tier.
  **The tally**: a per-test comparison of two `pytest -v` logs. **The floor**: the `tttt` environment (Python 3.9,
  numpy 1.22, jax 0.4.30), CI's lower leg.

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `K0_DESIGN_NOTE.md` | K0 design (rev 2): what is deleted, test re-bases, gate, rulings | 2026-11-25 | RECORD (its carried items still open) | FOLD |
| `K0_DESIGN_REVIEW_r1.md` | design review r1, NOT YET: S1-S3, M1-M4, four open points | 2026-11-25 | RECORD | ARCHIVE |
| `K0_DESIGN_RESPONSE_r1.md` | implementer's answers to r1 and the rulings | 2026-11-25 | RECORD | ARCHIVE |
| `K0_DESIGN_REVIEW_r2.md` | design review r2, NOT YET: two prose findings | 2026-11-25 | RECORD | ARCHIVE |
| `K0_DESIGN_RESPONSE_r2.md` | answers to r2; orchestrator's docstring addition | 2026-11-25 | RECORD | ARCHIVE |
| `K0_DESIGN_REVIEW_r3.md` | design review r3 (prose only), SIGN OFF | 2026-11-25 | RECORD | ARCHIVE |
| `K0_HANDOVER.md` | K0 build: changes, gate, tally, mutations, items left for P17/P19 | 2026-11-25 | RECORD (§5 open) | FOLD |
| `K0_REVIEW_r1.md` | build review r1 (second reviewer), SIGN OFF, three minor | 2026-11-25 | RECORD | ARCHIVE |
| `K0_RESPONSE_r1.md` | fixes of r1's minor points; test-prose sweep | 2026-11-25 | RECORD | ARCHIVE |
| `K0_REVIEW_r2.md` | build review r2: comments-only check, SIGN OFF | 2026-11-25 | RECORD | ARCHIVE |
| `k0/REVIEWER_PRENOTES.md` | design reviewer's risks, written before the note | 2026-11-25 | RECORD | ARCHIVE |
| `k0/REVIEWER2_PLAN.md` | second reviewer's plan and tools for the build review | 2026-11-25 | RECORD | ARCHIVE |
| `k0/inventory_before_k0.md` | machine listing: deleted names, test references, page lines (432 lines) | 2026-11-25 | DATA | ARCHIVE |
| `k0/prose_edits.md` | before/after of every library text K0 rewrote (applied) | 2026-11-25 | RECORD | ARCHIVE |
| `k0/` (12 non-Markdown files at top level) | scripts (`k0_inventory.py`, `simulate.py`, `delete_library.py`, `apply_prose.py`, `edit_tools.py`, `kept_text_check.py`, `tally.py`, `unused_imports.py`), data (`k0_names.json`, `baseline_v.log.gz`, `k0_suite_v.log.gz`, `tally_baseline_vs_k0.txt`), plus `__pycache__/` | 2026-11-25 | TOOL / DATA | ARCHIVE. `k0_inventory.py --check` was K0's own gate; not a current gate. `k0/reviewer2_tools/unitdiff.py` was reused by later slices (K3+) |
| `k0/experiments/` (6 files) | E1-E5 scripts (masks, jvp oracle, dense oracles), `mutate_step.py` | 2026-11-25 | TOOL | ARCHIVE |
| `k0/logs/` (5 files) | gate results, imports both ways, kept-text check, pre-deletion runs | 2026-11-25 | DATA | ARCHIVE |
| `k0/reviewer2_tools/` (11 files + pycache) | second reviewer's scans (`refs.py`, `unitdiff.py`, `tally2.py`, `mut.py`, ...) | 2026-11-25 | TOOL | ARCHIVE |
| `K2_DESIGN_NOTE.md` | K2 design (rev 2): `backend/packing.py`, rules, K2-K5 schedule table | 2026-12-01 | REFERENCE (rationale of `packing`) + RECORD | FOLD |
| `K2_DESIGN_REVIEW_r1.md` | design review r1, NOT YET: findings 1-10 | 2026-12-01 | RECORD | ARCHIVE |
| `K2_DESIGN_RESPONSE_r1.md` | answers to r1; orchestrator rulings O1-O5, D1 | 2026-12-01 | RECORD | ARCHIVE |
| `K2_DESIGN_REVIEW_r2.md` | design review r2, NOT YET on R2-1 (numbers refused) | 2026-12-01 | RECORD | ARCHIVE |
| `K2_DESIGN_RESPONSE_r2.md` | builder's answers to r2, B1-B9, F1-F5, maintainer's O6 | 2026-12-01 | RECORD | ARCHIVE |
| `K2_DESIGN_REVIEW_r3.md` | design review r3, SIGN OFF; carry-over list for build review | 2026-12-01 | RECORD | ARCHIVE |
| `K2_BUILD_NOTES.md` | builder's read of the design before building; B1-B9 and rulings | 2026-12-01 | RECORD | ARCHIVE |
| `K2_HANDOVER.md` | K2 build: changes, evidence, `typ.Any` list, items for K3-K5, P19 | 2026-12-01 | RECORD (§5-§7 open) | FOLD |
| `K2_REVIEW_r1.md` | build review (second reviewer), SIGN OFF, findings 1-4 | 2026-12-01 | RECORD | ARCHIVE |
| `k2/REVIEWER_PRENOTES.md` | design reviewer's first look, before the note | 2026-12-01 | RECORD | ARCHIVE |
| `k2/REVIEWER2_PLAN.md` | second reviewer's plan; F1-F5 prepared | 2026-12-01 | RECORD | ARCHIVE |
| `k2/sites_6229d101.md` | machine listing: sites of moved names, checkers, `typ.Any` classing | 2026-12-01 | DATA | ARCHIVE |
| `k2/prose_edits.md` | texts of the new module and edits (rev 2; applied) | 2026-12-01 | RECORD | ARCHIVE |
| `k2/` (15 non-Markdown files at top level) | `packing_draft.py` (the module as drafted), `proto_edit.py`, `builder_attack.py`, `core_compare.py`, `message_witness.py`, `mutations.py`, `rule_table_packing.py`, `surface.py`, `k2_sites.py`, `revise_*.py`, data (`k2_suite_v.log.gz`, `proto_code_diff.txt`, `signatures_draft.txt`, `tally_part5_vs_k2.txt`) | 2026-12-01 | TOOL / DATA | ARCHIVE. `k2_suite_v.log.gz` was K3's tally baseline; `surface.py` was copied by later slices. Nothing here is a current gate |
| `k2/records/` (15 files) | build evidence (gate results, greps, surface diffs, witness, mutations, floor run, build scripts) | 2026-12-01 | DATA | ARCHIVE |
| `k2/reviewer_tools/` (14 files) | both reviewers' tools (`k2_packers_dense.py`, `k2_rule_table.py`, `k2_old_vs_new.py`, `r2_*.py`) | 2026-12-01 | TOOL | ARCHIVE (rule-table tools reused by K3's design) |

## 2. What was done

### K0: the old sampling kernels deleted (2026-11-25)

K0 is Part 1's planned last slice, P20, moved to the front of the packing arc. The arc started 2026-11-25 16:40
(LOG.md, outside my set); the design was approved about 18:00; the build was committed at 20:46 as **`282b46a9`** "K0:
the old sampling kernels deleted". Base of the design: `b5125f76` (library and tests as at `3375d213`). Design records
committed in `3a480e7c`.

**Library deleted** (`K0_DESIGN_NOTE.md` §1.2; `K0_HANDOVER.md` §1):

- `t3toolbox/backend/sampling_derivatives.py` whole (3,534 lines, 154 top-level names, `__all__` of 57).
- 161 names in seven modules, chosen by the plan's rule plus a closure (any private statement whose only library
  referrers are deleted goes, to a fixed point):
  - `probing` (50): `compute_xi/mu/nu/eta/dxi/sigma/tau/deta`, `assemble_z`, `assemble_tangent_z`, the `*_tilde*`
    helpers, `assemble_tucker/tt_[tangent_]variations`, `tv_precompute_probe_frame_sweep`, the `*_from_sweep`
    functions, and 23 private steps.
  - `apply` (9) and `entries` (7): the frame sweeps, `*_from_sweep`, the dead scan bodies `_t3_apply_step`,
    `_t3_entries_step`, `_apply_from_xis*`, `_entry_xis`, `_onehot_vectors`.
  - `ut3_sampling` (17): the `*derivatives*` jet wrappers and `*_from_sweep`.
  - `utv_sampling` (25): all but six functions.
  - `backend/fitting` (34): the nine kind classes, `APPLY`/`ENTRIES`/`PROBE`, four aliases, four `*sumsq_over_*`,
    sample bases, `_weight_matrix`, the `_take_*` helpers of the kinds.
  - `backend/uniform_fitting` (19): the six uniform kinds, two factories, `_ptake_*`, `_UniformLayerMixin`.
- Imports unused after K0 (and some unused before) removed; module docstrings and section headers rewritten to what
  stays (texts reviewed in advance in `k0/prose_edits.md`); every kept function textually unchanged (checked by both
  agents' scripts). `docs/api_reference.rst` lost nine names already gone in P16 (six model factories,
  `least_squares_problem`, `Problem`, `LeastSquaresSetup`) and `sampling_derivatives`. `dev/graded_messages/README.md`
  gained the line that the prototype scripts run against `v2026.5.0` (O-26).
- Size: 32 files, about 380 insertions, 11,434 deletions.

**What stays** (`__all__` after K0): `probing` 8 (`t3_probe`, `tv_probe`, `tv_probe_transpose`,
`t3_probe_ambient_transpose`, `t3_probe_corewise_{tangent,transpose,hessian}`, `dense_probe`); `apply` and `entries` 8
each, by the same pattern; `ut3_sampling` 13 (`ut3_{entries,apply,probe}`, `ut3_full_sum`, the three kinds'
`_corewise_{tangent,transpose,hessian}`); `utv_sampling` 6 (`utv_{probe,apply,entries}[_transpose]`);
`backend/fitting` 2 (`LeastSquaresOracle`, `LeastSquaresBatch`); `backend/uniform_fitting` 4 (`uniform_minimal`,
`pack_sample`, `pack_data`, `pack_batch`).

**Tests** (`K0_DESIGN_NOTE.md` §3; handover §1-§2): 98 tests deleted (1,767 subtests): five files whole
(`tests/bridge/test_old_kernels_bridge.py`, `tests/backend/test_from_sweep_reuse.py`, `tests/test_chunk_size_estimator.py`,
`tests/test_jet_recurrence.py`, `tests/test_probe_derivatives.py`) and the helper `tests/_jet_trs_twins.py`; 50 more in
seven files. Ten tests re-based (oracle moved to dense reference, jax AD or dense einsum): `test_residual_weights`,
two `TestCurvatureJvpOracle` tests, `TestJetDtypeUnderX64`, `TestTransposeOutputHygiene` (two; with a new
masks-removed negative control), `test_the_jets_of_entries_off_the_grid`, two `test_tucker_tensor_train` derivative
tests, `test_jit_shared_uniform_exact`. Two renames. One test added:
`tests/test_import_graph.py::test_the_old_sampling_kernels_are_gone`. Three scan floors lowered (100 → 60 twice, 400 →
150).

**Counts** (handover §3): baseline 1,979 passed, 5 skipped, 1 xfailed, 93,034 subtests (38:50 at `-n 2`). Recorded
pre-deletion run of the edited tests on the untouched library: 519 passed, 1 failed (the absence test, as expected),
37,798 subtests. After K0: **1,882 passed**, 5 skipped, 1 xfailed, 90,134 subtests (the `-v` run had one failure, a
third scan floor the design missed; fixed and that file rerun). Module doctests 320; 47 pages; 14 examples; Sphinx
`-W` 0 warnings; slow tier 52 passed, 13,076 subtests. Tally: 106 nodes differ, each accounted for. `k0_inventory.py
--check`: 0 references to the 315 names, 15 allowlisted strings. 58 modules import with and without jax. CI green on
both legs (LOG.md "K0 committed", outside my set).

**Reviews.** Design: three rounds (r1 NOT YET, r2 NOT YET, r3 SIGN OFF). What mattered: a mutation in the evidence
could not fail (the tested identity holds for any weight; replaced by library-step mutations per kind); the rewritten
library prose had been left to the build (now written and reviewed in advance); a proposed permanent test pinned
export lists later slices change (cut to one absence assertion); r2 found a false sentence in `probing`'s new
docstring ("each one call of the engine": the ambient transpose is not) and three section headers of kept code on the
delete list (the implementer's recheck found two more). Build: two rounds by a second reviewer with its own tools
(r1 SIGN OFF with three minor points: comment count 86 → 84, a long line, a stale test comment; r2 SIGN OFF on a
token comparison). Agents: an implementer and a design reviewer (both filled their contexts), a second reviewer for
the build, the orchestrator. About 2.0M tokens (Opus) per LOG.md.

### K1 (between; not in my set)

K1 "the two weights", commit `6229d101` (2026-12-01 13:05), is the base of K2.

### K2: `backend/packing.py` (2026-12-01)

Design note on `6229d101`; design records in `d49e6e73`, `d9da37c9`, `6b03023f`, `8c230c9f`, `c230a2a1` (approved,
decision 93); built in one part; committed **`8771fe33`** "K2: backend/packing.py" at 17:15; records `4390602c`; CI
green per `08d2364f` ("K2's CI green; K3 started").

**Library added and changed** (`K2_HANDOVER.md` §1; commit message):

- **New `t3toolbox/backend/packing.py`** (879 lines), importing only `common` and `contractions._read_order`. Public
  (13): `form_of`; `pack_vectors(vectors, N=None, len_P=0)`, `unpack_vectors(packed, mode_sizes)` (moved here as
  definitions from `ut3_operations`, which re-exported them until K5); `pack_index`, `unpack_index`; `check_vectors`,
  `check_index`; `check_probe_data`, `check_apply_data`, `check_entries_data`; `check_probe_full_weight`,
  `check_apply_full_weight`, `check_entries_full_weight`. Private helpers `_form`, `_given`, `_is_member`, `_read_int`,
  `_read_sizes`, `_read_shape`, `_read_stack`, `_index_member`, `_require_index_members`, `_require_input_jets` (a copy
  of `jets`' with `TypeError`s), `_require_ragged_sample`, `_check_data`.
- **Moved:** the shape-rule core `jets._check_against_z` → `packing._check_against_z`, body byte for byte (only its
  `value` annotation changed); its callers `jets._check_of_type_of_z` and `fitting._check_data_space` repointed.
- **`sampling_variables.frame_stack_shape`** made public (was `fitting._stack_of_frame`, deleted).
- **`common.RaggedOrPacked`** (a `TypeVar`) added, on `xcat`, `xappend`, `xprepend`, `jets.affine_jet`,
  `jets.probe_data_metric`.
- **Behaviour changes:** `xcat` with an empty side and `affine_jet` with no direction now return a tuple for a sequence
  (a list was handed back as given); `affine_jet` raises a `TypeError` for a direction in the other form than `ww`
  (was a `ValueError`) and for a mode that is neither an array nor a number (was an `AttributeError`). Through the
  re-export, the old `ut3_operations.pack_vectors` / `unpack_vectors` got renamed parameters and stricter refusals.
- **Tests:** new `tests/test_packing.py` (40 tests, 533 subtests; 794 lines); edits to `test_import_graph`, `test_jets`,
  `test_sampling_definitions` (two assertions), new `test_dispatch::test_packing_runs_under_jit`, lines in
  `test_jax_absent`.

**Counts:** suite **1,939 passed**, 5 skipped, 1 xfailed, 91,159 subtests (builder's run and reviewer's own, equal node
for node); against K1's log 1,904 → 1,945 nodes, 43 differ (41 new, two gain one subtest from one more backend module).
Module doctests 337; 47 pages; 14 examples; Sphinx `-W` 0 warnings; floor: 96 passed, 32 doctests. Two independent
message witnesses (761 and 1,159 outcomes, none differ); rule tables 1,308 / 172 / 376 verdicts PASS; builder's 32
mutants and reviewer's 16 all killed. `typ.Any`: four removed, eight left on `packing`'s private readers.

**Reviews.** Design: three rounds (r1 NOT YET on three should-fix: the union-alias count for the maintainer
overcounted, non-array members with a `.shape` attribute passed the checkers, `check_probe_data` overclaimed for `z`,
`r`, `c`; r2 NOT YET on R2-1: the fix for finding 2 refused numbers, so the library's own `z` at one sample, a
`numpy.float64`, failed its data checker; r3 SIGN OFF). Before the build, the builder (a fresh agent; the designer was
out of context) wrote `K2_BUILD_NOTES.md` (B1-B9: notably `form_of`'s message leaking out of eight callers, `d = 0`
giving an `IndexError`) and a second reviewer prepared F1-F5 (notably a relative `:py:` role that would silently stop
resolving after the move). Build review: one round, SIGN OFF, two minor findings applied (exact annotations on four
checkers; `xcat` worded as a fix for P19). Agents: designer, design reviewer, builder, second reviewer, orchestrator
(five readers of the design before the build counting the orchestrator).

## 3. The design as it stands

### 3.1 What K0 removed and what replaced it

- **The pre-engine sampling code is gone.** The old kernels (helper chain, frame sweeps, `*_from_sweep`, jet kernels,
  `build_input_jets`, the chunk estimator) were replaced by the engine; every remaining sampling function of
  `probing`, `apply`, `entries`, `ut3_sampling`, `utv_sampling` is one call of the engine, except the ambient
  transposes (CP factors, frame-free) and `dense_*` (`k0/prose_edits.md` §1; `K0_DESIGN_RESPONSE_r2.md`).
- **The old kinds are gone.** Fitting asks the data through `LeastSquaresOracle` (a frozen description of the kind and
  the jet shape `order`, no arrays) and `LeastSquaresBatch` (arrays only: the sample, `y`, the weight, the minibatch
  scale, the drawn indices).
- **The oracle's contract** (`backend/fitting.py` module docstring, K0 final text, `k0/prose_edits.md` §1): a fit is
  `f = ½<M r, r>`, `r = z(x) - y`, `M` the batch's data metric. The oracle returns bare quantities, before any
  projection: `Jp = 𝒥p`, `g = 𝒥ᵀ(M r)`, `JtJp = 𝒥ᵀ M 𝒥p` (and `Kp` bare), the minibatch scale inside `M` (it
  multiplies `g` and `JtJp`, not `Jp`). The geometry supplies `Π = geometry.project` (the gauge projection on the
  manifold; on the corewise geometry the identity, or the per-group mean of tied Tucker factors), so `J = 𝒥∘Π` and
  `Jᵀr = Π∘𝒥ᵀr`; `backend/optimizers` composes the two.
- **Uniform masking in the engine is layered** (measured, E1, E1c, E2): every operand is masked on entry, every output
  on exit; the tangent faces (`utv_*_transpose`) re-mask again in `_remasked_transpose_output`. Any one layer zeroes
  the padding on general inputs. The direction masks are load-bearing only at TT slack. Each sweep starts with ones on
  the real slots of its end bond only, so nothing broadcasts into padded boundary slots (the old statement that "the
  boundary-bond squash leaves junk" is no longer true; `K0_DESIGN_REVIEW_r3.md`).
- **`chunk_size` is accepted and ignored** by the engine's test helper and by the translation; the engine does not
  chunk.
- **`probing` stays the reference module for the signature style** (`k0/prose_edits.md`, preamble), though the pages'
  quoted exemplar `compute_mu` no longer exists (open item).
- **Scan floors are sanity guards, not tolerances**: they catch a scan that silently finds nothing. Values at K0:
  vocabulary `> 60` (84), call sites `> 90` (113), subscript literals `> 100` (208), jet literals `>= 29` (38), the
  sharding sweep `> 150` (228), backend modules `> 30` (47) (`K0_REVIEW_r1.md` §5).
- **Test principles applied**: re-base where the property is also the engine's, delete where the subject is deleted or
  has no engine analogue; each re-based oracle names no engine function; mutations prove each re-based test can fail.

### 3.2 `backend/packing.py` (K2)

**Forms.** A per-mode object is in one of two forms, read from the container alone: `'ragged'` for a tuple or list,
`'packed'` for one numpy or jax array (a 0-d array is packed; an empty tuple ragged; a traced array packed). "The
container is the form." `form_of(value)` returns `'ragged'` or `'packed'` (annotated `typ.Literal`) and raises a
`TypeError` for anything else. Internally one private reader `_form` returns the form or `None`, and each caller raises
its own message.

**Packers** (`K2_DESIGN_NOTE.md` §2.1):
- `pack_vectors(vectors, N=None, len_P=0)` → a new array `(d,) + F_in + lead + (N,)`: `F_in` the largest jet sizes
  over the modes (the first `len_P` axes are jet axes, their sizes may differ by mode); jet axes zero-filled, the edge
  zero-padded to `N` (default the largest width); every padded slot exactly zero; dtype the members' promotion; numpy
  or jax by the inputs; works under `jit` with `N`, `len_P` static. Refuses: not a tuple/list, a member neither array
  nor number, non-integer `N`/`len_P` (`TypeError`); no mode, `len_P < 0`, too few axes, disagreeing lead axes (the old
  message kept verbatim), `N` below a width (`ValueError`).
- `unpack_vectors(packed, mode_sizes)` → `packed[i, ..., :N_i]` per mode, views on numpy; refuses a sequence
  (`TypeError`), a wrong-length size list, a size outside `[0, N]`, no mode (`ValueError`).
- `pack_index(index)` → `(d,) + W` integer array; members may be arrays, ints or nested lists; equal shapes (no
  broadcasting), integer dtype. `unpack_index(index)` → tuple of views.
- **What packing loses:** the widths `N_i` and the per-mode jet sizes. `unpack(pack(v)) == v` exactly at `len_P = 0`;
  at `len_P > 0` each mode comes back with the largest jet sizes, zeros after (the same polynomial).

**Checkers** (on the ragged form against plain arguments; "checkers, not guarantees"; they run under `jit`):
- `check_vectors(vectors, order, shape)`, `check_index(index, shape)`.
- `check_{probe,apply}_data(y, sample, order, stack_shape=())`, `check_entries_data(y, index, stack_shape=())`: `y`'s
  checkers: `y` exact on `W`, each `C` axis `C`'s size or 1.
- `check_{probe,apply}_full_weight(full_weight, sample, order, stack_shape=())`,
  `check_entries_full_weight(full_weight, index, stack_shape=())`: each `W` and `C` axis its size or 1.
- The data checkers require a ragged sample (for probe because the widths are read off it; for apply and entries only
  `W` is read, so it is the module's one-form rule). They read the sample as the sample's own checker does, so a bad
  sample raises that checker's words, ending "check it first, with check_vectors" (or `check_index`).
- **No public checker** for `z`, `r`, `c` or any object with a direction stack `K` (the engine checks a held `c` or
  `Jp` exactly on every call; `check_probe_data` would be looser, letting `C` be 1), nor for the block weight (it has
  no forms and no edge; the engine, metrics and batch check it exactly).
- `sampling_variables.frame_stack_shape(frame)` gives `C` for any of the four frame forms (ragged frame, ragged point,
  uniform frame, uniform point), as Python ints; with `frame_shape` it gives a frame-holding user the checkers'
  arguments. (At HEAD `sampling_variables.frame_padded_width` also exists, added after K2.)

**Members and numbers.** A member of the input jets, of a probe object, or an apply/entries `y` or full weight must be
a numpy or jax array or a **number** (`numbers.Number`, `np.number`, `np.bool_`), and a number is read as a 0-d array:
it passes or fails by its shape (so the library's own `z` at one sample, a `numpy.float64`, passes its checker; a
number as an input-jet member fails by axis count with a `ValueError`). Anything else (an object whose `.shape` is not
its array's, a numpy string scalar) is a `TypeError`. Index members are exempt (ints and lists allowed), but must have
integer dtype.

**The rule of errors** (D1, ruled for the whole sampling layer): a wrong container (or a member that is neither array
nor number) is a `TypeError`; a wrong count, shape, size or dtype is a `ValueError`. `shape` and `stack_shape` must be
tuples or lists of ints (a numpy array refused). A jet shape is read by `contractions._read_order` everywhere.
**Messages:** checkers name their own parameters with no function prefix; packers, unpackers and `form_of` prefix
their name; jet-shape errors keep `_read_order`'s caller-naming message.

**Names in the module:** `vectors`, `sample`, `index`, `y`, `full_weight`; `shape` (in checkers) and `mode_sizes` (in
`unpack_vectors`) are the same tuple of mode sizes seen from two sides.

**The rule's statements.** After K2 the shape rule of `y` and the full weight is stated once in
`packing._check_against_z` (used by the new checkers, the old checkers until K3, the batch's `check`, the oracle) and
once in the engine (`_check_y`, `_check_full_weight`, until K5). The block weight's rule stays in
`jets._read_block_weight` (and the engine's `_check_block_weight`).

**`RaggedOrPacked`** = `typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)` in `common.py`: "the form
passed is the form returned". A list in gives a tuple out; mixed forms are a `TypeError`. Its docstring's first line
has no colon (napoleon renders "phrase: text" as "Type : phrase"). **No union alias** (the maintainer, decision 92): an
object merely held in either form is annotated with the union written out, `typ.Union[typ.Sequence[NDArray],
NDArray]`, or with its true type where that differs (`typ.Union[NDArray, numbers.Number]` for the apply/entries `y`
and full weight; the ragged entries index `typ.Sequence[NDArray]` with a shape comment saying members may be ints or
lists).

**Import graph after K2:** `packing` → `{common, contractions}`; `jets` → `{common, contractions, packing}`; `fitting`
and `ut3_operations` import `packing`. Autoapi documents a function only in its own module, so a `:py:` role to a
re-exported path resolves to nothing, silently even under `-W`.

## 4. Decisions

| source | decision | who | how firm | purpose and limit | in force? |
|---|---|---|---|---|---|
| `K0_DESIGN_NOTE.md` §7.1-§7.3 | Private helpers deleted by a closure over every module-level statement; the dead `_t3_apply_step`, `_t3_entries_step` deleted; imports unused after K0 (and already unused) removed, `uniform_fitting`'s `bfit` kept | agent (implementer); reviewer agreed | not recorded | complete deletion, verified by two independent inventories | done |
| `K0_DESIGN_NOTE.md` §7.4; review r1 M2 | `api_reference.rst` loses nine names gone since P16 plus `sampling_derivatives`; adding new names is P19's | orchestrator (ruled into K0 though a P16 leftover, against `BRIEF.md` "write it down, do not fix") | ruled | an index must not name a missing object | done; P19 part open |
| `K0_DESIGN_NOTE.md` §7.5; review r1 S3 | One permanent assertion of the deletion: the module's absence (`find_spec`), no export lists or name patterns | agent after reviewer | not recorded | avoid a test later slices must edit for unrelated reasons; avoid a hidden naming rule | yes |
| `K0_DESIGN_NOTE.md` §7.6 | Re-base where the property is the engine's too; delete where the subject is deleted or has no engine analogue | agent | not recorded | keep engine coverage, drop old-code coverage | yes (test principle) |
| `K0_DESIGN_NOTE.md` §7.10 | Library docstrings/comments naming deleted code fixed in K0, saying nothing of coming slices; pages' prose left to P19 | agent | not recorded | library prose is the rendered API | yes; leaves a P19 debt |
| `K0_DESIGN_NOTE.md` §8.1; handover §4 | Scan floors lowered 100 → 60 (two tests) and 400 → 150 (third, found in the build), with the count at K0 in a comment | orchestrator | ruled; third "confirmed by the orchestrator" | sanity floors against a scan that finds nothing; named literals rejected as pinning K5's code | yes; K5 may hit the call-site floor |
| `K0_DESIGN_NOTE.md` §8.2, §3.6 | Hygiene test's non-vacuity clause replaced by a negative control that patches three private masking points and asserts the zero-padding check fails | orchestrator, with reviewer M4 | ruled | the clause could not be satisfied by the engine (E1) | **REVISIT**: ties a test to private internals (`_UNIFORM_MASKS`, `_mask_variable`, `ufv_apply_variations_masks`); K5 had to repoint it |
| `K0_DESIGN_NOTE.md` §8.3 | `sum_over_probes` left in the test helper, renamed in P17 by name | orchestrator | ruled | avoid churn in files P17 rewrites | yes; still open at HEAD |
| `K0_DESIGN_NOTE.md` §8.4 | Per-kind direction-mask negative control deleted; its apply/entries cases added by K5's design note first, before masking changes | orchestrator | ruled | property does not hold for the engine in general position (E2); matters at TT slack | handed to K5 (check K5's survey) |
| `K0_DESIGN_NOTE.md` §4(a) | The agreement with the released 2026.5.0 kernels (a second implementation) is dropped from the suite; moved to Part 2's benchmark against the release | unclear ("by ruling (O-1, O-2)", outside my set) | ruled | cross-check of the dense reference's conventions | open for Part 2 |
| `K0_DESIGN_NOTE.md` §4(c) | Containment identities of the two-holes no longer tested explicitly (each side pinned separately) | agent | not recorded | "it does not matter" | yes (accepted loss) |
| `K0_DESIGN_RESPONSE_r2.md`; review r3 M1 | `fitting`'s module docstring keeps the factoring `J = 𝒥∘Π`, with `Π` defined for both geometries | orchestrator (addition), reviewer (wording) | not recorded | accuracy of the rendered API | yes |
| `k0/prose_edits.md` preamble; review r1 S2 | `probing` stays "Reference module for the signature style" | agent | not recorded | its kept functions carry the house form | yes; pages quote a deleted function (open) |
| `K2_DESIGN_NOTE.md` §8 D1; review r1 finding 9 | **One rule of exception types for the whole sampling layer**: wrong container `TypeError`; wrong count, shape, size, dtype `ValueError` | orchestrator ("ruled by the orchestrator for the whole sampling layer") | ruled | one predictable rule; matched K1's metrics | **REVISIT** (d): a layer-wide principle; ruling 53 had left it open for K3 or K7; the reviewer said it "needs the orchestrator's ruling" as a new principle |
| `K2_DESIGN_NOTE.md` §3, §9 O1 | Three public full-weight checkers; none for `z`, `r`, `c`, `K`-objects or the block weight | orchestrator, accepting the implementer's recommendation | ruled | `y` and a full weight differ on `W`; a flag would be a switch (G3) | yes |
| `K2_DESIGN_NOTE.md` §4, §9 O2 | Move the rule core `_check_against_z` into `packing` now, verbatim; engine's statement stays until K5 | orchestrator, accepting implementer (reviewer withdrew its own proposal) | ruled | two statements of the rule instead of three | yes |
| `K2_DESIGN_NOTE.md` §2.3, §9 O3 | Argument names `vectors`, `sample`, `index`, `y`, `full_weight`, `shape`/`mode_sizes` | orchestrator | ruled | one object, one name | yes; raises the `vectors[i]`-for-`x.probe(ww)` question (K3) |
| `K2_DESIGN_NOTE.md` §4, §9 O4 | `pack_vectors`/`unpack_vectors` defined in `packing`, re-exported by `ut3_operations` until K5; no new text names the old path | orchestrator | ruled | keep K2 additive | done (re-export gone at HEAD) |
| `K2_DESIGN_NOTE.md` §9 O5 | `RaggedOrPacked`'s constraint stays `typ.Tuple[...]` though lists are accepted (and become tuples) | orchestrator | ruled | no type checker runs on the library | yes |
| `K2_DESIGN_NOTE.md` §5.4; `K_ARC_DECISIONS.md` 92 (outside my set) | **No union alias**; `RaggedOrPacked` the one named type; the exact type written out in each signature | Nick, his own words (2026-12-01): "I lean towards option C. For the union, we can spell out the exact type in the function signature. The reader will not need to go searching for the definition." | **tentative in wording** ("I lean towards"), recorded as a ruling | readability: no lookup of a definition | **REVISIT** (d): the orchestrator's readings ("exact" = each site's true type; scope: "no slice edits a signature only to change its annotation") are Claude's; the "ruling" later drove the build review's finding 1 (four public checkers re-annotated `typ.Union[NDArray, numbers.Number]`, `K2_HANDOVER.md` §9) |
| `K2_DESIGN_REVIEW_r2.md` R2-1; response r2; D15 | A number is a 0-d array wherever the member test stands; exactly `numbers.Number`, `np.number`, `np.bool_` | reviewer, "accepted, as ruled" (orchestrator) | ruled | the library's own `z` at one sample is a numpy scalar | yes |
| `K2_DESIGN_NOTE.md` §8 D9 | Data checkers require a ragged sample also for apply and entries, where only `W` (which survives packing) is read | agent; reviewer agreed, calling it "the module's one rule, not a necessity" | not recorded | one form for all checkers | **REVISIT** (a, mild): a uniformity rule refuses a valid input |
| `K2_DESIGN_NOTE.md` §8 D10 | `_require_input_jets` copied into `packing` for one slice | agent | not recorded | sharing would change `check_sample`'s exception types in K2 | ended in K3 (the original deleted) |
| `K2_DESIGN_NOTE.md` §8 D11; review r1 finding 2 (build) | `xcat` and `affine_jet` return a tuple for any sequence | agent | not recorded | `RaggedOrPacked`'s contract; `xcat`'s 2026.5.0 signature already said tuple | yes; P19 note as a fix |
| `K2_DESIGN_REVIEW_r1.md` finding 8; response r1 | `affine_jet`'s mixed-form refusal becomes a `TypeError` in K2 | orchestrator | ruled | D1 | yes |
| `K2_DESIGN_NOTE.md` §8 D14 | `shape`/`stack_shape` must be tuples or lists of ints; an array is refused (old `check_sample` accepted one) | agent | not recorded | sizes are static; a jax array may be traced | yes |
| `K2_DESIGN_NOTE.md` §2.2 D2; response r1 finding 4 | Checker messages unprefixed; packers prefixed; jet-shape errors keep `_read_order`'s caller-prefixed wording | agent; exception accepted by reviewer | not recorded | one wording per argument across the library | yes |
| `K2_BUILD_NOTES.md` §7 B1 | One private form reader `_form`; each caller raises its own message | orchestrator, on the builder's finding | ruled | a user never reads about a function not called | yes; reviewer r1 had wanted a shared raising helper ("one wording"), left to K3/K5 |
| `K2_BUILD_NOTES.md` §7 B7; handover §5 | Two private `typ.Any`s tightened; eight left on private readers, each "because it reads any object and is what refuses a wrong one" | orchestrator | ruled | K1's lesson (decision 77) | yes; audit later |
| `K2_HANDOVER.md` §4 | `np.bool_` admitted by `_is_member` although outside the annotation | orchestrator (ruling on the r3 nit) | ruled | not recorded | yes |
| `K2_BUILD_NOTES.md` §7 | Build order: the re-export first, alone, then a targeted run; "If anything turns red there, stop and report" | orchestrator | ruled | a caller relying on old silent behaviour is a library finding | done (nothing red) |
| `K2_HANDOVER.md` §9 finding 3 | The `except` branch rebinding the parameter `what` left as is: "a local name would change two lines ... not one, as the ruling required" | orchestrator (a one-line limit on the fix) | ruled | not recorded | **REVISIT** (a): a size limit on a fix decided a readability question |
| `K2_HANDOVER.md` §9 finding 1 | Four public checkers annotated `typ.Union[NDArray, numbers.Number]` in their own blank-line groups | orchestrator, applying "the maintainer's ruling: a signature states the exact type" | ruled | annotate what Python can express (`CLAUDE.md`) | yes (see the decision-92 row) |

## 5. Open items

Status at HEAD was checked briefly with `grep` where noted; items scheduled for K3 to K7 belong to later surveys and
are listed so they can be ticked off there.

### 5.1 For P17

1. **`sum_over_probes` → `sum_over_samples` in the tests.** The test helper `tests/_derivative_data.py`'s keyword and
   its callers and labels: `_derivative_data.py` (6), `tests/oracle_sweeps/o1_ragged.py` (6), `o1_uniform.py` (6),
   `tests/test_dispatch.py` (6), `tests/test_manifold.py` (3), `tests/test_tucker_tensor_train.py` (3),
   `tests/test_uniform_probing.py` (31); about 61 lines. No library occurrence. The oracle sweeps' README asks for
   byte-closeness to the archive, so the `o1_*` labels need a decision. Source: `K0_DESIGN_NOTE.md` §8.3, §5;
   `K0_HANDOVER.md` §5. **Still present at HEAD** (63 occurrences in those 7 files).
2. **`chunk_size` in the translation and old-form tests.** `t3toolbox/optimizers.py` (the translation's old signatures
   and its docstring; at HEAD lines 160, 165, 170, 373), `tests/test_optimizers_frontend.py` (old call form, incl.
   `test_chunk_size_is_accepted_and_dropped`), `tests/test_dispatch.py` (`_uniform_pd_problem_jax`'s unread
   `chunk_size` parameter and two callers, two old-form `newton_cg` calls, a docstring). Goes with the translation.
   Source: `K0_DESIGN_NOTE.md` §5; `K0_HANDOVER.md` §4-§5. **Still present at HEAD.**
3. **The translation of the 2026.5.0 call form** itself stays until P17 (`K0_DESIGN_NOTE.md` §5). Its two positional
   `unpack_vectors` calls (`t3toolbox/optimizers.py:222`, `:243` at K2) were to be repointed by K5 "unless P17 is
   first" (`K2_HANDOVER.md` §6).
4. **`pp=` keyword**: one test-local dict use, `tests/test_fitting.py:436`; listed under "Left for P17" without an
   action. Source: `K0_HANDOVER.md` §5. Unclear whether anything is owed.
5. **`tests/oracle_sweeps/oracle.py:146`**: "the old forms above stay for the sweeps until the old kinds go" (the old
   kinds are gone); "for P17 or P19 to reword or drop". Source: `K0_RESPONSE_r1.md`; `K0_REVIEW_r2.md`. **Still present
   at HEAD.**

### 5.2 For P19 (documentation)

6. **Pages' prose naming deleted code** (16 pages; lines at `b5125f76`; `K0_HANDOVER.md` §5, full list in
   `k0/inventory_before_k0.md` §5): `docs/entries_apply_probe.md` 243-269 (the `compute_*` helper chain);
   `docs/fitting_and_optimization.md` 19, 247-264, 349 (`SamplingKind` and subclasses; two fenced lines);
   `docs/naming_conventions.md` 82, 88, 150, 160-164, 193; `docs/contributor/curvature_internals.md` 31, 102, 112, 114,
   122, 349; `docs/glossary.md` 404, 421, 461, 789; `docs/contributor/parameters_not_closures.md` 24, 28, 156, 187;
   `docs/contributor/scan_body_principles.md` 223, 228; `docs/contributor/deferred_and_rejected.md` 122, 257-260
   (`_wchunked_sum`, `max_chunk_size_within`); `docs/contributor/batching_internals.md` 66;
   `docs/contributor/ambient_derivative_transpose_note.md` 13; `docs/contributor/verification_records.md` 87;
   `docs/uniform_equivalence_contract.md` 118 (`sumsq_over_probes`); `docs/release_notes.md` (left on purpose).
7. **The signature-style exemplar is a deleted function.** `docs/contributor/signature_style.md:55` and
   `docs/reading_signatures.md:11` quote `compute_mu`'s signature as the house exemplar; a kept function of `probing`
   must replace it. Source: `K0_DESIGN_NOTE.md` §2.2; review r1 S2. **Still present at HEAD.**
8. **`docs/api_reference.rst`**: add the new names (the oracle, the batch, the engine's module) and `packing` in the
   hand-written module list (`:95-140`, under Sampling or Infrastructure). Source: `k0/prose_edits.md` §3;
   `K2_DESIGN_NOTE.md` §5.3 ("K0's decision 14"); `k2/REVIEWER_PRENOTES.md` §4.8.
9. **`docs/naming_conventions.md` module map**: `packing` has no family prefix (like `jets`, `contractions`); also
   names `is_packed`, `pack_if_ragged`, `pack_sample` (deleted in K5). Source: `k2/REVIEWER_PRENOTES.md` §4.8;
   `k2/sites_6229d101.md` §A.
10. **Pages naming the old packer home**: `docs/glossary.md:113` ("packed vectors": `pack_vectors`, `unpack_vectors`,
    `pack_if_ragged`), `docs/contributor/uniform_polymorphism.md:45`, `docs/uniform_equivalence_contract.md:114`.
    Source: `k2/sites_6229d101.md` §A-§B. At HEAD `uniform_equivalence_contract.md` already names
    `packing.pack_vectors`; the others unchecked.
11. **Upgrade note for 2026.5.0 users** (`K2_HANDOVER.md` §7): `ut3_operations.pack_vectors` / `unpack_vectors` (public
    in 2026.5.0) are now `packing`'s, with parameters renamed (`unpacked_vectors` → `vectors`; `packed_vectors` →
    `packed`, `unpacking_shape` → `mode_sizes`), stricter refusals (empty sequence, non-array/number member, `N` below a
    width or not an integer, size list of another length, size outside `[0, N]`, no mode), and removed from
    `ut3_operations` in K5; `common.xcat` now always returns a tuple for sequences, worded as a fix (its 2026.5.0
    annotation already said tuple); annotations `RaggedOrPacked`. `affine_jet`, `probe_data_metric` need no line (new on
    the branch).
12. **History phrases about "the old kinds" in five test files** (`tests/_fits.py:16-18`, `tests/test_fitting.py:39`,
    `tests/backend/test_uniform_fitting.py:339`, `tests/test_frontend_sampling.py:309` "outlives P20", plus
    `oracle.py:146`): judged true as history in K0; LOG.md lists them for P19. Source: `K0_RESPONSE_r1.md`.

### 5.3 For later K slices (check against the K3 to K7 surveys)

13. **K5: the apply and entries cases of `TestKpAtTTSlack`** (the direction-mask negative control at TT slack), added
    by K5's design note first, against the engine as it then was, before changing the masking. The harness builds
    probe data, so it is real work. Source: `K0_DESIGN_NOTE.md` §8.4; review r1 §4.4.
14. **K5: the hygiene control's three patch points** (`_UNIFORM_MASKS`, `_mask_variable`,
    `ufv_masking.ufv_apply_variations_masks`) must be pointed at K5's masking points, keeping the assertion that clause
    (c) fails. If a name is removed the patch raises; if masking moves elsewhere the control fails loudly. Source:
    `K0_DESIGN_REVIEW_r2.md` §3.
15. **K5: the call-site floor** (`> 90`, 113 at K0) is the floor most likely to trip when per-mode loops become single
    operations. Source: `K0_REVIEW_r1.md` §5.
16. **K3: the old checkers deleted** (`jets.check_sample`, `check_data`, `_check_of_type_of_z`, `_require_input_jets`);
    the frontend's ~30 calls (`tucker_tensor_train.py` 15, `manifold.py` 6, `uniform_tucker_tensor_train.py` 1) and
    the batch's `check` moved onto `packing`'s checkers; D1's rule carried there. Source: `K2_HANDOVER.md` §6. (At HEAD
    `jets` defines none of the four: likely done.)
17. **K3: end the core's acceptance of a probe object as one mode-leading array** (it contradicts "the container is
    the form"; the batch's `check` and the oracle reached it). Source: `K2_DESIGN_NOTE.md` §4; review r1 finding 7.
18. **K3: the message wording `vectors[i]`** relayed to a user who called `x.probe(ww)`. Source:
    `K2_DESIGN_REVIEW_r2.md` §4; response r2.
19. **K3: `pack_batch`'s `pack_index` branch.** Source: `K2_DESIGN_NOTE.md` §4; handover §6.
20. **K3/K5: a shared raising helper for form refusals** ("one wording"), which K2 declined ("whether K3 and K5 get a
    shared helper is theirs"). Source: `K2_DESIGN_REVIEW_r1.md` §1 (R6); `k2/REVIEWER_PRENOTES.md` §1.
21. **K4: `PackedVectors.pack`/`unpack` built on `pack_vectors`/`unpack_vectors`**; it must read the widths after
    `pack_vectors` returns (so the member test runs first). Caution: it maps `order` to `len_P`, so a probe `y` packed
    with its `order` would have mismatched jet axes zero-filled silently. Source: `K2_REVIEW_r1.md` §5;
    `k2/REVIEWER_PRENOTES.md` §1.
22. **K4: the uniform frontend's `entries` takes `pack_index`.** Source: `K2_HANDOVER.md` §6.
23. **K4 or K5: a backend function for a uniform frame's padded width `N`** (a backend user had to read
    `frame[0].shape[-1]`). Recorded by the orchestrator. Source: `K2_HANDOVER.md` §6; `K2_REVIEW_r1.md` §5. (At HEAD
    `sampling_variables.frame_padded_width` exists: likely done.)
24. **K5: remove the re-exports** of `pack_vectors`/`unpack_vectors` from `ut3_operations` with `is_packed` and
    `pack_if_ragged`; repoint callers (`ut3_sampling.py:79`, `:190`; `utv_sampling.py:53`; the translation; 23 test
    files). (At HEAD `ut3_operations` no longer names them: likely done.)
25. **K5: replace the engine's `_check_y` / `_check_full_weight` by the core** (messages change); **make the block
    weight's two statements one** (`jets._read_block_weight`, `sampling_variables._check_block_weight`); **read `C`
    with `frame_stack_shape`** instead of `np.shape(D[0])[:-2]` (`sampling_variables.py:1075` at K2); **delete
    `ut3_sampling.Vectors`** (and `utv_sampling`'s; gone at HEAD). Source: `K2_DESIGN_NOTE.md` §4 table; handover §6.
26. **K5/K6: the 30 import edges from non-uniform to uniform modules** (`sampling_variables`, `fitting`,
    `data_preparation` → `ut3_operations`), to end through `packing`; `data_preparation` imports a uniform module for
    `ut3_unscale_coordinates` ("K5/K6's"). Source: `k2/REVIEWER_PRENOTES.md` §4.7; `K2_DESIGN_NOTE.md` §4.
27. **K3/K4/K5: signatures take their exact types** as each slice next rewrites them: the batch's 6 fields (K3, K4,
    union written out), the engine's 9 (K5, union), the steps' 15 (K5, `RaggedOrPacked`). Source: `K2_DESIGN_NOTE.md`
    §5.4; handover §5.
28. **K7: hostile fixtures for an index with an empty sample stack** (`W = (0,)`) through `pack_index`,
    `unpack_index`, `check_index`, `check_entries_data` (they work; no test). Source: `K2_REVIEW_r1.md` finding 4.

### 5.4 The `typ.Any` audit (moved to the matcher arc)

29. **Eight private `typ.Any`s left in `backend/packing.py`**, each "because it reads any object and is what refuses a
    wrong one": `_form.value`, `_given.value`, `_is_member.value`, `_read_int.n`, `_require_index_members.index`,
    `_require_input_jets.vectors`, `_require_ragged_sample.sample`, `_check_data.sample`. Source: `K2_HANDOVER.md` §5.
30. **The 22 "not forms" entries of K1's 67-entry `typ.Any` table** (21 duck-typed or a caller's pytree, 1 predating
    K1) were left to "the audit"; whatever K3 to K5 did not take also goes there. Source: `k2/sites_6229d101.md` §E;
    `K2_DESIGN_NOTE.md` §5.4.
31. **`np.bool_` accepted by `_is_member` but outside the annotation** `numbers.Number` (left by ruling). Source:
    `K2_DESIGN_REVIEW_r3.md`; handover §4.

### 5.5 Part 2

32. **A benchmark/comparison against the released 2026.5.0 kernels** replaces the deleted bridge tests' agreement with
    a second implementation ("by ruling (O-1, O-2) that comparison moves to Part 2's benchmark against the release").
    Matters as a cross-check of the dense reference's conventions. Source: `K0_DESIGN_NOTE.md` §4(a).

### 5.6 Unscheduled

33. **Check-in on `t3_corewise_frame` / `ut3_corewise_frame`** ("after P19", plan §7, not in K0). Source:
    `K0_DESIGN_NOTE.md` §5. Content not stated in my documents.
34. **`tests/backend/test_uniform_curvature.py` docstrings name `uniform_least_squares_problem`** (gone in P16); still at
    HEAD (lines 25, 841, 858, 1648). Source: `K0_HANDOVER.md` §5.
35. **`tests/backend/test_curvature.py::_flat_inner` is unused** (still defined at HEAD, line 1025). Source: same.
36. **`TestTheEngineShardsOverW` has no `skipUnless(jax)`** though its `setUpClass` imports jax (it never had one;
    still none at HEAD). Source: `K0_HANDOVER.md` §5; `K0_REVIEW_r1.md` §7.
37. **`tests/backend/_curvature_oracles.py` docstring says "Two oracles" over three bullets** (still at HEAD). Source:
    `K0_HANDOVER.md` §5.
38. **`form_of` says `'packed'` while `sampling_variables.frame_form` says `'uniform'`** for the same layer; the reviewer
    wanted the docstring to explain the two words. Not taken up in the findings; status unknown. Source:
    `k2/REVIEWER_PRENOTES.md` §1.
39. **`_check_data`'s `except` branch rebinds the parameter `what`** (harmless; left by a one-line ruling). For a
    simplification pass. Source: `K2_REVIEW_r1.md` finding 3; handover §9.
40. **The `stack_shape=2` message reads "got a int"** (article nit). Source: `K2_DESIGN_REVIEW_r2.md` §4.

## 6. Story material

- **P20 became K0.** The deletion of the old code, planned as the last slice of Part 1, was moved to the front of the
  packing arc so that later slices would not have to keep old code working. It deleted 315 names (about 6,500 library
  lines; 11,434 deletions in all) in one afternoon: arc start 16:40, design approved about 18:00, commit 20:46, all on
  2026-11-25. About 2.0M tokens; the first implementer and the first reviewer both filled their contexts.
- **Independent inventories agreed.** The design reviewer wrote its own deletion scan before seeing the note; it found
  313 names against the note's 315, the difference being exactly the two dead functions the note chose to delete.
- **Reviews caught test logic, not only code.** A mutation offered as evidence could not fail (the identity it tested
  holds for any weight). The response replaced it with library mutations per kind, which then became the norm for
  proving that a re-based test can fail. A reviewer's own premise was wrong too (a dtype bug class it thought would go
  unguarded was already caught by `TestTheDtypeMatrix`), and it said so.
- **Prose reviewed as text before the build.** K0's rewritten docstrings went into `k0/prose_edits.md` and were
  reviewed in two rounds: one false sentence and five section headers of kept code that a mechanical delete rule would
  have removed. ("Comments are content.")
- **The engine made old safety tests vacuous.** Measurements (E1, E2) showed the engine's layered masks zero the
  padding even with one layer removed, so the old "non-vacuity" clause and the direction-mask control could no
  longer fail. They were replaced by a control that removes all three masking layers by patching private names, which
  then had to be carried to K5.
- **A design simulation missed a third floor.** The simulated K0 tree failed a vocabulary floor first, hiding a second
  floor in the same test; the build's suite run found it. A comment stating "86 at K0" was measured on the simulated
  tree; the build reviewer corrected it to 84.
- **K2: an "additive" module with a large paper trail.** One new module of 13 functions (879 lines, 794 lines of tests)
  took a 56 KB design note, three design rounds, build notes by a fresh builder (B1-B9), a second reviewer's
  preparation (F1-F5) and one build round: five readers before the build, about four hours (K1 committed 13:05, K2
  17:15, 2026-12-01).
- **A fix that broke something.** Round 1 asked the checkers to refuse members that are not arrays; the fix refused
  numbers, and so refused the library's own output (`x.entries(...)` at one sample is a `numpy.float64`). Round 2
  caught it (R2-1).
- **The maintainer's one call in these slices** (decision 92, 2026-12-01): "I lean towards option C. For the union, we
  can spell out the exact type in the function signature. The reader will not need to go searching for the
  definition." His "lean" was recorded as a ruling and extended by the orchestrator ("a signature states the exact
  type"). That extension then decided a later review finding.
- **A rule outliving its purpose, in miniature:** a ruling that a fix must change one line kept a confusing rebinding
  of a parameter, because the clean fix changed two lines (`K2_HANDOVER.md` §9).

## 7. Doubts

- **Commit hashes of the base.** `K0_DESIGN_NOTE.md` cites `b5125f76`, while `k0/inventory_before_k0.md`'s header says
  `5848e687` ("the K arc starts", a later dev-only commit). Both carry the same library, so this is probably harmless.
  Line counts of `sampling_derivatives.py` also differ: 3,534 in the note and the commit, 3,535 in the inventory.
- **Doctest counts.** The gate reports 320 module doctests passed after K0; the second reviewer's `DocTestFinder`
  counts 308 → 303 docstrings with examples. Both agree on "5 fewer"; the absolute numbers come from different methods.
  The insertion count is 378 in the handover and 381 by the reviewer's `git diff --stat`.
- **K2 targeted-run records disagree.** `K2_DESIGN_NOTE.md` §6.2 says "3 failed, 110 passed", but its closing "What I
  ran" says "2 failed, 111 passed". The second looks like a stale record from before the `:2201` edit was planned.
- **K2 module size.** The draft was 838 lines (`k2/prose_edits.md` §1), the handover says 879, and the commit shows 883
  insertions (the review's annotation edits added lines). Not a contradiction, only drift.
- **Numbering of K2's decisions.** D14 sits between D9 and D10, and D15 to D18 come from the second reviewer's F
  points. Cross-references by number need care.
- **"The maintainer's ruling" in `K2_HANDOVER.md` §9** ("a signature states the exact type") is not his wording. His
  words were "I lean towards option C ... spell out the exact type in the function signature". The handover presents
  the orchestrator's extension of a tentative lean as his ruling.
- **Rulings O-1, O-2, O-26, 4, 5, 29, 53, 64, 77, 78 and "K0's decision 14"** are cited but defined outside my set
  (`K_ARC_DECISIONS.md`, `PART1_PLAN.md`). In particular I could not see who made O-1/O-2, which dropped the
  comparison with the release.
- **Status of K3 to K5 items.** Items 16, 23, 24 and 25 look done at HEAD by grep (old checkers gone,
  `frame_padded_width` exists, re-export gone, `Vectors` gone). I did not verify items 13, 14, 15, 17, 18, 21, 26 or 27;
  the K3 to K7 surveys should.
- **Unknown content.** "The check-in on `t3_corewise_frame` / `ut3_corewise_frame` (after P19)" is named but not
  described in my documents.
