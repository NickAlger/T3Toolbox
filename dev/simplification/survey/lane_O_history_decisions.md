# Lane O: what grew since 2026.5.0, and which recorded decisions forced it

Surveyor's scope: the decision record (`dev/refactor/*`, `dev/validator/DECISIONS.md`, the howdoi findings, the
contributor docs) read against `git diff v2026.5.0 HEAD` and the code at `27b9341b` (branch `graded-messages`,
2026-12-08). Read-only; no tests run. Measurements are by script over the two trees (the brief's `metrics.py`, run
on an extracted `v2026.5.0` tree as well, outputs in `/tmp/claude-1000/s/525195514197/scratchpad/survey/laneO/`
`old.csv` / `new.csv`). "Code lines" = non-blank, non-comment body lines after the docstring; "doc" = docstring
lines; "valid" = body lines that look like checking (`raise`, `require_`, `isinstance(` ...).

Two cautions on reading the record. (1) `dev/refactor/*` describes the tree at `8530f679` (2026-12-05) and still
writes the old flat paths (`backend/sampling_variables.py`); the backend now lives in five folders
(`3249bc70`). (2) Some roadmap text is already stale against the code (example: `08_ROADMAP.md` §2 quotes
`_check_stacks`' docstring "A removable check, pending O-18"; that sentence is no longer in
`backend/sampling/sampling_variables.py:1178`). Where I cite a decision's effect, I checked the code.

---

## 0. Summary in one screen

- **Size.** Library 45,937 → 53,313 lines (+16%); tests 39,360 → 60,804 lines (+54%). In the library, docstrings
  grew most: 15,149 → 19,205 lines (+4,056); code lines 12,068 → 13,268 (+1,200); checking lines 718 → 1,184
  (+466, +65%); `raise` sites 387 → 605; `assertRaises`/`pytest.raises` in tests 349 → 679. Public functions and
  methods 1,381 → 1,344 (−37): the public surface shrank slightly in count, and grew in words.
- **The engine delivered its stated aim on its own ground.** 198 `contract` calls spread over four sampling modules
  became 92 `jet_contract` calls in one module (`backend/sampling/sampling_steps.py`); 151 defs of
  `sampling_derivatives.py` and 12 `SamplingKind` classes are gone; backend public sampling names 166 → 141. But the
  total sampling code is the same order (1,888 → about 2,040 code lines, plus about 200 more in `jet_contract`),
  because three new modules around the engine (`jets`, `packing`, `data_preparation`: 3,034 raw lines, 740 code
  lines, 2,100 docstring lines) carry the data-space and packing designs, and checking in the sampling layer went
  from 21 lines to 305. The capability grew too (jets in several variables, a typed data space with two weights,
  held variables, stacks and corewise calls on every kind), so this is not like-for-like.
- **Where recorded rulings, not the mathematics, put code** (details in §2 and §4): G3's split by kind as extended
  by agents (16 helpers → 28 functions, most with 1 to 9 code lines and 30 to 95 docstring lines); the size-1
  principle (a lean recorded as a ruling); the layer rule's refusal machinery and a second `LeastSquaresBatch`
  class; the orchestrator's exception-type rule with pinned refusal words (374 sites); the withdrawn "liberal in,
  canonical out" whose code stays by a 2026-12-06 instruction (engine selects every input and every output,
  `zero_padding=`, corewise `mask=`, real-slot comparisons); a fieldless `LeastSquaresOracle` kept as a value-hashed
  class after the kind moved to the batch; four dual-jet converters that no library code calls since the seed
  route.
- **The highest-cost standing rules** (§4): "two complete tiers" (frontend 662 public defs, 484 of them three or
  fewer code lines, 7,414 docstring lines); "structural problems always error" as widened, plus the exception-type
  rule and pinned words; "one operation per function" (G3); "the layer rule"; "every class gets `allclose` and
  `corewise_equal`"; "types written exactly"; the forward-compatibility floor (numpy 1.22 / jax 0.4.30).

---

## 1. What changed since v2026.5.0, by module

### 1.1 The tree

413 commits. `git diff --shortstat`: library +20,709 / −13,333 in 74 files; tests +28,639 / −7,195 in 89 files.

- **Removed modules:** `backend/sampling_derivatives.py` (3,535 lines, 57 public names; the old derivative and
  transpose kernels). Everything else was moved (the backend into `base/ algebra/ sampling/ optimization/
  reference/`, 2026-12-06, "unchanged"), and `t3toolbox/corewise.py` became `backend/base/corewise.py`.
- **New modules:** `backend/sampling/sampling_variables.py` (the engine, 2,332), `sampling_steps.py` (its steps,
  1,124), `jets.py` (input jets, flips, data metrics, derivative conversions, 1,974), `packing.py` (forms, packers,
  checkers, 948), `data_preparation.py` (block norms, equalizing, rescalings, 1,118),
  `backend/reference/sampling_definitions.py` (the dense reference, 3,529), five folder `__init__`s.
- **Rewritten in place:** `probing.py` (1,949 → 679), `apply.py`, `entries.py`, `ut3_sampling.py`,
  `utv_sampling.py` (now one engine call each), `backend/fitting.py` and `uniform_fitting.py` (the `SamplingKind`
  hierarchy replaced by `LeastSquaresOracle` + `LeastSquaresBatch`), `contractions.py` (+`jet_contract`,
  `GroupLengths`), the frontend `fitting.py` and `optimizers.py`.

### 1.2 Per module (only modules that changed materially)

defs / public / doc / code / valid, from `old.csv` and `new.csv`.

| Module (now) | 2026.5.0 | now | What the change was for |
|---|---|---|---|
| `sampling_derivatives.py` | 158 / 57 / 896 / 958 / 7 | deleted | old derivative/transpose kernels, replaced by the engine (K0) |
| `sampling/probing.py` | 57 / 34 / 715 / 458 / 13 | 11 / 8 / 390 / 114 / 15 | one engine call per function |
| `sampling/apply.py` | 15 / 10 / 188 / 131 / 1 | 8 / 8 / 314 / 59 / 8 | same; docstrings grew while code halved |
| `sampling/entries.py` | 13 / 10 / 101 / 86 / 0 | 8 / 8 / 324 / 55 / 12 | same; doc ×3, code ×0.6 |
| `sampling/ut3_sampling.py` | 27 / 25 / 176 / 127 / 0 | 13 / 13 / 76 / 65 / 13 | uniform twins of the above, one engine call + layout check |
| `sampling/utv_sampling.py` | 33 / 30 / 82 / 128 / 0 | 8 / 6 / 33 / 32 / 6 | same |
| `sampling/sampling_variables.py` | — | 60 / 14 / 430 / 667 / 83 | the engine: declared graph, closure, run, masks, checks |
| `sampling/sampling_steps.py` | — | 48 / 42 / 111 / 305 / 4 | the 47 step functions (92 `jet_contract` strings) |
| `sampling/jets.py` | — | 40 / 18 / 1,062 / 330 / 49 | `affine_jet`, flips, per-kind metrics, dual-jet and derivative converters |
| `sampling/packing.py` | — | 28 / 13 / 349 / 258 / 79 | forms (`form_of`), packers, six public checkers |
| `sampling/data_preparation.py` | — | 18 / 11 / 689 / 152 / 36 | per-kind block norms, rescalings, `ut3_unscale_coordinates` |
| `reference/sampling_definitions.py` | — | 104 / 54 / 1,782 / 539 / 35 | dense definition of every sampling variable (test oracle, public tier) |
| `base/contractions.py` | 10 / 1 / 72 / 204 / 18 | 25 / 3 / 201 / 405 / 36 | `jet_contract`, `GroupLengths` |
| `optimization/fitting.py` | 77 / 55 / 78 / 215 / 25 | 19 / 8 / 145 / 224 / 33 | 14 kind classes → oracle + batch |
| `optimization/uniform_fitting.py` | 53 / 42 / 109 / 143 / 8 | 2 / 2 / 69 / 54 / 6 | 12 uniform kind classes → `pack_batch`, `uniform_minimal` |
| `optimization/optimizers.py` | 85 / 31 / 482 / 794 / 61 | 95 / 33 / 545 / 832 / 72 | optimizers speak to (geometry, oracle, batch); four-element `aligned_padded_frame` |
| `optimization/geometry.py` | 87 / 77 / 218 / 313 / 15 | 94 / 81 / 278 / 369 / 26 | `point_data`, centers, `timing` on `aligned_padded_frame` |
| `optimization/optimizer_display.py` | 17 / 4 / 158 / 256 / 2 | 21 / 5 / 230 / 323 / 3 | weighted block tables; a second layout for ≥2 jet variables |
| `algebra/fv_operations.py` | 22 / 19 / 283 / 184 / 6 | 36 / 20 / 432 / 278 / 7 | P4 frame-consistency checkers (TD 4.2) |
| `fitting.py` (frontend) | 39 / 20 / 265 / 277 / 53 | 55 / 35 / 301 / 343 / 80 | frontend `LeastSquaresBatch`, `prepare_batch`, `local_model`, per-kind rescalings |
| `optimizers.py` (frontend) | 15 / 5 / 463 / 192 / 31 | 13 / 4 / 397 / 137 / 19 | one call form; the translation deleted (P17) |
| `uniform_tucker_tensor_train.py` | 99 / 93 / 557 / 309 / 32 | 115 / 104 / 674 / 456 / 82 | `PackedVectors`, `from_t3` refusals, packed sampling methods |
| `tucker_tensor_train.py` | 113 / 110 / 3,398 / 520 / 57 | 116 / 111 / 3,531 / 537 / 75 | sampling methods on the engine; `*_derivatives` methods gone |
| `manifold.py`, `uniform_manifold.py` | 93+89 defs | 87+84 defs | derivative methods gone; `zero_padding=` on uniform `randn` |
| `base/corewise.py` | 18 / 18 / 174 / 100 / 26 | 20 / 18 / 188 / 116 / 30 | optional `mask=` on seven functions |

Grew most (raw lines): the reference (+3,529, new), the engine (+2,332, new), `jets` (+1,974, new), `fitting.py`
frontend (+228 net, 1,832 lines churned), `backend/optimizers` (+219), `uniform_tucker_tensor_train` (+445).

### 1.3 Public API, before and after

| | 2026.5.0 | now |
|---|---|---|
| public defs (functions + methods), whole library | 1,381 | 1,344 |
| frontend public defs | 651 | 662 |
| backend public defs | 730 | 682 |
| top-level public names (module level, functions + classes) | 613 | 602 |
| backend sampling public names (six modules → `sampling/`) | 166 | 141 (+54 in `reference/`) |
| frontend sampling methods named `probe*/apply*/entries*` | 54 | 42 |
| `t3toolbox` package exports | 6 model factories out | `PackedVectors`, `local_model`, `LeastSquaresOracle`, `LeastSquaresBatch`, `affine_jet`, `index_to_one_hot` in |
| `allclose` / `corewise_equal` definitions | 28 | 27 |
| library docstring lines | 15,149 | 19,205 |
| library checking lines | 718 | 1,184 |

So the count of public things is flat; what grew is the words per thing and the checking per thing.

### 1.4 Did the refactor deliver "one engine replacing families of hand-written code"?

| | 2026.5.0 (`sampling_derivatives`, `probing`, `apply`, `entries`, `ut3_sampling`, `utv_sampling`) | now (`sampling/*`) |
|---|---|---|
| raw lines | 7,625 | 9,701 (engine 3,456; jets + packing + data_preparation 3,040; wrappers 2,205) |
| code lines | 1,888 | 2,037 (engine 972; jets/packing/data_preparation 740; wrappers 325) |
| docstring lines | 2,158 | 3,778 |
| checking lines | 21 | 305 |
| `contract` call sites | 198 in four modules | 92 `jet_contract` in `sampling_steps.py` |
| plus elsewhere | old `SamplingKind` classes (`backend/fitting` 215 + `uniform_fitting` 143 code) | `jet_contract` (+~200 code in `contractions.py`); `reference/` 3,529 raw lines (539 code) |

Verdict (high confidence on the numbers): the engine replaced the scattered kernels and halved the contraction
sites, as promised. It did not make the sampling layer smaller: the code that went out of the kernels came back
as the declared graph plus the data-space and packing layers, and the checking and docstrings around them. The
engine itself (972 code lines for every kind, grade, layout and stack) is the part that pays; the growth is in
the three modules beside it and the wrappers' docstrings.

---

## 2. The recorded decisions, and the code each shaped

Sources: `09_DECISIONS.md` Part C (decisions in force), Part B (to revisit), A1–A3 (answered 2026-12-07/08), and
`dev/validator/DECISIONS.md`. "Firm" is as the record labels it. Assessment letters as in the lane brief:
**a** follows from the mathematics; **b** software choice with a mathematical reading; **c** uniformity or tidiness
whose code costs more than its benefit; **d** preserves earlier behaviour or interface; **e** bitwise equality or a
particular padding content; **f** later reversed or superseded (code from the reversed state noted); **g** narrow
occasion, applied broadly. "Code checked" means I found the named code; counts are mine.

### 2.1 Ground rules and scope

| Id (source) | Date | Ruling, one line | Firm | Code it shaped (checked) | Assess |
|---|---|---|---|---|---|
| C.0-1 (RD 12) | 11-15 | Compatibility is not a reason; break now | firm | whole refactor. Yet compatibility code survives: `optimizers._refuse_the_old_form` (`optimizers.py:146`), `padded_frames._update_stores`' 2026.4.0 message (`backend/algebra/padded_frames.py:67`), the display's "2026.5.0 table" path for ≤1 jet variable beside a new layout (`optimizer_display.py:160-180`), float 0/1 masks still accepted "as before" (`sampling_variables.py:1577`, KD 149) | a; the residue is d |
| C.0-5 (O-6) | 11-16 | Two users, two tiers; backend never imports frontend; no safe mode in the backend | firm | frontend copies of backend helpers that add the checks (`fitting.probe_rescale_coordinates` 94 lines over `data_preparation.probe_rescale_coordinates` 106; `apply_*` 73 over 85); backend recognizes the frontend `PackedVectors` by its type's name to word refusals (`jets.py:232`, `packing.py:190,202`, `sampling_variables.py:1371`, `optimization/fitting.py:308`) | b; read as "every operation" → g |
| C.1 (TD 1.1–1.3) | 11-15 | What may be redesigned; "principles to help guide judgement" | guidance | scope of the arc | — |
| C.1 (TD "two parts") | 11-16 | Part 1 = what is computed, Part 2 = how; Part 2 adds optional args only | not recorded | `over_orders`/`form` plumbing fixed by layout (91 mentions in `sampling_steps.py`); no chunking on the branch | b |
| VD 2 | 12-03 | Every public backend function calls the matcher | firm | not built; 440 functions in backend `__all__` | g (planned) |
| VD 3 | 12-03 | Matcher arc between Part 1 and Part 2 | firm | — | — |

### 2.2 The engine and jets

| Id | Date | Ruling | Firm | Code (checked) | Assess |
|---|---|---|---|---|---|
| TD 6.1, O-8 | 11-16 | One public engine; held variables in a frozen `HeldVariables` | firm | `sampling_variables.sampling_variables` (310 lines, 81 code), `HeldVariables` | a/b |
| TD 6.4 | 11-15 | Every variable at every grade can be wanted and held | firm | `_closure`, `_check_held`, `HeldVariables`; library itself holds `xi, mu, nu, eta, r` and the two seeds | b (general beyond its callers) |
| TD O-18, P10 | 11-16/20 | Engine checks what it needs to run; stack checks stay ("Strongly agree") | firm | `_check_stacks` 67 code, `_read_K` 29, `_read_setting` 38, `_require_uniform_engine_arguments` 40, `_check_form` 21: about 200 of the engine's 667 code lines | b; size is c |
| TD 5.4 | 11-16 | Literal contraction strings per placement at the call site | firm | 47 step functions, 92 strings; 497 signature lines for 305 code lines | a (earns its keep) |
| TD 5.4 / B.1 | 11-16 | `GroupLengths(P,W,K,C)` record at every call ("ambivalent ... let's go with it") | tentative | 67 library lines | b, cheap |
| TD 5.2 | 11-17 | One set of steps for both layouts; mask once | firm | engine `_masked` on entry; steps mask-free | a/b |
| TD 2.1–2.3 | 11-15/17 | Taylor coefficients only; derivative data converted outside by standalone functions | firm | `jets.probe/apply_derivatives_to_taylor`, `*_taylor_to_derivatives`, `prepare_*_derivative_data`, `derivative_block_weight_to_taylor` | a |
| RD 116 | 11-17 | One jet group of any number of axes, box truncation | firm | `jet_contract` generality (contractions code 204 → 405); ≥2 variables loop (`contractions.py:485,899` "PART 2") | a; who uses m≥2 not checked |
| TD O-36 | 11-17 | `order` a tuple only; an integer raises | firm | readers in `jets`, `packing._require_input_jets` | a/b |
| TD O-44 | 11-17 | `order=()` default on sampling functions; trap documented | not recorded | the trap is in docstrings (e.g. `LeastSquaresOracle` doc) | c; conflicts with O-36 (B.5) |
| TD 2.9 | 11-15 | Scan or loop over orders, chosen by the plan; Part 1 by layout | firm | `form='scan' if uniform else 'loop'` (`sampling_variables.py:2322`); `form` keyword on every step | b; half-present option (§5) |
| TD 6.3 | 11-16 | One backend function behind each frontend method; no adapters | firm | the 37 wrapper functions in probing/apply/entries/ut3/utv (325 code, 1,137 doc lines) | b |
| TD 9.3, VD 15–16 | 11-15, 12-03 | Correct = the definitions; dense reference public in its own tier | firm | `backend/reference/sampling_definitions.py` | a |
| P1P O-49, A1 | 11-20, 12-07 | Corewise direction is a raw core pair; corewise ops stay methods | firm | 9 `*_corewise_*` methods per tensor class | a |
| RD 58–59 | 11-15 | A corewise call passes `(B,G)` for the frame; no double sweep | firm | engine `_corewise` branch | a (performance) |
| P9a ruling 3 (B.2) | 11-20 | A `Vc` given to apply/entries is read by nothing and accepted | orchestrator | engine signature | c |
| K5 D2 (B.2) | 12-04 | The `'w'` echo keeps the sample's own dtype | agent | `sampling_variables.py:2330` (`sample if (name == 'w' and w_given)`) | c, small |

### 2.3 Data space and weights (the M arc and K1)

| Id | Date | Ruling | Firm | Code (checked) | Assess |
|---|---|---|---|---|---|
| AUD 1, DMP Q2 | 11-21/22 | Transposes take `c ∈ Y`, no weight inside; a separate public function applies `M` | Nick agreed | 42 transposes take `c`; `*_data_metric` | a |
| C.0-10 | 11-21 | Silent covector→vector conversion without the option of weights is a type error | not recorded | the whole M arc; `c` naming; type comments | a |
| DMP Q9 | 11-22 | Dual-jet converters backend-public, frontend-private | Nick agreed | `probe/apply_jet_to_dual_jet`, `probe/apply_dual_jet_to_jet` (4 public, ~285 doc lines, 3–4 code lines each). Since the seed route **no library code calls them** (search: only their own doctests in `jets.py` and 4–5 test files) | b; now c (purpose shrank) |
| DMP Q6 | 11-22 | Weight input is `ω`, squared inside | Nick agreed | `jets._metric` | b |
| PN 3d | 11-24 | Two weights, `M = γ·block_weight²·full_weight²` | not recorded ("this design is better") | `_metric`, `_read_block_weight`, `_read_full_weight`, batch fields | a (a diagonal metric factored into a per-block and a per-entry part) |
| PN §13.7 (B.1) | 11-25 | Size 1 only on stack axes `W`,`C`; `y` exact on `W`; modes agree | "leaning towards", recorded as ruled | `packing._check_against_z` (67 lines, 33 code); the "modes agree" refusal | c/g |
| PP §13.3 (B.3) | 11-25 | Metric and block norms split per kind (G3 extended to "the structural check of its arguments") | agents; Nick "acceptable, but maybe ... reconsidering the batch design" | `probe/apply/entries_data_metric`, `probe/apply/entries_data_block_norms`; `entries_*` = apply at `order=()` | c/g |
| PP §12.1 | 11-25 | `k!` goes into the block weight only | orchestrator, "no objection" | `jets._taylor_block_weight`, `prepare_*` | b |
| PP §12.2 (B.5) | 11-25 | `derivative_block_weight_to_taylor` stays kind-free, with a known silent misreading | orchestrator | `jets.py:1531` | c (inconsistent with G3, kept for name economy) |
| LOG 1133 (A6 row 1) | 11-21 | Minibatch misfit scaled `n/b`, regularizer unscaled | orchestrator; Nick "leave for now" | `minibatch_scale` (48 lib lines) | open |
| TD 2.5 | 11-15 | Default weight ones, "subject to change" | tentative | `None` = ones throughout | b |
| C.8 | 11-22 | Weighted block sums `<r, M r>` per block | not recorded | oracle `_y_metric_y_terms` (40 code) | a |
| KD 40/47/53 | 12-01 | `_metric` the one place weights are squared; lowest-precision dtype | orchestrator | `jets._metric`, `_lowest_precision_dtype` | b |

### 2.4 Ragged and packed (the K arc)

| Id | Date | Ruling | Firm | Code (checked) | Assess |
|---|---|---|---|---|---|
| PN 1c | 11-24 | The container is the form; no mixing, no guessing | firm in his words | `packing.form_of` | a/b |
| INV §9.6, PN 1c | 11-24 | **The layer rule**: each layer takes and returns its own form; nothing converts; a wrong form raises naming the converter | Nick's view, not recorded | `_require_layout` (38 lib lines), `_ragged_refusal_end`/`_packed_refusal_end`, refusals naming `pack_vectors`/`.unpack()`/`.array`; tests `test_ragged_sequences.py` 1,626 + `test_packing.py` 852 + `test_packed_frontend.py` 1,115 | b; the refusal apparatus is c |
| INV §10.9 O2 | 11-24 | Ragged entries index = numpy multi-index (tuple of `d` arrays); one array refused | Nick, overruling Claude | `packing._require_index_members`, `pack_index`, `unpack_index` | a (matches `x.to_dense()[idx]`) |
| PN 3c, §2.5 | 11-24/25 | `PackedVectors(array, mode_sizes)`; no arithmetic; padding not validated | not recorded | `uniform_tucker_tensor_train.py:123-300` (~180 lines), `common._rebuilt` | a (packing loses `N_i`; the pair is the faithful object) |
| PN 3a/3b | 11-24/25 | Packing in `backend/packing.py`; checkers on plain arguments; "checkers, not guarantees" | not recorded | six public `check_*` with 1–2 code lines and 10–36 doc lines each, called by no backend code but `LeastSquaresBatch.check` (`packing.py:60`) | c |
| PN §13.4 | 11-25 | Probe helpers ragged only | Nick agreed | `jets._require_ragged` refusals; frontend copies in `fitting.py` | b |
| PN 3e | 11-24 | No Python loop over the `d` slices of a packed array; program-size test | not recorded | `tests/test_dispatch.py::TestTheProgramIsTheSameInD` | a (performance) |
| PN B1 | 11-25 | Kind and order live in the batch | not recorded | backend batch static fields | a |
| PN B2, PP §14 | 11-25 | A frontend batch of `PackedVectors`, named like the backend's; public `unpack()` ("I lean ... Ok sounds good") | not recorded | two `LeastSquaresBatch` classes (backend ~250 lines, frontend ~230), `prepare_batch` refusing the backend class, module-qualified `repr`s and messages (B.5 "the name collision forced ...") | c |
| G3 (INV §10.5, PN 1b) | 11-24 | One mathematical operation per function, one return type; split by kind | "agreed"; Claude advised a one-off, Nick chose the principle | 16 kind-switched helpers → 28 functions (`jets.py` 18 public functions with 1–9 code lines and 30–95 doc lines each; `data_preparation` 7 per-kind publics; `packing` 6 per-kind checkers); 34 test sites pick a function from a dict keyed by kind | c/g |
| KD 160–161 | 12-04 | Every `aligned_padded_frame` takes `timing` and returns four elements (G3 on a diagnostic switch) | plan; break "told" | `geometry.py:419,967`; `optimizers._aligned_padded_frame` (the one checked call) | c; also breaks a released protocol |
| KD 85(c) (B.2) | 12-01 | Wrong container `TypeError`; wrong count/shape/size/dtype `ValueError`; refusals name the fix; words before `;` pinned | orchestrator | 605 `raise` sites (387); 374 pinned sites; 679 test raises (349); refusal tables of 150–388 rows per slice | c |
| B.3 "structural always errors", widened | 12-02..05 | Refuse inputs that ran and gave right answers (data at another jet shape in rescalings, list members of a sample, generator stores, a number member on oracle sums, `x.entries(np.array(...))`) | orchestrator | K6/K7 refusals | g |
| K2 D9 (B.2) | 12-01 | Data checkers require a ragged sample even for apply/entries, where only `W` is read | agent ("the module's one rule, not a necessity") | `packing._require_ragged_sample` | c |
| KD 141–142 | 12-03 | A packed array of other mode sizes at the same `N` is accepted: a stated precondition | orchestrator | engine docstrings | a (not checkable on packed data) |
| KD 117 | 12-02 | `allclose` and `corewise_equal` on every runtime class, `PackedVectors` included | Nick "Yes" | `PackedVectors.allclose` (50 lines), `.corewise_equal` | c |
| KD 92, 157 (B.1) | 12-01 | "Spell out the exact type" (a lean) → "the type written is exactly true" | tentative recorded as ruled | long union annotations; `RaggedOrPacked` TypeVar (24 lib lines) | g |
| KD 128 | 12-03 | `vmap` over old pytree classes "nice-to-have ... not worth bending over backwards" | not recorded | yet `common._rebuilt` recognizes a private jax class by name (`common.py:590`) for the new classes, with tests | g (the ruling was not followed for new classes) |

### 2.5 Padding and masking

| Id | Date | Ruling | Firm | Code (checked) | Assess |
|---|---|---|---|---|---|
| G2 / PN §13.5 | 11-24/25 | "Liberal in, canonical out"; masking by selection the engine's one mechanism | "accepted in principle, pending a check" → recorded as ruled | engine selects every floating input (`sampling_variables.py:2300-2309`) and every output on exit (`:2328-2332`, `_mask_variable` :1588); oracle `_selected` (`optimization/fitting.py:514`); `data_preparation._selected` (:1019); `utv_*` twins then re-mask by product (`utv_sampling.py:101` `_remasked_transpose_output`) | f (withdrawn 12-06); code remains per C.10 |
| KD 198 | 12-05 | `ut3_unscale_coordinates` keeps zeroing its TT supercore | firm | `data_preparation.py:893` (124 lines, 41 code) | e |
| KD 190 (J1, J2) | 12-05 | Uniform `corewise_equal` compares real slots only; `utv_corewise_inner` selects | Nick | `mask=` on seven `corewise` functions (52 mask lines in `base/corewise.py`, none at the release), `_mask_children`, `_selected`, `common._supercore_real_slots` | e/f |
| KD 200 | 12-05 | Uniform corewise `retract`, `project`, `to_ut3` return zero padding | Nick | `common._select_real_slots` (8 lib mentions) | e/f |
| KD 212 | 12-05 | `zero_padding=` on uniform `randn`/`randn_like` ("Medium confidence. Not precedent.") | tentative | 29 lib lines in `uniform_manifold.py`, `uniform_frame_variations_format.py`, `shared_geometry.py`; `uniform_manifold._keep_raw_padding` | e/f |
| KD 219 (fixes A, B) | 12-05 | `sum_stack` masks before summing; `squash_tails` and TT orthogonalizations return zero Tucker padding | Nick | six lines | a for `sum_stack` (a real wrong answer); e for the rest |
| C.10 | 12-06 | Padding is don't-care; nothing promised; any masking means; **"Leave the code alone"** for what was built | "for now" / plain | all of the above stays | — |
| KD 149 (B.2) | 12-03 | Masks read as host booleans; 0/1 float masks keep running | agent | `_masked`'s `np.asarray(..., dtype=bool)` | d |
| KD 191 | 12-05 | `project` returns the frame it was given (the same object) | not recorded | `UNIFORM_COREWISE.project` | b (frames compared by identity) |
| KD 199 | 12-05 | `local_model(frame=F)` keeps `F` | medium confidence | 3 lines in `fitting.local_model` | b |

### 2.6 Fitting layer and frontend

| Id | Date | Ruling | Firm | Code (checked) | Assess |
|---|---|---|---|---|---|
| TD 3.4 | 11-16 | Kind a plain string, closed; the oracle the extension point | Nick agreed | the `SamplingKind` lattice deleted (`backend/fitting` 77 → 19 defs, `uniform_fitting` 53 → 2) | a (a large simplification) |
| TD 8.2/8.3 | 11-16 | The oracle: a hashable description with no arrays and one operation `query` | firm | `LeastSquaresOracle(ValueHashedFields)` has **no fields** since K1 moved kind/order into the batch (`optimization/fitting.py:567`); it is a function held in a value-hashed class | f in effect (its fields left; the class stayed) |
| TD 8.1 | 11-16 | `LocalModel` holds local information; `residual`, `jacobian` stay | firm | `fitting.LocalModel` | a/b |
| TD 6.7, O-16 | 11-16 | Equalizing data is standalone preparation; preparation functions in both tiers | firm | `data_preparation` + frontend copies | b; both-tiers → c |
| P1P O-16 | 11-16 | Frontend users fit without the backend | firm | 6 re-exports + 2 frontend rescalings in `fitting.py` | b |
| P16 D1 | 11-21 | `point_data(x_cores)` a required geometry member | Nick agreed | `geometry.py:394,626` | b |
| KD 179–180 | 12-05 | Same-frame guard structural in every mode (masks, shape, mode sizes) | reviewer/orchestrator | `fitting._require_at_frame` (19 code) | a (fixed a real released bug); the "structural" widening is b |
| KD 125 | 12-02 | Adam on a manifold geometry warns "ill-advised and unsupported" | not recorded | `optimizers.py:249` | b |
| TD O-24 → P17 | 11-16, 12-08 | Old call form translated until P17, then deleted | firm | deleted (−285 lines); refusal `_refuse_the_old_form` remains | d (residue) |
| C.7 (12-08) | 12-08 | `point_value_and_gradient` removed ("very weakly lean") | weak | added `49de8fdf` (+60), removed `70febd4b` (−60); nothing left | f, clean |
| TD 8.4, O-42 | 11-15/20 | Per-block error table; at ≥2 jet variables one column per multi-index | firm | `optimizer_display._format_table`: the "2026.5.0 table" for m≤1 and another layout for m≥2 | b, with a d branch |
| KD 22 | 11-25 | `flat_draw(batch, batch_size)` | orchestrator | `optimization/optimizers.py` | b |

### 2.7 After the packing arc (2026-12-06 to 12-08)

| Id | Date | Ruling | Firm | Code (checked) | Assess |
|---|---|---|---|---|---|
| `from_t3` slice | 12-06/07 | Converters to uniform refuse a padded size below a rank | Nick ordered | `common.require_pads_cover` (+20), six converters | a (silent truncation fixed) |
| C.5 (A3), VD 17 | 12-03, 12-07 | A transpose's `c` enters the engine as a seed of type `Y`, flipped: `JtJp_seed` (12 transposes, carries `K`, holdable) or `w_tilde` (6 second-order) | firm on the route; "Go with B" | `JtJp_seed` (65 lib lines), `jets._flipped_held`; reference +62 | a (type-correct), but a new engine node rather than a plain input `c` (left to the matcher arc) |
| C.5 stacks principle | 12-07 | A derived variable carries a stack exactly when its definition does; general inputs may carry any meaningful stack | Nick | `w_tilde`/`g` never carry `K` | a |
| C.5 flip | 12-07 | The word is "flip"; public `probe_flip_jet_axes`, `apply_flip_jet_axes` | firm | rename 138/138 lines (`903bda7c`) | a / nomenclature |
| C.5 (12-08) | 12-08 | A transpose's `c` or a direction with a `C` axis of size 1 stays refused | firm | engine stack checks | b |
| C.5 (12-08) | 12-08 | No helper composing scoring in derivative form | not stated | none | a (smaller surface) |

### 2.8 Validator rulings (`dev/validator/DECISIONS.md`, none built)

| Ruling | Firm | What it would generate | Assess |
|---|---|---|---|
| 1 explicit `match_shapes` call in every body + a lint | agreed | one call per function; a lint | b |
| 2 every public backend function calls it | firm | ~440 functions | g (revises "no backend guarantees"; conflicts with `packing.py:60`'s "checkers, not guarantees") |
| 4 comments keep shapes spelled out | firm | — | a/b |
| 6, 11 names, frozen dataclasses | firm/agreed | `backend/shape_patterns.py` | — |
| 8 messages helpful; reviewed messages may change | firm | frees the 374 pinned refusal words | relaxes KD 85(c) |
| 9 signature-check mode in CI or as a release gate | agreed | test infrastructure | b |
| 10 duality lint where typing is declared | firm | a lint | b |
| 12 numpy broadcasting out of the language; `~G` kept for the two packing size-1 rules | agreed | depends on PN §13.7 (a lean) | g (bakes in a tentative rule) |
| 13 kind-dependent shapes `probe: … | apply: … | entries: …` | agreed | — | b |
| 15–16 dense reference exempt; "reference" tier | firm | done (`backend/reference/`) | a |
| 17 the seed route | firm | done 12-07 | a |
| 18 `typ.Any` audit opens the arc | relayed | — | — |

---

## 3. The arcs told plainly

### 3.1 The packing arc, K0 to K7 (2026-11-23 to 12-05)

**The question that started it.** Should the uniform sampling functions accept ragged per-mode vectors (a tuple of
arrays of widths `N_i`) and pack them silently? Since July 2026 they did (the "packedness mirror": pack on entry,
unpack the output to match). The scouting audit found one wrong answer from it: a ragged vector of the wrong width
was silently zero-padded (finding F1). The fix for F1 alone is one width check where the packing happens.

**What the investigation decided (11-24).** Nick chose, against Claude's recommendation to absorb conversion in the
engine, no automatic packing at all: the *layer rule* (each layer takes and returns its own form), with reasons he
gave (a user packing in a loop is "almost certainly suboptimal" and should see the cost). Three library-wide
principles were added the same day: **G1** (a width that differs from the mode size is the user's bug), **G2**
("liberal in, canonical out": read no padding, return zero padding; Claude's wording, Nick agreed, widened the same
day to every public function), **G3** (one mathematical operation per function, one return type; Claude advised a
one-off for `pack_data`, Nick chose the principle). The planning (four critic rounds) then redesigned the weights
(two weights, Nick: "this design is better"), set the size-1 principle (his "leaning towards", recorded as ruled),
moved the kind into the batch, and named the frontend's packed type.

**Slice by slice.**

| Slice | What it decided and built | What has since been reversed or withdrawn |
|---|---|---|
| K0 (11-25) | Deleted the old kernels first (−7,194 lines, 315 names) so no rule needed an exemption list | — (a good call) |
| K1 (12-01) | Two weights `M = γ·bw²·fw²`; `y` exact; kind and order into the batch; the metric split per kind (G3 extended to "the structural check"); 172 red tests between parts; ~19 h, ~12M tokens | The M arc's one-weight design, `blocks_to_weight`, kind-free `data_metric` (all M1/M2 public names) |
| K2 (12-01) | `backend/packing.py`: `form_of`, packers, six public checkers "not guarantees"; `RaggedOrPacked`; the orchestrator's exception-type rule for the whole layer | — |
| K3 (12-02) | Ragged layer takes sequences only; entries index = numpy multi-index; 376-row refusal table | — |
| K4 (12-03) | `PackedVectors`; a second, frontend `LeastSquaresBatch`; frontend takes one form per layer; `_rebuilt` for `vmap` on old jax | — |
| K5 (12-04) | Uniform backend takes packed only; the engine **selects** every input and every output; junk matrix of 5,056 runs, "every output finite and bitwise the clean run" | Selection as "the one mechanism" and the output guarantee: withdrawn 12-06; **code kept** (C.10) |
| K6 (12-04) | G3 applied to the remaining kind-switched helpers (`*_derivatives_to_taylor`, block norms, rescalings) and to `aligned_padded_frame`'s `timing` switch (always four elements) | — |
| K7 (12-05) | A junk-coverage registry test, hostile test helpers (`inf`/`nan` by default), a testing-page rule; the same-frame guard bug fixed | First design (a plugin wrapping the library in every test) rejected by Nick as out of proportion; the registry, `_hostile.py` and the rule **removed 12-06**; `tests/_junk.py` (finite junk) remains |
| 12-05 pieces | `mask=` on seven corewise functions; zero padding from uniform corewise `retract`/`project`/`to_ut3`; `zero_padding=` keyword; a guidelines page | Page withdrawn 12-06; **code kept** (C.10) |

**What the code looks like now.** `backend/sampling/packing.py` (948 lines: 258 code, 349 doc, 79 checking);
`PackedVectors` and the frontend batch with `pack`/`unpack`/`prepare_batch`; `_require_layout` in 38 library
lines; the engine's entry and exit selection plus the utv twins' second masking; 28 kind-first helpers; two
weights and a size-1 rule enforced in `_check_against_z`; refusal messages that name a fix (some by recognizing
frontend class names from the backend); three test files of about 3,600 lines about forms and refusals; leftovers
of the padding guarantee in four frontend classes and `corewise`.

**The simplest design in hindsight** (my reading, medium confidence). The mathematics asks for three things: a
per-mode object is an element of `⊕_i (lead ⊗ ℝ^{N_i})`, packing is a zero-padding embedding whose left inverse
needs the `N_i`, and the data metric is a diagonal. That gives: (1) the uniform layer takes packed arrays; the
frontend's `PackedVectors` carries the `N_i` (this is in the code and is right); (2) one width check where ragged
becomes packed (the F1 fix); (3) one full weight of `z`'s shape, with a per-block weight as a factor (the two-weight
design is a fair reading of the diagonal; whether the size-1 allowances earn their rule is open). What came on top
and is not forced by the mathematics: G3's per-kind split of functions that compute the same thing on differently
shaped arrays; G2 and its selection, guarantees and tests (withdrawn, code kept); the exception-type rule and its
refusal tables; the second batch class; six one-line public checkers; the refusals of inputs that used to run. The
arc's own records say K5–K7 each took 12 to 18 hours and 8 to 13 agents.

### 3.2 The data-metric arc, M0 to M5 (2026-11-21 to 23)

Question: why does `t3_probe_corewise_hessian` take no weights? Nick: weighting should be first-class, and a silent
covector→vector conversion without the option of weights "should be viewed as a kind of type error". An audit
proposed, and he agreed, the opposite of his first request in letter: transposes take `c ∈ Y` and hold no weight;
`M: Y* → Y` is a separate public call. M0 renamed the jet group `J → P` (1,579 scripted edits); M1 added
`data_metric` beside the old code; M2 made `y`, the weight and residuals "of the type of `z`" with meaningful size-1
axes, and moved every caller; M3 weighted the block sums and the display; M4 renamed `residual → c` (42 functions);
M5 wrote algebraic types into 99 signatures and a `Type` column the tests check. **Reversed within a week by K1:**
the one-weight design, `blocks_to_weight`, the kind-free `data_metric`, `check_weight`, `prepare_derivative_data`,
`pack_data`. **What stands:** the typing (`J: X → Y*`, `Jᵀ: Y → X*`, `M`), `c` with no weight, Taylor
coordinates, weighted block sums, type comments, `P`. The typing is mathematics (a); what it left in code beyond
the arguments' names is the type tests (`test_sampling_typed.py` 545, `test_transposes_typed.py` 306, the laws
`_typing_laws.py` + `test_type_laws.py` 416) and the four dual-jet converters, which since the seed route no
library code calls. Simplest in hindsight: the same typing, with the weights designed once (K1's form), not twice.

### 3.3 The flip, the seed route, `from_t3`, P17 (2026-12-06 to 12-08)

- **`from_t3`** (`c76a3fb7`, +70): converters to uniform silently truncated when a padded size was below a rank; now
  they raise (`common.require_pads_cover`). A correctness fix; small; (a).
- **"Flip"** (`903bda7c`, ±138): the word for reversing jet axes, "turn" → "flip". Nomenclature only.
- **The seed route** (`92ccf195`, +402/−169 over 13 files): 18 transpose wrappers had put `c ∈ Y` into the engine's
  `Jp` or `r` slot (type `Y*`); numbers were right only because no weight was passed. Now `c` enters flipped as a
  seed: `JtJp_seed` (a new holdable node carrying `K`; a "result-style name outside the letter grammar") for the 12
  transposes, `w_tilde` for the 6 second-order ones. Public `probe_flip_jet_axes`/`apply_flip_jet_axes`. Type
  hygiene the mathematics asks for (a). The alternative noted and left to the matcher arc: an engine input named
  `c`. The dual-jet converters lost their last library use here.
- **P17** (`d3199249`, −285): one optimizer call form; the translation deleted; a 9-line refusal of the old form
  remains. **`point_value_and_gradient`** added (`49de8fdf`) and removed the next day (`70febd4b`); nothing left.

---

## 4. Rules that generate code

Estimates are order of magnitude, from the counts named. "Relaxing" says what it would allow, not that it should be
done.

| # | Rule | Where stated | Code it generates | Tests it generates | What relaxing would allow |
|---|---|---|---|---|---|
| R1 | **Two complete tiers**: the backend lets raw-tuple users do everything the frontend does; the frontend is frozen dataclasses whose methods unpack, call the backend, re-wrap; "preparation functions in both tiers" | `CLAUDE.md` "What belongs in the backend" and "Three aims"; C.0-5 (firm, "all the important operations"); TD O-16 (firm) | Every operation twice. Frontend: 662 public defs, **484 with ≤3 code lines**, 7,414 docstring lines (frontend total code 3,138). Frontend re-checked copies of backend helpers (`fitting.probe/apply_rescale_coordinates` 167 lines); two `LeastSquaresBatch` classes (~480 lines); backend naming frontend classes by type name (4 sites) | Each method tested in both tiers; frontend test files ~ a third of the suite (not split exactly) | His words were "all the *important* operations". Read narrowly, a frontend method that only forwards could be dropped or reduced to a pointer, and the frontend batch could be the backend's. Thousands of docstring lines, hundreds of methods |
| R2 | **Every operation has a uniform twin** that equals the ragged one on real entries | `CLAUDE.md` "Ragged and uniform"; `docs/uniform_equivalence_contract.md`; `docs/contributor/uniform_polymorphism.md` | uniform-named defs: 558 (code 3,525, doc 2,940, sig 2,205); three uniform frontend modules (4,859 lines). In sampling the twins (`ut3_sampling` 13, `utv_sampling` 8) are one engine call plus a layout check, since the engine already serves both layouts | `test_uniform*` + `backend/test_u*` 8,837 lines; equivalence checks | The layer pays its way outside sampling (vectorization). In sampling, a single function that dispatches on the frame's container (`frame_form` already does) would remove ~19 twin functions (~600 raw lines) and `_require_layout`; it conflicts with the layer rule's "refuse the other layout, naming the twin" |
| R3 | **The layer rule**: each layer takes and returns its own form; no sampling function converts; a wrong form raises naming the converter | INV §9.6, PN 1c (Nick's view, firmness not recorded); `04_DESIGN` §2.3 | `_require_layout` (38 lines), refusal-ending helpers, `packing.py` 948 lines, `PackedVectors` ~180, `pack_batch` 104, frontend batch `pack`/`unpack` ~90, `prepare_batch` 49 | `test_ragged_sequences.py` 1,626, `test_packing.py` 852, `test_packed_frontend.py` 1,115 | The rule's purpose (make a costly pack visible) needs only "uniform takes packed"; it does not need every refusal to be a reviewed, pinned message. Accepting a tuple where a tuple is unambiguous would cost the purpose; dropping the refusal tables would not |
| R4 | **Structural problems always error**, widened to inputs that worked; plus **exception type by kind of mistake** (container `TypeError`, shape `ValueError`), **refusals name the fix**, **words before `;` pinned**, **order of checks specified and tested** | `CLAUDE.md` "Errors and checks" (firm); KD 53/78/85(c) (orchestrator); `08_ROADMAP` §2c tension 4–5 | `raise` sites 387 → 605; checking lines 718 → 1,184; sampling checking 21 → 305; `_ragged_refusal_end`, `_packed_refusal_end`, type-name sniffing of frontend classes | test raises 349 → 679; refusal tables of 150–388 rows per K slice; 374 pinned-word sites | Unpinned words (VD 8 already allows changing them); the orchestrator's type rule dropped; inputs that run correctly accepted again (B.3 list). The matcher arc replaces much of the shape checking |
| R5 | **Junk in, clean out / masking by selection** (withdrawn 12-06; code kept by "Leave the code alone") | G2 (PN §13.5); K5; KD 190, 198, 200, 212, 219; C.10 | Engine: select every floating input + every output (`_masked`, `_mask_variable`, `_UNIFORM_MASKS`/`_SIZE_MASKS` tables, ~75 lines); oracle `_selected`; `data_preparation._selected`; `ut3_unscale_coordinates` (41 code); utv twins re-mask by product (`_remasked_transpose_output`); `mask=` on 7 corewise functions (52 mask lines); `zero_padding=` (29 lines, 4 classes, `_keep_raw_padding`); `_select_real_slots`, `_supercore_real_slots`; real-slot `allclose`/`corewise_equal` | `test_sampling_uniform.py` 748 (junk matrix, `TestJunkIsNeverRead`); `_junk.py`; zero-padding tests | Under C.10 the engine needs its inputs' padding inert (zeroed by any means) before contractions; output selection, the twins' second mask, `zero_padding=`, `mask=` and `ut3_unscale_coordinates`' zeroing exist for a guarantee that is no longer made. Perhaps 150–250 library lines and a few hundred test lines. Note: some uniform outputs that feed other functions rely on zero padding (`ut3svd_supercores` "zero padding in" as precondition, KD 219); check each before removing |
| R6 | **Bitwise equality / bitwise-clean padding** as evidence and as a property | K-arc evidence practice (B.3: "most slices from M0 to K7 still made bitwise equality their main evidence"); pre-refactor `pad_safe_svd` contract | In this arc mostly in tests and records, little in code. Pre-existing code: `linalg.pad_safe_svd`'s "bitwise zero on padded rows" guarantees (`base/linalg.py:571-615`); `t3_svd`/`ut3_svd` route the trivial partition to "the literal unshared sweep (bit-identical)" (`t3_svd.py:75,98,340`, `ut3_svd.py:71,89`); `_remasked_transpose_output` docstring "bit for bit" | `test_data_metric.py:182` "old block weighting bitwise"; M0's hash identity, K5's 1,320/1,384 bitwise arrays | Low confidence that much code goes: the svd dispatch branches are the one code candidate I saw (other lanes own those files). The "old block kept bitwise" in padded frames is mathematics (the new frame contains the old), not compatibility |
| R7 | **G3: one mathematical operation per function, one return type**, extended to "the structural check of its arguments" | INV §10.5, PN 1b (Nick, not recorded); PP §1.4 extension (agents) | 16 helpers → 28 functions; e.g. `jets.probe_jet_to_dual_jet` 4 code / 95 doc, `apply_jet_to_dual_jet` 3 / 72, `entries_data_metric` (apply at `order=()`), `entries_data_block_norms`; `aligned_padded_frame` four-tuple | 34 test sites build dicts keyed by kind | Nick's own criterion ("split when the *computation* depends on the kind") keeps the probe/apply split where the computation differs and merges the rest; roughly 10 public functions and ~500 docstring lines |
| R8 | **Types written exactly** in signature comments, one argument per line, algebraic types; no alias for a union | KD 92/157 (a lean, extended); M5; `signature_style.md`; VD 4 | library signature lines 8,333 → 9,100; long unions; `RaggedOrPacked` | type tests ~1,270 lines (`test_sampling_typed`, `test_transposes_typed`, typing laws) | The matcher arc formalizes this; a lean "no alias" need not mean "the most exact type" |
| R9 | **Every public function documented in full with a runnable example**, docstrings written and reviewed before code (K1 onward) | KD 2, 12, 28, 45, 51(b) (B.3: "Comments are important ... When in doubt, do the review" widened); `doctest_style.md` | library docstrings 15,149 → 19,205; sampling 2,158 → 3,778; typical K-arc function: 1–9 code lines, 30–100 doc lines | doctests run in the gate | Out of scope for this pass (docs later), but it is the largest single generator of lines |
| R10 | **A new function gets a dispatch (jax/jit) test case** | `CLAUDE.md` "Verification and testing"; `testing_strategy.md` table check 4 | — | `test_dispatch.py` 3,301 → 4,523 lines | A jit test per family instead of per function |
| R11 | **Explicit equality on every runtime class**: `allclose` and `corewise_equal`, `==` and `hash` refused | KD 117 (Nick "Yes"); `common.py:556-575` mixin | 27 definitions; `PackedVectors.allclose` 50 lines | each tested | Classes that are containers of one array (`PackedVectors`) could compare `.array` |
| R12 | **Every variable at every grade wantable and holdable**; wanting never changes a value | TD 6.4 (firm) | `_closure`, `_check_held`, `HeldVariables`, holdable `JtJp_seed` | `test_held_variables.py`, `test_sampling_graph.py` | General; the library holds 5 names and 2 seeds. Keep (it is the engine's design) but it explains part of the engine's checking |
| R13 | **The engine checks every stack exactly** | TD O-18 + P10 ("Yes, keep the checks. Strongly agree.") | ~200 of the engine's 667 code lines (`_check_stacks`, `_read_K`, `_read_setting`, `_require_uniform_engine_arguments`, `_check_form`) | `test_sampling_stacks.py` 462 | Matcher would replace; a size-1 axis broadcasting silently is a real hazard, so some check stays |
| R14 | **Numerical checks only in frontend safe mode; backend offers checkers and runs none** | `CLAUDE.md` "Errors and checks" (firm); O-6 | frontend re-checking copies; public backend checkers called by nothing in the backend (`packing` 6, `check_coordinate_scales`, frame-consistency residuals from P4: `fv_operations` 184 → 278 code) | checker tests | Fine as a principle; the *public* checker per kind (R7 × R14) is the multiplier |
| R15 | **Forward compatibility numpy 1.22↔2.x, jax 0.4.30↔0.10** | `CLAUDE.md` "What this is" | `common._rebuilt` (placeholder leaves, a private jax class read by name); `sampling_definitions._einsum` `optimize='greedy'`; CI floor leg | `test_jax_absent.py` grew +291 | Dropping the floor removes the `vmap` workaround and its tests |
| R16 | **Value-hashed frozen classes, parameters as fields** (compile keys) | `parameters_not_closures.md`; `ValueHashedFields` | `ValueHashedFields.require_parameters_are_fields` (a guard written against user `SamplingKind` subclasses, which no longer exist; see `dev/OPEN_QUESTION_extension_surface.md`); `LeastSquaresOracle` is such a class with no fields | — | With no fields, the oracle could be a function; the guard's purpose is gone |
| R17 | **Literal contraction strings per call site; step functions with table signatures** | TD 5.4 (firm); `CLAUDE.md` "To contract arrays" | 47 step functions; 497 signature lines for 305 code lines | — | Keep: this is the interpreter that pays (§6) |
| R18 | **Messages and code for the previous release's call forms** | none stated as a rule; habit | `_refuse_the_old_form`, `_update_stores`' 2026.4.0 message, the display's 2026.5.0 table path, float masks "as before" | tests that pin them | C.0-1 says compatibility is not a reason; these are small |

The four that cost most for what they buy, by this count: **R1** (as read: "everything" rather than "the
important operations"), **R4** (the widened refusals, the type rule and pinned words), **R7** (G3's extension),
**R5** (code kept for a withdrawn guarantee). R9 is the largest in lines but belongs to the docs pass.

---

## 5. Deferred, parked or half-present in the code

Each checked with a search over `t3toolbox/`, `tests/`, `examples/`, `docs/` (excluding `docs/_build`).

| Item | State in the code | Evidence |
|---|---|---|
| Scan or loop over orders (`over_orders`, a Part 2 option) | Threaded through every step as a `form` keyword (91 mentions in `sampling_steps.py`, 108 lib lines), fixed by layout; no user handle | `sampling_variables.py:2322` |
| Trial-point policies (b) and (c) (TD 4.3, firm, default (b)) | Only (a) built; no option exists | no `trial_policy` in lib |
| Engine option to skip input masking (PN 2) | not built; its premise ("canonical outputs") is withdrawn | no match |
| Sample chunking | gone since P16; `chunk_size` only in stale test helpers (`tests/test_dispatch.py:2124,2151,2229`) and an absence assertion (`test_optimizers_frontend.py:457`) | |
| `sum_over_probes` | gone from library; 63 test lines still use the name (`tests/test_uniform_probing.py:334,381,...`, a test named `test_sum_over_probes_is_W_sum`) | stale vocabulary |
| Junk-in-clean-out remnants | engine output selection; utv double mask; `zero_padding=`; corewise `mask=`; `_select_real_slots`; real-slot equality; `ut3_unscale_coordinates` zeroing | §4 R5 |
| K7 guard | registry and `_hostile.py` removed 12-06; `tests/_junk.py` (finite junk by default) stays | `ls tests` |
| Dual-jet converters | 4 public functions with no library caller since the seed route | §2.3 |
| `_grouped_einsum` | no caller; a comment says every contraction routes through it | `base/contractions.py:69,108` |
| `_DIRECTION_MASKS` | a table read only by a test | `sampling_variables.py:768`; `tests/test_sampling_graph.py:175-179` |
| `HISTORICAL` table | in tests only (frozen contraction expectations) | `tests/test_contractions_interpreter.py:85` |
| `ValueHashedFields.require_parameters_are_fields` | guard for user kind subclasses that no longer exist | `common.py:671` |
| `common._rebuilt` | `vmap` workaround for jax 0.4.30 on new classes, while the old classes' repair is parked (KD 128) | `common.py:580`, `fitting.py:1227`, `uniform_tucker_tensor_train.py:1896` |
| Contraction order inside a step (Part 2) | marked by comments and an expected-failure test | `contractions.py:485,490,899,906` |
| Typed engine with a dual-jet group `Q` | not built | — |
| `t3_corewise_frame` check-in | open; function used in 17 lib lines | `07_REMAINING_PART1.md` |
| Minibatch regularizer scaling | open with Nick; `minibatch_scale` built as orchestrator ruled | A6 row 1 |
| `Vc` accepted silently by apply/entries | as ruled (P9a) | B.2 |
| A1's `t3_corewise_frame` deletion "if unused" | used | — |

---

## 6. Planned work that overlaps this arc

**The matcher / validator arc** (`08_ROADMAP.md` §2; `dev/validator/`). It is meant to replace hand-written shape
checks (19% of body lines; `TuckerTensorTrain.validate` 43 lines → one pattern; `pack_vectors`' 24 checking lines
→ 7; `check_probe_data` with helpers ~60 → 3). Overlap: R4 and R13 above are exactly its target, so simplification
should not hand-rewrite checks the matcher will replace; but three things the simplification arc could settle first,
because the matcher would otherwise bake them in: (i) ruling 12 keeps `~G` for the two size-1 rules, which rest on a
lean (PN §13.7); (ii) ruling 2 ("every public backend function calls the matcher", ~440 functions) multiplies by the
number of public backend functions, so shrinking the backend surface first (R1, R7) shrinks the matcher's work;
(iii) the pinned refusal words (374) and the tested order of checks are a migration cost the arc must pick a
convention for. Also: the six public `packing.check_*` functions and `check_coordinate_scales` become one-line
pattern matches or disappear.

**The `typ.Any` audit (V0).** Nick asked that it be done "from a reasoned list and not from a grep". The survivors
are concentrated in duck-typed protocol arguments (`regularizer: typ.Any` at 13 sites, the batch `Union[...,
object]`, `optimization/optimizers.py` ~109 lines at `8530f679`) and in private refusal helpers that read "any
object" to refuse it (K2's eight in `packing.py`). If simplification removes refusal helpers or the second batch
class, the audit list shrinks; do simplification first or together.

**Part 2 (performance).** Overlaps: `over_orders`/`form` plumbing and the scan-vs-loop choice; trial policies; the
skip-masking option (its premise is gone); chunking returns as "an ordered tuple of scans" with `hold` lists, and
the oracle's fixed hold list becomes a plan field; contraction order inside a step. A simplification that removes
the engine's output selection or the twins' double mask touches the same code Part 2 will tune; a simpler engine
entry makes Part 2 easier. The benchmark against 2026.5.0 has not run; simplification that changes the engine
should keep that comparison possible (`dev/archive/.../bench/` scripts need a 2026.5.0 checkout).

**The traced-masks idea** (`dev/howdoi/IDEA_traced_masks_for_part2.md`, roadmap 4e). Masks are host numpy, hashed
into compile keys (`ValueHashedMasks`, `require_concrete_masks`), so every rank change recompiles. Selection
(`where(mask, x, 0)`) works with traced masks; product masking with host masks does too, but mask construction on
the host (the engine's `_masked` builds the AND on the host) does not. So simplification of R5 should not, without
thought, remove the property that the sampling functions mask only on entry and exit: that is what makes the idea
"look easy" for the CG loop. Keep the masking in few places, whatever the mechanism.

**"A simplification pass"** (`08_ROADMAP.md` §6). Its listed candidates overlap this survey: hand-written validation
(→ matcher), "the requirements that made functions long" (R9, R4), over-literal junk-in-clean-out (R5), layered
masks in the engine (the twins' double mask), duplicated helpers in `fv_operations` (three copies of code from
modules it cannot import), private helpers used across modules (`jets._lowest_precision_dtype` imported by two
modules), `fitting._frontend_frame` repeating `frame_form`, `_DIRECTION_MASKS`. This arc is that pass, started
early; the roadmap's own placement note says a pass after the matcher sees less checking and a pass before Part 2
lets Part 2 build on simpler code.

**P19 (documentation) and the howdoi bug fixes.** P19 will write release notes for every behaviour change; every
public function simplification removes saves an upgrade note. The promoted howdoi fixes (16 silent wrong answers)
are correctness work independent of this arc, except items 29 and 120 (A13) and the four `zip` truncations, which
the matcher would catch.

---

## 7. What earns its keep

- **The engine and its declared graph** (`sampling_variables` + `sampling_steps`): 972 code lines serve three kinds,
  four grades, two layouts, stacks `W`, `K`, `C`, jets in several variables, corewise and manifold calls. It halved
  the contraction sites and put them in one file with literal strings. The growth is around it, not in it.
- **`jet_contract` and `GroupLengths`**: one interpreter for jets; the `GroupLengths` record was an "ambivalent" call
  but costs little.
- **The dense reference** as a test oracle that shares no code with the engine.
- **Closing the kind** (`SamplingKind` lattice → oracle + batch): 130 defs of the old fitting backends gone.
- **`PackedVectors` carrying `mode_sizes`**: the faithful object for a packed per-mode vector.
- **The typing of the data space** (`c ∈ Y`, `M: Y* → Y`, the seed route): it removed a silent wrong answer for
  weighted users and reads as the mathematics.
- **The entries index as numpy's multi-index**: the same object as `x.to_dense()[idx]`.
- **K0 first**: deleting the old kernels before writing rules avoided exemption lists.

---

## 8. Themes

1. **A rule for one case, applied to every function.** G3 began as "split `pack_data` per kind so each signature
   states its types" and became 28 functions; G2 began as "sampling data padding is junk" and became output
   guarantees, selection, a registry and keywords; "spell out the union" became "the type written is exactly
   true"; "Comments are important ... when in doubt, do the review" became full docstrings reviewed before code. The
   principle that would settle these: a ruling applies to its occasion unless widened in his words.
2. **Checking grew faster than code.** Sampling checking 21 → 305 lines; library raises 387 → 605; tests that assert a
   refusal 349 → 679. Much of it is the shape checking the matcher is meant to absorb; some of it refuses inputs
   that worked (B.3).
3. **The data-space design was built twice in a week** (M arc one weight, K1 two weights), and the second build
   carried the first's public names forward until deleted. The dual-jet converters are the last public piece whose
   library use ended.
4. **Code kept for withdrawn guarantees.** C.10's "Leave the code alone" (2026-12-06) was a stop instruction, not a
   judgement that the code earns its keep; the code it protects is listed in §4 R5.
5. **Classes that outlived their fields.** `LeastSquaresOracle` (no fields), `ValueHashedFields`' subclass guard,
   the second `LeastSquaresBatch` (exists so a packed member has one type).
6. **Words per function.** Typical K-arc public functions: 1–9 code lines, 30–100 docstring lines, a signature
   table, a refusal table row. The public count did not grow; the words did (+4,056 docstring lines).

---

## 9. Not determined

- Who uses jets in two or more variables (the reason for the loop-over-multi-indices code); I did not search
  T3Polynomial or the examples for `order` tuples of length ≥2.
- Whether removing the engine's **output** selection changes any number a caller depends on (`ut3svd_supercores`
  states zero padding in as a precondition, KD 219); needs a trace of which uniform outputs feed which functions.
- The exact size of frontend tests per tier (R1) and of uniform tests (R2): estimated from file names.
- `t3_svd`/`ut3_svd` "bit-identical" dispatch: seen in comments; not read in depth (another lane's area).
- The validator survey's counts are stale (`08_ROADMAP` §2 "First step on resuming"); my counts are from the
  current tree.
- Firmness labels are as `09_DECISIONS.md` records them; I did not re-read the archived logs to verify each.
