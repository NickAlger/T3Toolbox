# Lane L: nomenclature

Surveyor's report, 2026-12-08, branch `graded-messages` at `27b9341b`. Read-only. The full per-term table is
`/tmp/claude-1000/s/525195514197/scratchpad/survey/lane_L_glossary_terms.csv` (249 rows). The scripts that produced
it are in `/tmp/claude-1000/s/525195514197/scratchpad/survey/L/` (`extract.py` parses the glossary, `corpus.py`
tokenizes the library, `count.py` counts, `classes.py` holds my class for each term, `clusters.py` groups them).

**How the counts were made.** Library `.py` files were tokenized: identifiers (NAME tokens) form column (a);
strings and comments form column (b) (this mixes docstrings with `contract` strings and error messages, which is
what a reader meets). Columns (c) docs outside the glossary (`.md/.rst/.tex`, excluding `_build`), (d) `tests/`,
(e) `examples/` are raw text. A term is searched by its main phrase (case-insensitive, hyphen/space/underscore
interchangeable, plural allowed) plus its code names (exact identifiers; a name with a leading or trailing `_` is a
substring). Common English words (core, mode, stack, data, frame, sample, level, switch, ...) are flagged
`count_unreliable_common_word`. The class column is my judgement; the classes are as in the brief (M U D X H S R).

---

## 1. Map of the vocabulary

### Where the vocabulary is written down

| Source | Size | What it holds |
|---|---|---|
| `docs/glossary.md` | 801 lines, **249 entries**, 170 listed aliases, a 27-row symbol-collision table | the user-facing vocabulary; created 2026-11-10 with ~241 entries already (git), so it catalogued an existing vocabulary rather than growing one |
| `dev/refactor/02_GLOSSARY.md` | 618 lines: 48 process terms, 88 design terms, 26 letters, 38 sampling-variable names, 49 renames | the sampling refactor's own vocabulary; explicitly excludes the docs glossary's |
| `docs/naming_conventions.md` | 258 lines | the naming grammar: about 18 rules and 8 cataloged exceptions (section 4 below) |
| `docs/contributor/naming_rules.md` | 15 lines | which parts of a name carry meaning |
| `dev/glossary_naming_decisions*.md` | 2,265 lines | the 2026.5.0 docs pass: a 599-row consistency work list |
| the code's own surface | frontend: **239 distinct public function/method names, 166 distinct parameter names**; `newton_cg` alone has **45 parameters** (`t3toolbox/optimizers.py:322`) | what a user actually types |

### The 249 glossary entries by class and section

| Section | M | U | D | X | H | S | R | total |
|---|---|---|---|---|---|---|---|---|
| Tensor formats and layers | 25 | 20 | 4 | 16 | 0 | 1 | 0 | 66 |
| Frames, tangents and representations | 15 | 12 | 21 | 4 | 0 | 0 | 4 | 56 |
| Fitting and sampling | 7 | 12 | 4 | 0 | 9 | 2 | 0 | 34 |
| Optimization | 13 | 15 | 8 | 0 | 2 | 1 | 7 | 46 |
| Conventions and testing | 2 | 13 | 18 | 13 | 1 | 0 | 0 | 47 |
| **total** | **62** | **72** | **55** | **33** | **12** | **4** | **11** | **249** |

Read plainly: a mathematician reader already has a quarter of the page (M). A user must learn 72 library terms (U)
to use the public API. The other 115 entries (D, X, H, S, R: 46%) name internals, implementation devices, history,
duplicates or research. 89 entries have **no code identifier at all** (D 23, M 20, X 14, U 12, H 9, R 8, S 3): they
are words of the prose only.

### The 249 entries by feature (cluster)

| Cluster | terms | M | U | D | X | R | H | S |
|---|---|---|---|---|---|---|---|---|
| T3 format, ranks, linear algebra | 30 | 23 | 5 | 2 | 0 | 0 | 0 | 0 |
| frames and tangents (core math) | 20 | 9 | 7 | 4 | 0 | 0 | 0 | 0 |
| **uniform layer: masks, padding, jit keys** | 36 | 3 | 1 | 2 | **30** | 0 | 0 | 0 |
| **padded / aligned frame** | 27 | 3 | 1 | **16** | 2 | **5** | 0 | 0 |
| sharing | 11 | 0 | 8 | 3 | 0 | 0 | 0 | 0 |
| sampling (entries/apply/probe, transposes, jets) | 27 | 3 | 10 | 4 | 0 | 0 | **8** | 2 |
| fitting and optimizers (excluding switch) | 40 | 17 | 16 | 3 | 0 | 1 | 3 | 0 |
| **switch mode** (`hessian='switch'`) | 7 | 0 | 2 | 1 | 0 | **4** | 0 | 0 |
| rank continuation | 9 | 2 | 2 | 3 | 0 | 1 | 0 | 1 |
| weights | 4 | 1 | 3 | 0 | 0 | 0 | 0 | 0 |
| stacking / batch axes | 8 | 0 | 5 | 1 | 1 | 0 | 0 | 1 |
| code conventions, layers, testing | 30 | 1 | 12 | 16 | 0 | 0 | 1 | 0 |

(Term lists per cluster: run `clusters.py`.) 30 of the 33 X terms belong to one feature, the uniform layer. 16 of
the 55 D terms and 5 of the 11 R terms belong to one feature, the padded/aligned frame. 8 of the 12 H terms are in
the sampling section, which the refactor rewrote.

---

## 2. Where the vocabulary is densest, and the smallest vocabulary for each

| Feature | Terms now (U / D / X / R) | Smallest vocabulary a user needs | Comment |
|---|---|---|---|
| Uniform layer | 36 (1 / 2 / 30 / 0): edge mask, shape mask, variation masks, prefix mask, gappy mask, mask holder, mask-representation contract, value-hashed, HOST tag, same-mask precondition, mask-once, phantom rank, supercore, padded widths, `d`-leading layout, real slot / padding, packed vectors, pad-safe SVD, equivalence contract, intended asymmetries, capability-honest tails, varying-rank stack, `aux_data`, frame-as-leaf, options-are-not-parameters, parameters-are-fields, scan-body principles, stack matrix, ... | **three words**: *uniform* (padded arrays with a leading mode axis), *mask* (marks the real entries), *padding* (don't-care). Plus `PackedVectors` for per-mode vectors. | The concept count here is set by the uniform lane's findings; the nomenclature follows. Many X terms describe rules about padding (mask-once, gappy vs prefix, same-mask, phantom rank) that Nick's "junk is don't-care" principle is meant to dissolve. |
| Padded / aligned frame | 27 (1 / 16 / 2 / 5): padded frame, aligned padded frame, alignment pass, hint, hint-free start, schedule, two-colour pass, store transport, movement, old/new block, block layout, compaction, seed rows, pinned completion, empty frame, zero-point frame, carrier, oversampled ranks, cone reference, captured hint energy, cone merit, fixed point, representation dependence, tangent cone, ... | **two**: `padded_from=` (start from a smaller-rank point) and `start_frame=`. | Reaches the user through **13 `newton_cg` keywords** (`padded_from`, six `padded_*`, six `cone_*`, `optimizers.py:349-364`) plus `g0_reference='cone'` and the stats keys `start_movements`, `cone_movements`. The R terms are the analysis of why the alignment works. |
| Switch mode | 7 (2 / 1 / 0 / 4): switch, `switched_at`, countable step, model errors, rounding gate, tracking product, Gauss-Newton view | **one**: `hessian='switch'` | Surfaces as 4 `switch_*` keywords and switch fields in each history row (`switch_e_gn`, `switch_e_n`, `switch_pKp`, `switch_fired`, ...). |
| Sampling | 27 (10 / 4 / 0 / 0, plus 8 H): entries, apply, probe, sample, probe vectors, the three transposes, jet, ... | entries / apply / probe; *sample* (`W`); *jet* and `order`; the three transposes (ambient, corewise, tangent) | The math is irreducible here and the names are mostly good. The cost is the drift: 8 entries describe code the refactor removed (section 5). |
| Sharing | 11 (8 / 3 / 0 / 0) | sharing spec, group, tied, `share` | Lean; earns its words. |
| Weights | 4 entries, but **three unrelated "weights"** in code: edge weights (`T3Weights`), the tangent metric (`T3FrameWeights`), the measurement weights (`block_weight`, `full_weight`, not in the glossary at all) | *edge weights*; *tangent metric*; *measurement weights* | See finding L5. |
| Stacking | 8 (5 / 1 / 1 / 0) | `C`, `W`, `K` and the word *stack* | `stack` has three meanings and `stack_shape` two (finding L6). |
| Conventions | 30 (12 / 16 / 0 / 0) | frontend/backend, `.data`, safe/unsafe, `use_jax`/`use_jit`, `corewise` | The D terms here (razor, rule, seam, twin, semantic markers, family prefix, checker, ...) are contributor vocabulary; they belong to contributor pages, not to a user. |

---

## 3. One thing, several words; one word, several things

### One thing, several words

| Thing | Words in use (counts: lib text / tests where measured) | Candidate single word |
|---|---|---|
| ragged vs uniform | layer 74/54, layout 75/27, form 51/24, representation 4/0 (library prose) | **layer** (the glossary's and CLAUDE.md's word); "layout" is also used for three other things below |
| padding content | padding 179/256, garbage 36/224, junk 21/178, don't-care 27/14, padded slot, junk slot; test names `test_garbage_*`, `packed_with_garbage` | **padding** (and "don't-care" as its property) |
| the `W` stack | probe stack 24, sample stack 34; `sum_over_samples`; `n_measurements` returns `|W|`, "the number of samples" (`fitting.py:487`) | **sample stack**; *probe* for the operation only |
| the inputs of apply/probe | probe vectors, test vectors, measurement vectors, probe rows, input jets, `ww` | **input jets** is the engine's (and correct with `order`); `ww` stays |
| `sum_over_samples` | the tests still pass `sum_over_probes=` to their helpers: 63 lines in 7 files (`tests/_derivative_data.py:79`, `tests/test_tucker_tensor_train.py:3037`, ...) | rename in the tests |
| manifold vs corewise call | call type (9 lib), layout, frame form (`frame_form`), "frame readers" | **frame form** (it has an identifier) |
| Tucker core | Tucker core, Tucker factor, Tucker basis, leaf; `B`, `D` | **Tucker core** in names, "factor" only in "shared Tucker factors" |
| tangent metric | `T3FrameWeights`, `UT3FrameWeights`, "tangent metric", "Grasedyck–Kramer metric/preconditioner", "inverse-σ weighting" | **tangent metric** (finding L5) |
| frame stack `C` | frame stack, core stack, base-point stack, `stack_shape`, `frame_stack_shape` | **`C`, frame stack** |
| transpose | transpose, adjoint, back-projection, bare Jacobian transpose, `𝒥ᵀ` | **transpose** (+ ambient / corewise / tangent) |
| rank-continuation step | level, ladder (= the levels), rank level, continuation level | **level** |
| excess rank | slack, TT slack, Tucker slack, excess rank | **slack** |
| the alignment's ranks | oversampled ranks, working ranks | **oversampled ranks** |
| mask property | prefix mask, canonical form, gappy mask, working form, non-prefix mask | **prefix / not prefix** |

### One word, several things

| Word | Meanings found (with a site each) | Candidate |
|---|---|---|
| **stack** | (1) leading `stack_shape` axes; (2) `backend/algebra/stacking.py` tree conversion; (3) the supercore's stacking over `d` (glossary admits three) | keep (1); call (3) "supercore" only |
| **`stack_shape`** | `C` on `TuckerTensorTrain`, `T3Frame`; **`K + C`** on `T3Tangent` (`manifold.py:241-243`) and `T3Variations`. The glossary says "It *is* the frame stack `C`" | finding L6 |
| **weight(s)** | edge weights (`T3Weights`); tangent metric (`T3FrameWeights`); measurement `block_weight`/`full_weight`; the older `weight=`/`ω` | finding L5 |
| **data** | `.data` raw tuple; the measurements (`data=` in the glossary, `y` in the code now); `frame_data`, `shared_data`, `point_data`; `LeastSquaresBatch.data` = the backend batch (`fitting.py:319`); `data metric`, `data space`, `data_preparation` | `.data` keeps its meaning; measurements are `y` |
| **kind** | sampling kind `'probe' / 'apply' / 'entries'` (`backend/optimization/fitting.py:64`); "two kinds" of gauge projection; "reference kinds" in history; "store-kind" (`padded_frames.py:160`); 02_GLOSSARY's "kinds of public function" | reserve for the sampling kind |
| **sweep** | orthogonalization / T3-SVD sweep; frame sweep (removed); rank adjustment sweep; two-hole sweep; `t3_precompute_inner_product_sweep`; oracle sweeps (tests); parameter grids (tests) | the core-chain pass only (standard TT usage) |
| **order** | `order`, the jet shape tuple (806 identifiers); the tensor's order `d`; the axis order `W+K+C` | `order` for jets is fixed by an explicit ruling; prose should say "number of modes" for `d` |
| **group** | `contract` group (uppercase letter); jet group `P`; sharing group; `[G]` optional group | "sharing group" always qualified |
| **block** | batch block (`C`/`W`/`K`); measurement block (`block_weight`, block sums); old/new block (padded frame); block layout | measurement block keeps it (it is in a public keyword); call `C/W/K` "stacks" |
| **seed** | RNG seed (`padded_seed`, `cone_seed`, `ZERO_FRAME_SEED`); the residual made a dual jet (`w_tilde`, `JtJp_seed`, `sampling_variables.py:121`); seed columns of a pinned completion | RNG seed only; the engine's is "the residual" or `w_tilde` |
| **canonical** | CP "canonical factors" (`from_canonical`); canonical (prefix) mask form; canonical packed object (zero padding); canonical zero-point frame; `sharing.canonical_groups` | CP only |
| **oversample** | `t3m(method='swap', oversample=k)`; the alignment's `oversampling`, `oversampled_passes`, `oversampled_ranks` (glossary: "Unrelated") | one of the two renamed |
| **point** | base point; the iterate; sample locations ("base points X" in derivative examples); zero point; fixed point; `point_norm_sq`/`point_tangent`/`point_data` | base point / iterate only |
| **layout** | ragged vs uniform; manifold vs corewise call; `d`-leading layout; block layout | supercore layout only |
| **form** | left/right-orthogonal form; frame form / raw form; packed form (`form_of`); canonical/working form of masks; quadratic form | orthogonal form + frame form |
| **tangent** | a tangent vector (`T3Tangent`); the `_tangent` marker = a directional derivative (`t3_probe_corewise_tangent`, `tt_zipper_tangent_*`) | the marker is the tangent map, defensible; note only |
| **oracle** | fitting oracle (`LeastSquaresOracle`, `Oracle`); test oracle (dense ground truth, `backend/reference`, "oracle sweeps") | fitting oracle; "dense reference" for tests |
| **reference** | `g0_reference`; the dense reference module; "the reference optimizer" (`gradient_descent`); cone reference | |
| **mode** | tensor mode; Hessian mode (exact / switch "mode", `LocalModel.is_exact`); safe mode | |
| **contract** | the `contract` function; equivalence contract; numerical contracts; mask-representation contract | |
| **twin** | uniform twin, backend twin, frontend twin, `_trs` test twin, dotted twin, the engine's `JtJp` "twin of `g`" | |
| **carrier / carried** | frame carriers `Ld`, `R0`; `jet_contract`'s carrier operand; "carried versus made" padding rule; process "carried" | |
| **level** | continuation level; "a level's widths" (`level_widths`, 18 ids); stacking levels (`num_stacking_levels`) | |
| **switch** | `hessian='switch'`; G3's "switch" (an argument choosing the operation) | |
| **probe** | the operation; "a probe" = one sample row | |

---

## 4. The naming grammar

### What one must know to read a function name

| # | Rule | Mathematical or implementation meaning |
|---|---|---|
| 1 | frontend methods carry no prefix; frontend free functions do | implementation (where it lives) |
| 2 | family prefix `t3_`, `tv_`, `fv_`, `tt_`, `dense_`, none | **mathematical** (the operand), with the `fv_`/`tv_` caveat below |
| 3 | `u` before the family = uniform | implementation (padded layout) |
| 4 | an unprefixed ragged name may accept uniform too; `utt_` reserved, empty | implementation |
| 5 | brand names `t3svd`, `t3m`, `ut3svd`; `dense_t3svd` (backend) vs `t3svd_dense` (method) | mathematical |
| 6 | **kind-first names** `probe_/apply_/entries_...` (`data_preparation`, `jets`, `packing`: 40 functions) | mathematical (which operation); a second grammar beside rule 2, not in `naming_conventions.md` |
| 7 | markers `corewise`, `numerically_`, `_hessian`, `_tangent`, `lift`, `_ambient_transpose`, `_corewise_transpose`, unmarked `_transpose` = tangent | **mathematical** |
| 8 | marker `_from_sweep` (2 functions left), `_trs` (tests only) | implementation |
| 9 | checkers: frontend `is_`/`has_`; backend `<family>_<subject>_<predicate>` adjective last; `_residual` paired; exception `ranks.frame_has_minimal_ranks` | partly mathematical (structural vs numerical) |
| 10 | converters: `from_t3`/`to_t3` mean same-layer on ragged classes, cross-layer on uniform ones | implementation |
| 11 | capability-honest tails (`ut3_full_sum`, `ut3_norm_orthogonalized`) | implementation |
| 12 | chain helpers keep descriptive names (`tt_zipper_*`, `tucker_change_core_shapes`, `*_supercores`) | exception |
| 13 | fitting/optimization modules are role-named | exception |
| 14 | `Ops` suffix on backend geometry classes; `MANIFOLD` etc. singletons | implementation |
| 15 | same-named function at two levels (`t3_orthogonal_representations`, `LocalModel`, `LeastSquaresBatch`) | implementation |
| 16 | store words and letters `down/up/left/right`, `D U L R`, widths `nD nU rL rR` | mathematical |
| 17 | axis letters `C W K P Q F`, body-local suffix (`mu_WCa`) | mathematical |
| 18 | sampling modules grouped by kind (ragged) but by object (uniform) | implementation |

About 18 rules and 8 cataloged exceptions. The prefix grammar covers less than half of the backend: of 508 public
backend functions (from `functions.csv`), 237 carry no family prefix (geometry methods, engine steps, kind-first
names, `corewise_*`, `linalg`, `stacking`, `common`).

**What carries mathematical meaning:** the operand family (`t3`, `tt`, `dense`, tensor vs tangent), `corewise`,
`numerically_`, the transpose and derivative markers, the store letters, the axis letters, the kind. **What carries
implementation meaning:** `u`, converters' `t3`/`ut3`, `Ops`, `_from_sweep`, `_trs`, capability-honest tails,
module grouping.

### `fv_` versus `tv_`

The stated difference (`naming_conventions.md:27-29,50-52`): `tv_` treats a (frame, variations) pair as the sum of its
terms; `fv_` as indexed pieces. The single example given is `fv_to_t3(index, frame, variations)` (one term) vs
`tv_to_t3` (the sum).

What the code holds (`functions.csv`): `fv_` 29 + `ufv_` 41 functions, `tv_` 21 + `utv_` 22. Read by operand:

- most `fv_` functions act on **the frame alone** (`fv_frame_reverse`, `fv_padded_frame`, `fv_aligned_padded_frame`,
  `fv_empty_frame`, `fv_zero_point_frame`, `fv_lift_factors`, `fv_center_factors`, `fv_frame_orthogonality_residual`)
  or **the variations alone** (`fv_variations_zeros/randn/unit/from_vector`, `fv_variation_shapes`);
- the rest are coordinate-wise on the pair (`fv_weighted_norm`, `fv_absorb_weights`), which is exactly what the
  `corewise` marker says elsewhere (`utv_corewise_inner`, `tv_corewise_lift`);
- members on the wrong side: `tv_align_padded_frame` (a frame operation, `tv_`); `fv_base_point_tangent` (returns a
  tangent, `fv_`); `utv_corewise_inner` (coordinate-wise, `utv_`); `ufv_weighted_norm`, `ufv_weighted_inner` defined
  in `utv_operations.py`.

So the `fv_`/`tv_` split does carry a mathematical distinction, but it is the same distinction `corewise` already
draws (coordinates vs the represented object), plus a "frame-only" grouping. A user of the frontend never sees
either prefix (methods are unprefixed; the root exports only `fv_absorb_weights`, `ufv_absorb_weights`). A backend
user needs both. Finding L7.

---

## 5. The sampling refactor's vocabulary (`dev/refactor/02_GLOSSARY.md`)

Counts below are identifiers / prose in the frontend (`t3toolbox/*.py`) and backend.

| Group | Terms | Reached |
|---|---|---|
| **Public API (root exports, frontend signatures)** | `LeastSquaresOracle`, `LeastSquaresBatch(kind, order, sample, y, *, block_weight, full_weight, minibatch_scale, ...)`, `local_model`, `LocalModel` (`.held`, `.batch`, `.oracle`), `affine_jet`, `index_to_one_hot`, `PackedVectors(array, mode_sizes)`, `order` (jet shape, 28 frontend signatures), `sum_over_samples` (21), `core_directions` (12), `zero_padding` (8) | frontend |
| **Backend API (oracle protocol)** | `query(frame, batch, want, Vc, variations, core_directions, held)` (`backend/optimization/fitting.py:650`); `want` names `f, g, JtJp, Kp, Jp, Jp_norm_sq, r, r_block_sumsq, f_resolution`; `HeldVariables` (47 ids); `computed_names`; `frame_form`; `RaggedOrPacked` (20); `data_metric`; `jet_contract` (92); `pack_batch`; kind-first `probe_/apply_/entries_*` functions in `jets`, `packing`, `data_preparation` | backend, public to a backend user and to anyone writing an oracle |
| **Engine notation (interpreter)** | the 38 sampling-variable names `xi, mu, nu, eta` × basis `_L/_R/_D/_U` × grade `_tilde/_dot`, plus `z, r, w_tilde, V_tilde, H_tilde, Jp, g, JtJp, Kp`: 42 step functions in `sampling_steps.py`, 54 reference functions in `reference/sampling_definitions.py`; *site, bond, leaf, trunk*; *box* (40 ids); *flip*, *dual jet*, *corner coefficient*, *readout*; *route*, *short node* | backend engine and its reference only; never in the frontend |
| **Prose-only devices** | *grade* (14 lib prose, 0 ids), *graded messages* (6 lib prose), *seed* (residual sense), *carried versus made* (59 backend prose, 144 tests), *call type* (9), *declared graph*, *the `'w'` echo* (1), *contragredient* (5), G1/G2/G3 (a handful in prose) | comments and tests |
| **Stayed in dev** | doors, layer rule, liberal-in/canonical-out, typed face, two users, size-1 principle, seed route, registry, program-size gate, Riesz map, data space, kind-first names, frame readers, exception rule, and all 48 process words (arc, battery, bridge, slice, mutant, witness, ...) | zero code occurrences |

Two observations. First, the refactor's vocabulary is **largely absent from `docs/glossary.md`**, whose Fitting
section still describes the pre-refactor API: 7 entries name identifiers that no longer exist in `t3toolbox/`
(`SamplingKind`, `sum_over_probes`, `chunk_size`/`estimate_chunk_size`/`max_chunk_size_within`, `_trs`,
`least_squares_problem`/`LeastSquaresSetup`, `Problem`), and about ten more describe removed code under names that
still exist as words (frame sweep and `*_from_sweep` sampling functions, `weight=`/residual weight, `pp`
perturbation vectors, the `'*_derivatives'` kinds, pushthrough/combine kernels, assembly, `data=`, `geometry_aux`,
`val_sample`/`val_data` (now `val_batch`), the `FRAMES` tag, the tangent edge-variable names `sigma`, `tau`, `dxi`,
`deta`). Meanwhile `block_weight`, `full_weight`, `minibatch_scale`, `held`, `want`, `query`, `input jet`,
`affine_jet`, `core_directions`, `centers`/`Vc`, `PackedVectors.mode_sizes` have no docs-glossary entry. The
vocabulary a fitting user meets today is the refactor's.

Second, **process pointers leaked into shipped comments and one error message**: `O-<n>` rulings 26 times,
slice labels (`P15`, `P16`, `K1`, `P4`, `P5`) about 10, "graded messages" 6, "Part 1/2" 6, in library docstrings and
comments; `backend/optimization/geometry.py:284` puts "(P16)" in a user-facing `ValueError`. A reader of the library
cannot resolve these without `dev/`.

---

## 6. Findings and candidates

Summary (ranked by how much vocabulary a user or developer would stop needing):

| id | category | one line | concept goes / names merge / glossary only | rough size | confidence |
|---|---|---|---|---|---|
| L1 | 4, 3 | padded/aligned frame: 27 terms, 13 `newton_cg` keywords (two copies of a 6-parameter schedule), R vocabulary as option names (`cone_*`) | concept question (Nick); keywords can merge regardless | 12 kwargs; ~45 ids `cone_*`, ~70 `padded_*` in lib | high (counts), medium (options) |
| L2 | 4, 2ii | uniform-layer X vocabulary: 30 terms naming rules about padding and masks | concept goes if padding is simply don't-care (uniform lane decides) | mostly prose; ~100 ids for mask holders/value hashing | medium |
| L3 | 4, 3 | switch mode: 7 terms, 4 of them research, for one option value | concept question; or demote internals | 4 kwargs, ~5 history fields, ~70 lib ids | high |
| L4 | 4, 2iii | glossary and comments describe removed code; tests keep `sum_over_probes` | glossary only (count) + test rename | 17 entries; 63 test lines | high |
| L5 | 4 | three unrelated "weights"; `T3FrameWeights` is the tangent metric under a second name | names merge | 2 classes + 4 functions renamed; ~70 test sites | high |
| L6 | 4 | `stack_shape` means `C` on tensors and frames, `K + C` on tangents and variations | names split or one removed | 37 uses in the two tangent modules | high |
| L7 | 4 | `fv_` vs `tv_`: duplicates the `corewise` distinction, with members on the wrong side | names merge (large rename) | 73 `fv_/ufv_` functions; ~950 lib, ~800 test tokens | medium |
| L8 | 4 | ragged vs uniform called layer / layout / form / representation; "layout" also means three other things | names merge (prose) | ~200 lib prose occurrences | high |
| L9 | 4 | padding called padding / garbage / junk / don't-care | names merge (prose, test names) | ~240 lib prose, ~650 test | high |
| L10 | 4 | `W` called probe stack and sample stack; `n_measurements` = number of samples | names merge | 19 `n_measurements` lib sites | high |
| L11 | 4 | overloaded words: canonical (5), seed (3), oversample (2), block (4), sweep (6), oracle (2) | names change for the minority meaning | small each | medium |
| L12 | 4, 2iii | process labels in library comments and one error message | removed | ~50 comment sites, 1 message | high |
| L13 | 4 | naming grammar: ~18 rules + 8 exceptions; kind-first names undocumented second grammar; capability-honest tails rule has 2 members | some rules go | small renames | medium |

### L1. The padded/aligned frame's vocabulary reaches the main optimizer's signature

- *Category*: 4, 3. *Confidence*: high for the counts; medium for what the options are worth (not measured).
- *Where*: `t3toolbox/optimizers.py:349-364` (`start_frame`, `padded_from`, `padded_oversampling`,
  `padded_oversampled_passes`, `padded_max_passes`, `padded_tol`, `padded_alternate`, `padded_seed`, and the six
  `cone_*` twins), `g0_reference='cone'` (`optimizers.py:338`); stats `start_movements`, `cone_movements`; backend
  `backend/algebra/padded_frames.py`, `uniform_padded_frames.py`.
- *What is there*: two keyword families with identical stems: the alignment's schedule (`oversampling`,
  `oversampled_passes`, `max_passes`, `tol`, `alternate`, `seed`) once for the start frame (`padded_*`) and once for
  the `'cone'` gradient-norm reference (`cone_*`). The glossary needs 27 entries for this one feature: 16 D, 5 R
  (captured hint energy, cone merit, fixed point, representation dependence, cone reference), 2 X (block layout,
  compaction).
- *Why it may be more than needed*: a user who wants "start Newton from a zero-padded smaller-rank point" needs
  `padded_from` (and perhaps `start_frame`). The 12 schedule keywords expose a fixed-point iteration's tuning; the
  `cone_*` six exist for one value of another option (`g0_reference='cone'`), whose name is a research concept.
- *Options*: (a) keep both features, drop the 12 schedule keywords from `newton_cg` (defaults fixed; the backend
  functions keep their parameters for a user who wants them): `newton_cg(..., padded_from=x_old)` is the whole
  surface. (b) Additionally retire `g0_reference='cone'` (the `'zero'` and `'warm_start'` references remain): the
  six `cone_*` keywords, "cone reference", `cone_movements`, and most of the R vocabulary leave the code. (c) The
  concept question: does the library need the aligned frame, or does the hint-free start (`T3Frame.padded`) serve?
  If the latter, alignment pass, hint, schedule, two-colour pass, store transport, movement, fixed point and the R
  terms all leave; padded frame, old/new block, pinned completion stay.
- *What would be lost*: tuning of an iteration from the frontend (a); a reference norm whose value differs from
  `'zero'` (b); the alignment's improvement over the hint-free start, which I did not measure (c). Tests: the CSV
  rows `padded start`, `cone reference`, `aligned padded frame`, `schedule`, `movement` count 1,392, 128, 169,
  157, 323 test-text hits (overlapping).
- *Question for Nick*: should an option whose only purpose is to tune an internal iteration be a keyword of the
  user-facing optimizer, or live only in the backend function that runs the iteration? (This case; also L3.)

### L2. The uniform layer's implementation vocabulary

- *Category*: 4, 2ii. *Confidence*: medium (the concept-level part depends on the uniform lane).
- *Where*: 30 X terms (section 2 table). Code-carrying ones: mask holders `UT3Masks`, `UT3FrameMasks`,
  `UT3VariationsMasks` (43 ids); `ValueHashedMasks`, `require_concrete_masks`, `prefix_mask` (102 ids);
  `pad_safe_svd`, `pad_safe_pinned_completion`; `shape_mask`; `ufv_variation_masks`; `ufv_compact_frame`.
- *What is there*: a vocabulary for padding *rules*: prefix vs gappy masks (also canonical vs working form),
  mask-once, same-mask precondition, phantom rank, exact output-mask assertion, garbage-padded inputs, stack matrix.
  Gappy mask has zero identifiers; it is a prose word for "not a prefix".
- *Why it may be more than needed*: under "padding is don't-care and the caller supplies finite inputs", a user
  needs uniform / mask / padding. The prefix-vs-gappy distinction matters only where code assumes a prefix
  (compaction, `ut3svd` outputs); the rest of the words name test techniques and contracts.
- *Options*: names merge: "prefix mask" and "mask" only (retire gappy, canonical form, working form). Concepts go:
  whatever the uniform lane removes (mask-once, same-mask precondition) takes its word with it. Glossary only: test
  techniques (phantom rank, stack matrix, exact output-mask assertion) move to `testing_strategy.md`.
- *Size*: mostly prose; code names untouched unless the uniform lane changes the code.

### L3. Switch mode

- *Category*: 4, 3. *Confidence*: high.
- *Where*: `optimizers.py:370-373` (`switch_tau`, `switch_k`, `switch_cg_forcing_power`, `switch_track`); history
  fields `switch_e_gn`, `switch_e_n`, `switch_pKp`, `switch_fired`, `switched_at`; identifiers containing `switch`:
  108 in the library.
- *What is there*: `hessian='switch'` starts in Gauss-Newton and moves to the exact Hessian after `k` consecutive
  "hits". Seven glossary terms; four are the rule's internals (countable step, model errors, rounding gate, tracking
  product), one an implementation device (Gauss-Newton view).
- *Options*: (a) keep the option, demote the four R terms to comments and drop the `switch_*` row fields from the
  public history (keep `switched_at`). (b) Retire the option: a user runs `newton_cg(hessian='gauss_newton')` then
  `newton_cg(hessian='exact')` from its result. Then all seven words and four keywords go.
- *Question for Nick*: is an automatic policy between two models something the library offers, or something a user
  composes from two calls?

### L4. Stale vocabulary in the glossary and the tests

- *Category*: 4, 2iii. *Confidence*: high.
- *Where*: 12 H entries plus about 5 whose code names are stale (section 5 list). Tests:
  `tests/_derivative_data.py:79` and 6 other test files pass `sum_over_probes=` (63 lines); `pp` survives in
  examples and docstrings as a variable name (fine).
- *Options*: glossary only for the 17 entries (out of scope, counted). Names merge in the tests: `sum_over_probes`
  → `sum_over_samples`.
- *Note*: the glossary misses the refactor's public words (`block_weight`, `full_weight`, `minibatch_scale`,
  `held`, `want`, `query`, input jet, `affine_jet`, `core_directions`, centers); for the docs unit of work.

### L5. Three "weights"

- *Category*: 4. *Confidence*: high that they are three unrelated things; the rename is a judgement.
- *Where*: edge weights `T3Weights`, `UT3Weights` + `t3_/ut3_absorb_weights`, `t3_/ut3_weighted_norm/_inner`;
  tangent metric `T3FrameWeights`, `UT3FrameWeights` + `fv_/ufv_absorb_weights`, `fv_/ufv_weighted_norm/_inner`;
  measurement weights `block_weight`, `full_weight` (`LeastSquaresBatch`, 266 lib lines). All exported at the root
  except the last. `naming_conventions.md:39-43` and the glossary (`edge weights`, `residual weight`) each carry an
  "unrelated to" warning.
- *Options*: names merge: `T3FrameWeights` already has the word *tangent metric* in the glossary and docstring
  (`fv_weighted_norm` docstring: "Weighted (Grasedyck-Kramer) coordinate norm"); renaming the class to a metric name
  leaves "weights" for the edge weights and the measurement weights, which differ by their full names. The concept
  stays.
- *Size*: 2 classes, 4 functions, ~21 lib ids, ~47 test hits (CSV row `tangent metric`).

### L6. `stack_shape` means two things

- *Category*: 4. *Confidence*: high.
- *Where*: `manifold.py:226-243`: `T3Tangent.frame_stack_shape` = `C`, `tangent_stack_shape` = `K`,
  `stack_shape` = `K + C`. On `TuckerTensorTrain` and `T3Frame` `stack_shape` is `C`. Glossary: "`stack_shape` ...
  It *is* `stack_shape`" of the frame stack `C`. 37 `.stack_shape` uses in `manifold.py` and `uniform_manifold.py`.
- *Options*: (a) drop `T3Tangent.stack_shape` (callers use the two named parts); (b) keep, and the glossary entry
  says "all leading batch axes of the object" rather than "is `C`". (b) is glossary only.
- *Size*: (a) ~37 library sites plus tests; not counted.

### L7. `fv_` vs `tv_`

- *Category*: 4. *Confidence*: medium (that a merge helps a backend user is a judgement).
- *Where*: section 4 above.
- *Options*: (a) one prefix (`tv_`) for every function on frame-variations data, with `corewise` marking the
  coordinate-wise ones, as it already does for `tv_corewise_lift`, `utv_corewise_inner`; `fv_to_t3` becomes a named
  single-term function. (b) Split by operand: frame-only operations get a frame prefix, the rest `tv_`. (c) Leave,
  fix the four misplaced members.
- *What would be lost*: (a) the "indexed pieces" reading, whose only clear case is `fv_to_t3` (17 lib, 7 test
  uses). *Size*: 73 functions; `fv_`/`ufv_` tokens (including module names `fv_operations`, `ufv_conversions`):
  ~950 in the library, ~820 in tests, ~210 in examples. A big rename for a backend-only reader.
- *Question for Nick*: should a backend prefix name the operand (frame, variations, tangent), or the mathematical
  reading of the operation (pieces vs sum)? The second is what `corewise` already says.

### L8 to L10. Several words for ragged/uniform, padding, and the sample stack

- *Category*: 4. *Confidence*: high. Section 3 tables give the counts. These are prose and test-name merges;
  identifier sites: `n_measurements` (19 lib sites; `fitting.py:487` documents it as "|W|, the number of samples"),
  test functions `test_garbage_*`, `packed_with_garbage`. Concept unchanged.

### L11. Overloaded words

- *Category*: 4. *Confidence*: medium. Section 3 table. The ones with identifiers: `oversample` (t3m) vs
  `oversampling` (alignment): rename one; `canonical_groups` (`backend/algebra/sharing.py:44`): rename (the CP
  meaning is the standard one); `seed` in the engine (`JtJp_seed`, prose): could read "residual"; `oracle` for test
  ground truth vs `LeastSquaresOracle`: prose.

### L12. Process labels in the shipped library

- *Category*: 4, 2iii. *Confidence*: high.
- *Where*: `backend/optimization/optimizers.py:17,87,777`, `backend/optimization/geometry.py:284` (error message),
  `geometry.py:550`, `backend/optimization/fitting.py:61`, `backend/optimization/regularization.py:18`; counts in
  section 5.
- *Options*: removed; each sentence keeps its mathematical content without the pointer. ~50 comment edits.

### L13. The naming grammar has grown a second axis and rules with very few members

- *Category*: 4. *Confidence*: medium.
- *What is there*: kind-first names (`probe_data_metric`, `apply_rescale_direction`, `entries_data_block_norms`:
  40 functions in `backend/sampling/{jets,packing,data_preparation}.py`) are a second prefix grammar, not in
  `naming_conventions.md`. The "capability-honest tails" rule has two members (`ut3_full_sum`,
  `ut3_norm_orthogonalized`); "intended asymmetries" has four. The converter rule (`from_t3` same-layer on ragged
  classes, cross-layer on uniform) is one name with two readings.
- *Options*: name by the mathematics and retire the two small rules: `ut3_full_sum` names what it computes (sum over
  all modes) without needing a rule; the asymmetries are documented on the functions. Kind-first names: accept as
  the operation-first form (they read well) and say so in one line. Converters: leave.

---

## 7. What is right and should stay

- **The M quarter.** 62 entries are standard mathematics (T3, TT/Tucker rank, matricization vs unfolding, retraction,
  vector transport, gauge, trust region, ...). They cost a mathematician nothing; the glossary's job for them is
  only to fix spellings.
- **The engine's notation.** `xi, mu, nu, eta` with basis and grade suffixes look like jargon, but they are the
  messages of a tensor network named by the side of the cut edge, one name per mathematical object, and they replaced
  ~40 hand-written kernels' names. They stay inside `backend/sampling` and `backend/reference` and never reach the
  frontend. This is an interpreter's notation and earns its keep.
- **`C`, `W`, `K`, `P` and `contract` strings.** Four letters cover every batch and jet axis in every signature and
  contraction; they are what makes the batching readable.
- **`corewise`** names a real mathematical distinction (coordinates vs the represented tensor) and is used
  consistently in the public API (`sum_stack` vs `sum_stack_corewise`, `MANIFOLD.inner` vs `corewise_inner`).
- **The three transposes** (ambient, corewise, tangent) are mathematically different adjoints; the names are
  needed.
- **The store names** `down/up/left/right` and `D U L R` follow the picture of the network.
- **Sharing's vocabulary** (spec, group, tied, share) is small and every word is operated by a user.

## 8. Themes (as principles)

1. **A name in the code is for a thing someone operates.** Analysis vocabulary (why a method works: cone merit,
   captured hint energy, fixed point, rounding gate) belongs in the math notes. It entered the code mainly as option
   names (`cone_*`, `switch_*`) and stats keys. Applying this principle settles L1(b), L3(a) and most R entries.
2. **Tuning of an internal iteration is a backend parameter, not a frontend keyword.** `newton_cg`'s 45 parameters
   include 12 copies of one schedule. Settles L1(a) and is a test for future options.
3. **Implementation devices get names when the implementation forces rules.** 30 of 33 X terms are the uniform
   layer's, and most name rules about padding. Where padding becomes plain don't-care, the rules and their words go
   together. The vocabulary is a symptom; the cure is in the uniform lane.
4. **Renames leave the old word behind.** `sum_over_probes` in tests, "probe stack" beside "sample stack", layer /
   layout / form, the glossary's Fitting section. A rename is complete when the prose and tests also stop using the
   old word; otherwise the reader learns both.
5. **One word, one thing, by the mathematics.** The worst overloads (stack_shape, weights, canonical, seed, block,
   layout) each pair a mathematical meaning with an implementation meaning; the mathematical meaning should keep
   the word.
6. **Prefixes should name the operand.** The grammar's mathematical prefixes and markers pay; the ones encoding
   implementation (`u`, converter readings, capability-honest tails) or a second reading of the same operand
   (`fv_` vs `tv_`) cost rules.

## 9. Not determined

- **The class column is judgement**, made from the glossary text and a code search, not from reading each
  function. The boundary between U and D in particular (is `rank_adjustment_sweep` a user's word?) would shift with
  a different view of who "the user" is.
- **Counts are lexical.** Common words are flagged; some code-name searches use substrings (`_corewise_transpose`,
  `padded_`) and overlap between rows. The counts rank terms; they are not exact usage counts.
- **I did not check each glossary definition against the code**, only whether its code names exist. Two semantic
  mismatches were found in passing (`stack_shape`, `data=`); there are probably more.
- **Concept-level candidates (L1c, L2, L3b) depend on other lanes**: whether the aligned frame beats the hint-free
  start, what the uniform lane simplifies, and whether switch mode is used. I measured none of these.
- **`docs/howdoi/` and the `.tex` notes** were counted as docs text but not read.
- **Call-site counts for L6 and L7** are token counts, not a list of edits; a rename plan would need a fresh grep.
