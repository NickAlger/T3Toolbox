# R4: jets, packing, data preparation — can a mathematician follow them?

Branch `graded-messages` at `27b9341b`, read-only, no tests run. Paths are relative to
`/home/nick/repos/T3Toolbox/t3toolbox/backend/`. Line numbers are of that commit. "Openings" counts other library
definitions a reader must open to see *what is computed* (checks left out); "reached / depth" are from
`entry_fragmentation.csv` (everything reachable, checks included).

---

## 0. The lane's five questions, answered first

### 0.1 The data-space objects, as mathematics

**A naming fact first.** The library names the spaces the other way round from the lane brief. In the code and the
glossary (`docs/glossary.md:781`), **`Y*` is the measurement space** (where `z`, `y`, `r = z − y` live; the Jacobian maps
`X → Y*`) and **`Y` is its predual** (where `M r` lands and where a transpose starts, `Jᵀ: Y → X*`). So the data metric
is `M: Y* → Y` in the code (`jets.py:29`, `:1077`). The mathematics is the same; I use the code's names below.

| Object | Mathematics | Arrays |
|---|---|---|
| jet box | `F = (n_1+1, …, n_m+1)` for `order = (n_1, …, n_m)`; a jet is the coefficients of a polynomial in `s_1…s_m` of degree `≤ n_j` in each `s_j` | `m` leading jet axes |
| `Y*` probe | `⊕_i ℝ^F ⊗ ℝ^W ⊗ ℝ^[K] ⊗ ℝ^C ⊗ ℝ^{N_i}` | ragged: `d` arrays `F+W+[K]+C+(N_i,)`; packed: `(d,)+F+W+[K]+C+(N,)` |
| `Y*` apply | `ℝ^F ⊗ ℝ^W ⊗ ℝ^[K] ⊗ ℝ^C` | one array |
| `Y*` entries | `ℝ^W ⊗ ℝ^[K] ⊗ ℝ^C` (no jets) | one array |
| `Y` | the same arrays, paired with `Y*` slot by slot: `⟨c, a⟩ = Σ_{k,…} c[k,…] a[k,…]` | same shapes |
| blocks | `Y*` is a direct sum of blocks: one per (mode, slot) for probe, per slot for apply, one for entries | block shape `(d,)+F` / `F` / `()` |
| data metric (Riesz map) | `M = γ · diag(b²) · diag(f²): Y* → Y`, `b` one number per block (block weight), `f` one per measured number (full weight), `γ` the minibatch scale. `None` = ones | `_metric` `jets.py:1027` |
| flip `Φ` | `(Φc)[k] = c[order − k]` on every jet axis; `Φ² = id` | `_flipped` `jets.py:341` |
| why the flip | the adjoint of "multiply by a jet `a`, truncate to the box" is, in flipped coordinates, again "multiply by `a`, truncate": `(T_aᵀc)' = trunc(a · c')`, and `⟨c, a⟩` is the corner coefficient `s^order` of `c' · a`. So the engine's backward sweep is the same `jet_contract` products as the forward one (`base/contractions.py:449-451, 465, 757-758`). | — |
| dual jet | `Φ ∘ M|_{γ=1}: Y* → Y in flipped coordinates` — the engine's seed `w_tilde` | `jets.py:696` |
| Taylor vs derivative | `K = diag(k_1!…k_m!)` on the box. For `a ∈ Y*`: `a_der = K a_tay`. For `c ∈ Y` (contragredient, the pairing kept): `c_der = K⁻¹ c_tay`. A block weight: `b_tay = K b_der`, so `‖b_der(z−y)_der‖ = ‖b_tay(z−y)_tay‖` | `_factorials` `jets.py:309` |

The library has one user convention (Taylor, forward order). The flip is the engine's storage of an element of `Y`.

### 0.2 Which public function is which typed map

| Function | Domain | Range | Formula | Type evident from signature comments? |
|---|---|---|---|---|
| `probe_data_metric` `jets.py:1067` | `Y*` probe (ragged or packed) | `Y`, same form | `γ b² f² r` | yes (`# Y*`, `# M r: Y`); form preserved by `RaggedOrPacked` TypeVar |
| `apply_data_metric` `:1159` | `Y*` apply | `Y` apply | same | yes |
| `entries_data_metric` `:1218` | `Y*` entries | `Y` entries | same | yes |
| `probe_flip_jet_axes` `:597` | `Y` probe (ragged or packed) | `Y` flipped | `Φ` | yes (`# Y`, `# Y flipped`) |
| `apply_flip_jet_axes` `:652` | `Y` apply | `Y` flipped | `Φ` | yes |
| `probe_jet_to_dual_jet` `:696` | `Y*` probe, **ragged only** | `Y` flipped | `Φ M` (γ=1) | yes |
| `apply_jet_to_dual_jet` `:805` | `Y*` apply | `Y` flipped | `Φ M` | yes |
| `probe_dual_jet_to_jet` `:889` | `Y` flipped, ragged | `Y*` | `M⁻¹ Φ` | yes |
| `apply_dual_jet_to_jet` `:962` | `Y` flipped | `Y*` | `M⁻¹ Φ` | yes |
| `probe_derivatives_to_taylor` `:1266` | `Y*` derivative coords **or** `Y` Taylor coords | `Y*` Taylor **or** `Y` derivative | `a[k] / k!` | stated, but **two typed maps in one function**; the name fits only the first (`:1268-1271`, `:1280-1283`) |
| `apply_derivatives_to_taylor` `:1346` | same, apply | same | `a[k] / k!` | same remark |
| `probe_taylor_to_derivatives` `:1418` | `Y*` Taylor or `Y` derivative | inverse | `a[k] · k!` | same remark |
| `apply_taylor_to_derivatives` `:1480` | same, apply | | `a[k] · k!` | same remark |
| `derivative_block_weight_to_taylor` `:1531` | block weights, `(d,)+F` **or** `F` | same | `b · k!` | yes, but it takes both kinds' shapes, against the module's own rule "the kind is in the name" (`jets.py:16-18`) |
| `prepare_probe_derivative_data` `:1584` | (`Y*` der, blocks der, `Y*` der or None) | (`Y*` Taylor, blocks Taylor, …) | `(K⁻¹y, K b, K⁻¹v)`, `b = None → K·1` | yes |
| `prepare_apply_derivative_data` `:1681` | same, apply | | same | yes |
| `affine_jet` `jets.py:1769` | `⊕V_i` (ragged or packed) × `m` directions | input jets `P_in⊗V_i`, box `(2,)*m` | slot 0 = `w`, slot `e_j` = `p_j`, others 0 | yes |
| `index_to_one_hot` `:1884` | `index^d`, mode sizes | `⊕V_i` | `e_{index_i}` | yes |
| `form_of` `packing.py:124` | any per-mode object | `'ragged' | 'packed'` | container type | **not a map between data spaces** (plumbing query) |
| `pack_vectors` `packing.py:216` | `⊕_i lead⊗ℝ^{N_i}` (and input jets with per-mode jet sizes) | `ℝ^d⊗lead⊗ℝ^N` | zero-pad embedding `ι` | yes |
| `unpack_vectors` `:339` | `ℝ^d⊗lead⊗ℝ^N`, `N_i` | `⊕_i lead⊗ℝ^{N_i}` | left inverse `π`: `packed[i, …, :N_i]` | yes |
| `pack_index` / `unpack_index` `:434` / `:471` | `index^d` ragged ↔ `(d,)+W` | | `stack` / `tuple` | yes |
| `check_vectors`, `check_index`, `check_{probe,apply,entries}_data`, `check_{…}_full_weight` `:536-879` | — | `None` or raise | validation | **not maps** (predicates) |
| `{probe,apply,entries}_data_block_norms` `data_preparation.py:145/209/263` | `Y*` | ℝ per block | `‖y_block‖` | yes (`# ℝ per block`) |
| `equalizing_weight` `:307` | ℝ per block | ℝ per block | `1 / max(n, floor·max n)` | yes |
| `probe_rescale_direction` `:417` | (input jets, `Y*`, `ℓ`) | same | slot `k` × `ℓ_1^{k_1}…ℓ_m^{k_m}` | yes |
| `apply_rescale_direction` `:514` | same, apply | same | same | yes |
| `probe_rescale_coordinates` `:608` | (input jets, `Y*`, `s`) | same | `w_i ← w_i ⊙ s_i` every slot; `y_i ← y_i ⊘ s_i` | yes |
| `apply_rescale_coordinates` `:716` | (input jets, `Y*`, `s`) | same | `w_i ← w_i ⊙ s_i`; `y` unchanged | yes |
| `t3_unscale_coordinates` `:803` | ragged T3 | ragged T3 | `B_i ← B_i diag(s_i)`, `G` unchanged | yes |
| `ut3_unscale_coordinates` `:893` | uniform T3 | uniform T3 | same, padded | yes |
| `check_coordinate_scales` `:1029` | — | `None` or raise | validation | not a map |

**Verdict.** Every public function in the three modules that computes something is one typed map, and its type is in
its signature comment. The signature comments are the best part of this area. Three deviations: the derivative
converters each carry two typed maps under a name that fits one; `derivative_block_weight_to_taylor` takes both
kinds; probe functions differ in which forms they accept (the metric and the flip take ragged or packed, the dual-jet
converters and derivative converters take ragged only). Functions whose domain is not a data space are the checkers,
`form_of`, and private helpers (`_flipped_held` takes "anything", `jets.py:350`; the message builders return strings).

### 0.3 `packing.py`: the mathematics in a line each

| Function | Mathematics | What the rest of the body is |
|---|---|---|
| `form_of` `:124` | none (tuple/list = ragged, array = packed) | 1 refusal |
| `pack_vectors` `:216` | `ι`: pad jet axes to `F_in = max` per axis, edge to `N`, stack (`:299-303`, 5 lines) | 25 lines of checks before it (`:268-298`) |
| `unpack_vectors` `:339` | `π`: `packed[i, …, :N_i]` (`:382`, 1 line) | 15 lines of checks |
| `pack_index` `:434` | `stack` (`:468`) | form check, `_require_index_members` |
| `unpack_index` `:471` | `tuple` (`:492`) | 5 lines of checks |
| `check_*` | the rule "an array has `z`'s shape exactly, but a `C` (data) or `W`/`C` (full weight) axis may be 1; all modes one pattern" | all of it |

A mathematician can predict every body here from name and signature **except**:

- `check_vectors` `packing.py:580-583`: it calls `_require_input_jets` twice; the first call (only when the form is
  wrong) always raises, so that a packed sample is told its fix before a bad `shape` is read. Nothing in the name or
  signature predicts this.
- `_check_data` `:641-691`: a data checker that re-reads the sample with the sample's own checker inside
  `try/except` and rewrites the message (`:660-668`).
- `pack_vectors`' `len_P` (`:219`): the zero-fill of jet axes of differing size is a second embedding (polynomials of
  lower degree into a bigger box), named only in the return comment. It is right mathematically; it is just not what
  "pack" says.

### 0.4 `data_preparation.py`: is the formula visible in the body?

| Function | Formula | Visible? |
|---|---|---|
| `*_data_block_norms` `:145/209/263` | `n_{i,k} = ‖y_i[k]‖` | yes, one opening (`_block_norms_F` `:135`, 3 lines) |
| `equalizing_weight` `:307` | `1 / max(n, floor·max n)` | yes, inline `:358-363`; the `if use_jax` / `np.errstate` branch (`:360-363`) is the only noise |
| `probe_rescale_direction` `:417` | slot `k` × `ℓ^k` for sample and data | one call deep (`_scale_jet` `:380` → `_slot_factors` `:366`); the body is 6 lines of checks then 2 of math |
| `probe_rescale_coordinates` `:608` | `w ⊙ s`, `y ⊘ s` | yes (`:712-713`) after 7 check lines; `_scaled` `:122` is the diagonal scaling |
| `apply_rescale_coordinates` `:716` | `w ⊙ s`, `y` unchanged | yes (`:800`) |
| `t3_unscale_coordinates` `:803` | `B_i diag(s_i)` | yes (`:890`) |
| `ut3_unscale_coordinates` `:893` | `B_i diag(s_i)` | **no**: 41 code lines (`:975-1016`), of which the multiply is the last line; 7 lines build and apply masks to make the output's padding zero (a don't-care), including masking the TT supercore, which the operation does not touch (`:1012-1013`) |

Helpers: `_scaled` M, `_block_norms_F` M, `_slot_factors` M, `_scale_jet` M, `_read_lengths` V/P, `_read_direction_order`
V, `_selected` P (and a duplicate: see §2). The module is the most readable of the three.

### 0.5 One object in several forms

| Object | Forms | Where the code branches on the form |
|---|---|---|
| block weight | a number `()` (entries) / `F` (apply) / `(d,)+F` (probe, both layouts) / a row `F` per mode (inside the ragged probe split) / `None` = ones | split into rows: `jets._probe_pairs` `:486-487`, `sampling_steps._modes` `:909-913`, `optimization/fitting._y_metric_y_terms` `:478`. `None`: `_metric` `:1054`, `_flipped_back` `:539`, `_prepare_derivative_data` `:582-588` (which builds the `k!` table itself instead of passing ones to `_taylor_block_weight`), `_read_block_weight` `:392` |
| full weight | tuple of `d` / packed array (probe) / one array (apply, entries) / `None` | `_probe_pairs` `:476-498` (two parallel blocks of checks, one per form); `sampling_steps._with_K` `:940-942`; `_y_metric_y_terms` `:463/472/485` |
| a probe object (`r`, `c`, `ww`) | ragged / packed | `_probe_pairs` `:469`, `probe_data_metric` `:1156`, `probe_flip_jet_axes` `:647`, `_flipped_held` `:363`, `affine_jet` `:1856`, `sampling_steps._modes`, `_with_K`, `w_tilde_step` `:999`. The question is asked three ways: `packing._form(x)`, `isinstance(x, (tuple, list))`, `is_ndarray(x)` |
| the dual jet `Φ M r` | public `probe/apply_jet_to_dual_jet` (`jets.py:799-802`, `:884-886`) and the engine's `w_tilde_step` (`sampling_steps.py:997`, flip written inline as a slice) | — |
| `Y` element in Taylor vs derivative coordinates | the same four functions, read two ways | — |
| the full-weight shape rule | `jets._read_full_weight` `:423` (loose: any axis between the jets and the edge may be 1) and `packing._check_against_z` `:882` (strict: only `W`, `C` axes) | two statements of one rule |

**Answer.** The form branching is not in one place: the formula `γ b² f² r` is in one place (`_metric`), but
splitting a value of the type of `z` into (array, block row, full weight) triples is written three times, and the
ragged/packed decision is taken again in each function, about ten sites.

---

## 1. Operations

| Operation | Mathematics | Entry | Openings (math) / reached, depth | Verdict |
|---|---|---|---|---|
| data metric, probe | `M r = γ b² f² r`, block row `b_i` on mode `i` | `jets.py:1067` | 3 (`_probe_pairs`, `_metric`, `_lowest_precision_dtype`) / 13, 5 | followable with effort: the formula is in `_metric`, but which row goes with which array is inside a 54-line validator |
| data metric, apply / entries | same | `:1159`, `:1218` | 2 / 10, 3 | reads as the mathematics once `_metric` is open |
| the flip `Φ` | `c'[k] = c[order−k]` | `:597`, `:652` | 1 (`_flipped`) / 11, 5 | reads as the mathematics |
| dual jet `Φ M` | flip of the metric | `:696`, `:805` | 3 / 13, 5 | followable; a second copy is in the engine |
| inverse dual jet `M⁻¹ Φ` | flip back, divide by `γ=1` metric diagonal | `:889`, `:962` | 4 (`_probe_pairs`, `_flipped_back`, `_metric`, `_flipped`) / 14, 5 | hard to follow: `M⁻¹` is made by evaluating `_metric` on a ones array (`:541`), plus dtype and an `errstate` branch |
| Taylor ↔ derivative | `a[k]/k!`, `a[k]·k!` | `:1266`, `:1346`, `:1418`, `:1480` | 2 (`_factorial_scaled`, `_factorials`) / 10, 5 | reads as the mathematics; the `divide` flag selects between the map and its inverse |
| derivative data prepared | `(K⁻¹y, K b, K⁻¹v)` | `:1584`, `:1681` | 5 / 15, 6 | hard: a `kind` flag interleaves two functions; `K b` is written twice |
| block weight to Taylor | `K b` | `:1531` | 2 / 5, 2 | reads; 11 check lines before 1 of math |
| affine input jet | slot 0 `w`, slot `e_j` `p_j` | `:1769` | 1 (`_affine_jet_of_one_array`) / 3, 1 | followable with effort: 26 check lines first, the math in 4 lines at the end |
| one-hot input | `e_{index_i}` | `:1884` | 0 / 4, 2 | reads, after 13 check lines |
| pack `ι` / unpack `π` | zero-pad and stack / slice | `packing.py:216`, `:339` | 0 / 4, 2 | reads: checks first, then the math contiguous |
| data shape rule | `y` has `z`'s shape but `C` may be 1 | `packing.py:694` (and 5 twins) | — / 13, 5 | hard, but it is validation |
| block norms | `‖y_{i,k}‖` | `data_preparation.py:145` | 1 / 8, 5 | reads |
| equalizing weight | `1/max(n, floor·max n)` | `:307` | 0 / 0 | reads |
| rescale the direction | slot `k` × `ℓ^k` | `:417`, `:514` | 2 (`_scale_jet`, `_slot_factors`) / 14, 5 | reads with one opening of effort |
| rescale coordinates | `w⊙s`, `y⊘s` | `:608`, `:716` | 1 (`_scaled`) / 12, 5 | reads |
| unscale, ragged | `B_i diag(s_i)` | `:803` | 1 / 7, 4 | reads |
| unscale, uniform | `B_i diag(s_i)` padded | `:893` | 1 (`_selected`) / 5, 3 | hard: 41 lines, the multiply last; padding masks for a don't-care |

---

## 2. Helpers

Class: **M** mathematical unit, **F** fragment, **P** plumbing, **V** validation, **I** instrumentation, **D**
duplicate, **X** dead. "Name" is test 4: does it say what the thing is to a mathematician?

### `jets.py` (22, plus 3 lambdas)

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_lowest_precision_dtype` | 212 | 13 | 9 | the lowest float dtype among inputs (capped at jax's) | P | says what it computes |
| `_is_packed_vectors` | 227 | 6 | 7 | recognises the frontend class by its type's *name string* | V | passes |
| `_require_ragged` | 235 | 13 | 9 | refuse a non-tuple / empty tuple | V | passes |
| `_require_sample_members` | 250 | 13 | 5 | each sample member an array of ≥1 axis | V | passes |
| `_require_probe_data` | 265 | 11 | 6 | ragged + each array leads with `F` | V | passes |
| `_require_one_array` | 278 | 14 | 8 | refuse a tuple for apply/entries | V | passes |
| `_require_same_count` | 294 | 13 | 4 | paired sequences have one length | V | passes |
| `_factorials` | 309 | 10 | 3 | the table `k_1!…k_m!` on the box | M | passes |
| `_taylor_block_weight` | 321 | 18 | 2 | `K b`, with dtype and copy | M (+P) | passes |
| `_flipped` | 341 | 6 | 6 | `Φ` on one array | M | passes |
| `_flipped_held` | 349 | 19 | 12 | `Φ` without checks for the transposes; passes a malformed `c` through *unflipped* "for the engine to refuse in its words" (`:355-357`) | P | fails: "held" is the engine's container (`HeldVariables`) |
| `_read_scale` | 373 | 8 | 3 | `γ` is a scalar | V | passes |
| `_read_block_weight` | 383 | 20 | 6 | block weight has the block shape | V | passes |
| `_read_jet_axes` | 405 | 16 | 9 | an array leads with `F` | V | passes |
| `_read_full_weight` | 423 | 21 | 2 | the loose full-weight shape rule | V, D (of `packing._check_against_z`'s rule) | passes |
| `_probe_pairs` | 446 | 54 | 4 | checks `r` and both weights in both forms, **and** returns the (array, block row, full weight) triples | V + P | fails: returns triples, and the name hides that it is mostly a checker |
| `_apply_pair` | 502 | 21 | 5 | checks for apply/entries; returns only `order` | V | fails: returns no pair |
| `_flipped_back` | 525 | 21 | 2 | `M⁻¹Φ` on one array | M (+P) | half: says the flip, hides the division by `M` |
| `_prepare_derivative_data` | 548 | 43 | 2 | the body of both `prepare_*_derivative_data`, by a `kind` flag | F + V | passes as a name; the flag is the problem |
| `_metric` | 1027 | 38 | 10 | `γ b² f² r`: the Riesz map's one formula | M | passes |
| `_factorial_scaled` | 1249 | 15 | 5 | `a[k]/k!` or `a[k]·k!` by a `divide` flag | M | passes |
| `_affine_jet_of_one_array` | 1753 | 14 | 1 | the affine jet of one array | M | passes |
| lambda `flippable` | 360 | 1 | — | is it an array of enough rank | V | — |
| lambda `taylor` | 579 | 2 | — | kind dispatch: per mode or one array | P | — |
| lambda `array` | 1880 | 1 | — | a number to a 0-d array | P | — |

Counts: M 7 (`_factorials`, `_taylor_block_weight`, `_flipped`, `_flipped_back`, `_metric`, `_factorial_scaled`,
`_affine_jet_of_one_array`); V 11; P 2 (+2 lambdas); F 1 (`_prepare_derivative_data`, also V); mixed V+P 1
(`_probe_pairs`). Names failing test 4: `_flipped_held`, `_probe_pairs`, `_apply_pair`, half `_flipped_back`.

### `packing.py` (15)

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_form` | 151 | 10 | 29 | tuple/list → ragged, array → packed | P | passes (the module's word) |
| `_given` | 163 | 7 | 16 | how a message names what was given | V (message) | fails |
| `_is_member` | 172 | 7 | 6 | array or number | V | passes |
| `_ragged_refusal_end` | 184 | 9 | 9 | the end of a refusal sentence (sniffs `PackedVectors`) | V (message) | fails: names a piece of a sentence |
| `_packed_refusal_end` | 195 | 10 | 2 | same, the other form | V (message) | fails |
| `_read_int` | 207 | 7 | 3 | an integer | V | passes |
| `_read_sizes` | 306 | 11 | 2 | a tuple of integers | V | passes |
| `_read_shape` | 319 | 9 | 2 | mode sizes, `d ≥ 1` | V | passes |
| `_read_stack` | 330 | 7 | 1 | `C` | V | passes |
| `_index_member` | 385 | 18 | 1 | a list of integers to an array | P/V | passes |
| `_require_index_members` | 405 | 27 | 9 | integer arrays of one shape `W` | V (+P: returns arrays) | passes |
| `_require_input_jets` | 499 | 35 | 2 | the ragged sample's shapes; returns `W` | V | passes |
| `_require_ragged_sample` | 622 | 17 | 1 | sample is ragged (three messages by kind) | V | passes |
| `_check_data` | 641 | 51 | 6 | the body of six checkers by a `kind` flag | V | passes |
| `_check_against_z` | 882 | 67 | 3 | the data / full-weight shape rule | V | passes |

Counts: V 13, P 2 (`_form`, `_index_member`); no M — correctly, since the mathematics (`ι`, `π`) is inline in the
public functions. Names failing test 4: `_given`, `_ragged_refusal_end`, `_packed_refusal_end`.

### `data_preparation.py` (7)

| Name | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_scaled` | 122 | 11 | 3 | last axis times (or over) a scale vector | M | passes, though it does not say which axis |
| `_block_norms_F` | 135 | 8 | 3 | `‖y[k]‖` per slot | M | passes |
| `_slot_factors` | 366 | 12 | 1 | the table `ℓ_1^{k_1}…ℓ_m^{k_m}` | M (the twin of `_factorials` with another 1-D factor) | passes |
| `_scale_jet` | 380 | 9 | 2 | slot `k` times that table | M | passes |
| `_read_lengths` | 391 | 13 | 2 | one length or one per jet variable | V/P | passes |
| `_read_direction_order` | 406 | 9 | 2 | `order` with `m ≥ 1` | V | passes |
| `_selected` | 1019 | 8 | 1 | `where(mask, x, 0)` | P, **D** (same name and body at `optimization/fitting.py:514` and `base/corewise.py:460`) | fails |

Counts: M 4, V 1, V/P 1, P+D 1. One name fails (`_selected`).

### Totals (44 helpers + 3 lambdas)

M 11, V 25, P 5 (+2 lambdas), V+P 1, F 1, D 1 (plus a second statement of one rule in `_read_full_weight`), X 0.
Names failing test 4: 8. **The helpers that are mathematics are good: each is a unit with a mathematical name.** The
difficulty is elsewhere: the validators outnumber them two to one, and four of the helpers that hold mathematics
(`_probe_pairs`, `_prepare_derivative_data`, `_flipped_back`, `_flipped_held`) mix it with checking, dtype or
message routing.

---

## 3. The hardest cases

### 3.1 The dual jet and its inverse: three writings and an inverse metric made from ones

**Mathematics.** `dual = Φ(M r)` with `γ = 1`; its inverse `r = M⁻¹ Φ(dual)`, `M⁻¹ = diag(1/(b² f²))`.

**Current code.**

```python
# jets.py:799-802 (probe_jet_to_dual_jet)
    order, pairs, _ = _probe_pairs(order, jet, block_weight, full_weight, 'probe_jet_to_dual_jet', True, 'the jet')
    xnp, _, _ = get_backend(False, tree_contains_jax((jet, block_weight, full_weight)))
    return tuple(xnp.asarray(_flipped(_metric(jet_X, block_X, full_X, None, xnp), len(order)))
                 for jet_X, block_X, full_X in pairs)

# jets.py:534-545 (_flipped_back, the inverse for one array)
    xnp, _, _ = get_backend(False, use_jax)
    dtype = _lowest_precision_dtype(xnp, dual_X, block_X, full_X)
    if dtype is None:
        dtype = np.dtype(xnp.result_type(float))
    jet_X = _flipped(xnp.asarray(dual_X, dtype=dtype), m)
    if block_X is None and full_X is None:
        return xnp.asarray(jet_X)
    diagonal = _metric(xnp.ones((1,) * jet_X.ndim, dtype=dtype), block_X, full_X, None, xnp)    # the diagonal of M
    if use_jax:
        return xnp.asarray(jet_X / diagonal)
    with np.errstate(divide='ignore', invalid='ignore'):        # a zero divisor: inf or nan, silently, as on jax
        return xnp.asarray(jet_X / diagonal)                    # a 0-d quotient is an array, not a numpy scalar

# sampling_steps.py:997-998 (w_tilde_step: the engine's own dual jet)
    seed = [jets._metric(array, block, full, None, xnp)[(slice(None),) * lead + (slice(None, None, -1),) * lens.P]
            for array, block, full, _, lead in _modes(kind, r, block_weight, _with_K(full_weight, kind, lens), xnp)]
```

**What makes it hard.** Test 7: the dual jet is written twice, once in `jets.py` and once in the engine, where the
flip is an inline slice instead of `_flipped`, and the per-mode split comes from a different helper (`_modes`
instead of `_probe_pairs`). Test 5: in `_flipped_back`, 3 of 11 lines are the mathematics; the rest is dtype, an
early return, and an `if use_jax` that only chooses whether to wrap in `np.errstate` (which does nothing to jax
operations). Test 4: `M⁻¹` has no name; a reader must see that `_metric` of a ones array of rank `ndim` is the
diagonal of `M`.

**Rewrite sketch.**

```python
def _flipped_back(
        dual_X:   NDArray,                  # one array of a dual jet, flipped
        block_X:  typ.Optional[NDArray],    # its part of the block weight
        full_X:   typ.Optional[NDArray],    # its full weight
        m:        int,                      # the number of jet axes
        use_jax:  bool,
) -> NDArray:                               # M^{-1} Φ dual_X: every jet axis flipped back, divided by b**2 f**2
    xnp, _, _ = get_backend(False, use_jax)
    dtype = _lowest_precision_dtype(xnp, dual_X, block_X, full_X)
    if dtype is None:
        dtype = np.dtype(xnp.result_type(float))
    jet_X = _flipped(xnp.asarray(dual_X, dtype=dtype), m)                                     # Φ⁻¹ = Φ
    M_X = _metric(xnp.ones((1,) * jet_X.ndim, dtype=dtype), block_X, full_X, None, xnp)      # diagonal of M
    with np.errstate(divide='ignore', invalid='ignore'):     # numpy only: a zero weight gives inf/nan, as on jax
        return xnp.asarray(jet_X / M_X)

# sampling_steps.py:997, the engine's dual jet with jets' flip:
    seed = [jets._flipped(jets._metric(array, block, full, None, xnp), lens.P, lead)
            for array, block, full, _, lead in _modes(kind, r, block_weight, _with_K(full_weight, kind, lens), xnp)]
```

**Honest cost.** With no weights the rewrite divides by an array of ones instead of returning early: one extra
elementwise division, on a path the engine and the CG loop never take. The "may return a view" property of the
no-weight case goes. The engine line is the same computation, so the compiled program is unchanged. Not done here:
making the engine call the public converter, which would re-run the checks inside the engine.

### 3.2 `_prepare_derivative_data`: two functions joined by a `kind` flag

**Mathematics.** For derivative data `y`, block weight `b` and validation data `v`: return `(K⁻¹ y, K b, K⁻¹ v)`,
`K = diag(k!)`, where `b = None` means ones on the derivatives, so `K b = K·1`, the table of factorials.

**Current code** (`jets.py:564-590`, after the signature):

```python
    order = contractions._read_order(order, name)
    F, m = tuple(n + 1 for n in order), len(order)
    for what, value in (('y', y), ('validation', validation)):
        if value is None and what == 'validation':
            continue
        if kind == 'probe':
            _require_probe_data(value, F, name, what)
        else:
            _require_one_array(value, 'apply', name, what)
            _read_jet_axes(value, F, 0, 0, name, what)
    if kind == 'probe' and validation is not None and len(validation) != len(y):
        raise ValueError('%s: validation has %d arrays (modes) but y has %d' % (name, len(validation), len(y)))
    d = (len(y),) if kind == 'probe' else ()
    _read_block_weight(block_weight, d + F, kind, order, name)
    xnp, _, _ = get_backend(False, tree_contains_jax((y, block_weight, validation)))   # once, over all the inputs
    taylor = lambda value: (tuple(_factorial_scaled(value_X, order, True, xnp) for value_X in value)
                            if kind == 'probe' else _factorial_scaled(value, order, True, xnp))
    y_taylor = taylor(y)
    if block_weight is None:
        dtype = _lowest_precision_dtype(xnp, *(y_taylor if kind == 'probe' else [y_taylor]))
        dtype = np.dtype(xnp.result_type(float)) if dtype is None else dtype
        table_F = xnp.asarray(_factorials(order), dtype=dtype)
        block_taylor = table_F * xnp.ones(d + (1,) * m, dtype=dtype) if kind == 'probe' else table_F   # a new array
    else:
        block_taylor = _taylor_block_weight(block_weight, order, len(d), xnp)
    validation_taylor = None if validation is None else taylor(validation)
    return y_taylor, block_taylor, validation_taylor
```

**What makes it hard.** Test 6: six `kind` tests (`:569, 574, 576, 579, 583, 586`) interleave two functions that the
public API keeps apart. Test 7: `K b` is written twice, once in `_taylor_block_weight` and once inline for `b = None`
(`:583-586`). Test 5: the three lines of mathematics (`y_taylor`, `block_taylor`, `validation_taylor`) are
separated by the `None` branch. Two openings (`prepare_probe_derivative_data` → here → `_factorial_scaled`,
`_taylor_block_weight`, `_factorials`), depth 6.

**Rewrite sketch** (the probe function; the apply one is the same with `_require_one_array` + `_read_jet_axes`,
`lead = 0` and no per-mode tuples):

```python
def prepare_probe_derivative_data(order, y, block_weight=None, validation=None):   # signature as today
    name = 'prepare_probe_derivative_data'
    order = contractions._read_order(order, name)
    F = tuple(n + 1 for n in order)
    _require_probe_data(y, F, name, 'y')
    if validation is not None:
        _require_probe_data(validation, F, name, 'validation')
        _require_same_count(name, (('y', y), ('validation', validation)))
    _read_block_weight(block_weight, (len(y),) + F, 'probe', order, name)
    xnp, _, _ = get_backend(False, tree_contains_jax((y, block_weight, validation)))
    if block_weight is None:                               # ones on the derivatives
        dtype = _lowest_precision_dtype(xnp, *y)
        dtype = np.dtype(xnp.result_type(float)) if dtype is None else dtype
        block_weight = xnp.ones((len(y),) + F, dtype=dtype)
    # Taylor coordinates: K^{-1} y, K b, K^{-1} v
    y_taylor = tuple(_factorial_scaled(y_FX, order, True, xnp) for y_FX in y)
    block_taylor = _taylor_block_weight(block_weight, order, 1, xnp)
    validation_taylor = (None if validation is None
                         else tuple(_factorial_scaled(v_FX, order, True, xnp) for v_FX in validation))
    return y_taylor, block_taylor, validation_taylor
```

**Honest cost.** About 12 lines of checks repeated between the probe and apply functions, which is what the public
split already implies. The dtype of the `None` case is taken from `y` instead of `y_taylor`; these agree except for
an integer `y` (where `y_taylor` is float and `y` gives `None`, falling to the default float, which is the same
result). The refusal message for a validation count mismatch is `_require_same_count`'s wording instead of
`:575`'s. No performance effect.

### 3.3 The block decomposition of `Y*` is held in three places, one of them inside a validator

**Mathematics.** `Y*` is a direct sum of blocks; the metric is block-diagonal. To apply anything per block, pair each
array of `r` with its row of the block weight and its full weight: ragged probe, `(r_i, b_i, f_i)` for each mode;
packed probe, `(r, b, f)` whole; apply and entries, `(r, b, f)`.

**Current code.** In `jets._probe_pairs` (`jets.py:446-499`) the split is two lines among 38 of checks:

```python
    if isinstance(r, (tuple, list)):
        d = len(r)
        ...                                                 # 14 lines of checks
        return order, [(r[i], None if block_weight is None else block_weight[i],
                        None if full_weight is None else full_weight[i]) for i in range(d)], True
    _read_jet_axes(r, F, 1, 1, name, what)
    ...                                                     # 10 lines of checks
    return order, [(r, block_weight, full_weight)], False
```

The engine writes the same split as `sampling_steps._modes` (`sampling_steps.py:855-913`, with two more fields:
edge count and mode lead), and the oracle a third time inline (`optimization/fitting.py:472-479`, ragged branch of
`_y_metric_y_terms`).

**What makes it hard.** Test 7 (one operation, three writings) and test 5 (the split is the last line of a checker,
so a reader looking for "how does the metric know which row goes with which mode" finds it at the end of a 54-line
function named for pairs that returns triples). Test 6: `_probe_pairs` takes a `ragged_only` flag that changes what
it refuses.

**Rewrite sketch.** One split, `sampling_steps._modes` moved into `jets.py` unchanged (the engine already imports
`jets`; same folder, so the import graph allows it). `_probe_pairs` then only checks.

```python
def probe_data_metric(order, r, block_weight, full_weight, minibatch_scale):   # signature as today
    name = 'probe_data_metric'
    _read_scale(minibatch_scale, name)
    _probe_pairs(order, r, block_weight, full_weight, name, False, 'r')        # the checks; result unused
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight, minibatch_scale)))
    M_r = [_metric(r_X, block_X, full_X, minibatch_scale, xnp)                # M = γ b² f², block by block
           for r_X, block_X, full_X, _, _ in _modes('probe', r, block_weight, full_weight, xnp)]
    return tuple(M_r) if isinstance(r, (tuple, list)) else M_r[0]
```

**Honest cost.** `_probe_pairs` would then be misnamed (it only checks); renaming it is a naming question for
Nick. `_modes` takes a `kind` string, but only to set the edge count; its output type does not depend on it. The
oracle's third copy could use `_modes` as well, but it broadcasts `y` to `z`'s shape first; I did not work that out.
No effect on the compiled program.

### 3.4 `ut3_unscale_coordinates`: 41 lines for one multiply

**Mathematics.** `B_i ← B_i diag(s_i)`, `G` unchanged, on the padded supercore: `B_{dCnN} ← B_{dCnN} · s_{dN}`.

**Current code** (`data_preparation.py:975-1016`, checks trimmed to their first lines):

```python
    if packing._form(x[0]) != 'packed':  raise TypeError(...)                    # the layer
    tucker_supercore, tt_supercore, shape, masks = x
    B_shape, G_shape = tuple(np.shape(tucker_supercore)), tuple(np.shape(tt_supercore))
    if len(B_shape) < 3:                  raise ValueError(...)
    if packing._form(tt_supercore) != 'packed':  raise TypeError(...)
    d, C, n, r = B_shape[0], B_shape[1:-2], B_shape[-2], (G_shape[-1] if G_shape else 0)
    for part, got, due, expected in (...4 rows...):                               # shapes of x's parts
        if got != expected:  raise ValueError(...)
    xnp, _, _ = get_backend(True, tree_contains_jax((tucker_supercore, scales)))
    d, N = tucker_supercore.shape[0], tucker_supercore.shape[-1]
    if packing._form(scales) != 'packed':  raise TypeError(...)
    if tuple(np.shape(scales)) != (d, N):  raise ValueError(...)
    down, left = (np.asarray(mask, dtype=bool) for mask in masks)
    mode_mask_dN = np.arange(N)[None, :] < np.asarray(shape)[:, None]
    mode_mask = mode_mask_dN.reshape((d,) + (1,) * (tucker_supercore.ndim - 2) + (N,))
    scales_dN = _selected(scales, mode_mask_dN)
    tucker_supercore = _selected(tucker_supercore, down[..., None] & mode_mask)
    tt_supercore = _selected(tt_supercore, left[:-1, ..., None, None] & down[..., None, :, None]
                             & left[1:, ..., None, None, :])
    dtype = _lowest_precision_dtype(xnp, tucker_supercore, scales_dN)
    scales_dCnN = xnp.asarray(scales_dN, dtype=dtype).reshape((d,) + (1,) * (tucker_supercore.ndim - 2) + (N,))
    return xnp.asarray(tucker_supercore, dtype=dtype) * scales_dCnN, tt_supercore, shape, masks
```

**What makes it hard.** Test 5: one line of mathematics after 40. Seven lines (`:1007-1013`) zero the padding of
the output, which the project guide calls don't-care, including the TT supercore, which the operation does not use.
Test 7: `_selected` is the third function of that name and body (`optimization/fitting.py:514`,
`base/corewise.py:460`).

**Rewrite sketch.**

```python
def ut3_unscale_coordinates(x, scales):                     # signature as today
    _check_ut3_unscale_coordinates(x, scales)               # lines 975-1006 moved, unchanged
    tucker_supercore, tt_supercore, shape, masks = x
    xnp, _, _ = get_backend(True, tree_contains_jax((tucker_supercore, scales)))
    dtype = _lowest_precision_dtype(xnp, tucker_supercore, scales)
    B_dCnN = xnp.asarray(tucker_supercore, dtype=dtype)
    s_dCnN = xnp.asarray(scales, dtype=dtype).reshape(scales.shape[:1] + (1,) * (B_dCnN.ndim - 2) + scales.shape[-1:])
    return B_dCnN * s_dCnN, tt_supercore, shape, masks      # B_i diag(s_i); G unchanged
```

**Honest cost.** The output's padding is no longer zero: it is the input's padding times the scales' padding. With
`pack_vectors`' zero-padded scales and finite padding in the supercore, it stays finite. If a caller pads the scales
with `inf` or `nan`, the padding becomes non-finite; whether a later function then fails is the known rough edge the
guide leaves to Nick. The checks could also stay inline above the mathematics rather than move to a helper; what
matters is that the multiply is not split by masking.

### 3.5 (Lane question 2, second example) `affine_jet`: 4 lines of mathematics after 26 of checks

**Mathematics.** `affine_jet(w, p_1…p_m)[k] = w` if `k = 0`, `p_j` if `k = e_j`, `0` otherwise, on the box `(2,)*m`,
per mode, the jet axes first (ragged) or after the mode axis (packed).

**Current code** (`jets.py:1847-1881`): a `PackedVectors` refusal loop (`:1847-1851`), then `m == 0` (`:1852-1854`),
then backend choice, then a packed branch with a 6-line check loop and the call (`:1856-1864`), then a ragged branch
with a 14-line check loop and the call (`:1865-1881`). The checks of each form are between the dispatch and the
mathematics of that form.

**Rewrite sketch.**

```python
def affine_jet(ww, *directions):                            # signature as today
    _check_affine_jet(ww, directions)                       # lines 1847-1851, 1857-1863, 1866-1879, unchanged
    if not directions:
        return ww if is_ndarray(ww) else tuple(ww)
    xnp, _, _ = get_backend(True, tree_contains_jax((ww, directions)))
    if is_ndarray(ww):                                      # packed: (d,)+W+(N,), jet axes after the mode axis
        return _affine_jet_of_one_array(ww, directions, 1, xnp)
    array = lambda a: a if is_ndarray(a) else np.asarray(a)                       # a number: a 0-d array
    return tuple(_affine_jet_of_one_array(array(ww[i]), [array(p[i]) for p in directions], 0, xnp)
                 for i in range(len(ww)))
```

**Honest cost.** One more function definition (the checker), which a reader opens only for the checks. Behaviour
unchanged.

---

## 4. Habits

1. **The mathematics is split from its checks by being the last line of a checker.** When a checker also returns
   the decomposition the caller needs, the decomposition becomes invisible. Keep checkers returning nothing (or the
   value they read) and write the decomposition where it is used. Sites: `_probe_pairs` `jets.py:486-487, 499`;
   `_require_input_jets` returns `W` `packing.py:533`, used by `_check_data` `:664`; `_require_index_members` returns
   the arrays `:431`, used by `index_to_one_hot` `jets.py:1960`.
2. **The public API splits by kind; one level down a `kind` string joins the halves again.** Where the flag only
   chooses a message, it is harmless. Where it chooses the computation, the reader must untangle two functions. Sites:
   `_prepare_derivative_data` `jets.py:569-586` (computation); `_check_data` `packing.py:661-691` (checks);
   `sampling_steps._modes`, `_with_K` (layout). A guide for new code: when the public functions are split by kind,
   write their mathematics in each, and share only mathematical units (`_factorial_scaled`, `_metric`).
3. **Error wording shapes control flow.** A message to name the exact fix leads to extra branches, double calls and
   pass-throughs. Sites: `check_vectors` calls `_require_input_jets` twice so a form error comes before a shape
   error (`packing.py:581-583`); `_flipped_held` hands a malformed `c` on unflipped so the engine refuses it
   (`jets.py:355-367`); `_check_data` catches and re-raises with an appended sentence (`packing.py:665-668`); the
   backend sniffs the frontend's `PackedVectors` by type name (43 lines of code or docstring in these three modules mention it, e.g. `jets.py:232`,
   `packing.py:190`). Twelve `jets.py` helpers thread `name`/`what` strings for messages.
4. **One question asked several ways.** "Is it ragged?" is `packing._form(x) == 'ragged'`, `isinstance(x, (tuple,
   list))` or `not is_ndarray(x)` depending on the site (`jets.py:243`, `:469`, `:1856`). "Mask the padding" is
   `_selected` three times. "The full weight's shape rule" is stated twice (`jets.py:423`, `packing.py:882`).
5. **Machinery kept for exact dtypes.** `_lowest_precision_dtype` and its `if dtype is None` fallback appear at nine
   sites (`jets.py:331-333`, `:535-537`, `:583-584`, `:1049-1051`, `:1260`; `data_preparation.py:130`, `:387`,
   `:1014`); `_metric`'s docstring prescribes the order of casts and squares (`jets.py:1041-1044`) to reproduce the
   pre-arc weighting bit for bit (round 1, I-4). Bitwise equality is don't-care. The dtype rule itself (a float32
   `r` stays float32) may matter for compile keys; the ordering of casts does not.

---

## 5. Models

- **`_metric`** `jets.py:1027`: the Riesz map in one place, used by the public metrics, the dual jets, the engine and
  the oracle. Its docstring says it is "the only place in the library where the weights are squared and
  multiplied", and that is true (`sampling_steps.py:923, 997, 1079`; `optimization/fitting.py:468, 478, 492`).
- **`_flipped`, `_factorials`, `_factorial_scaled`, `_slot_factors`, `_scale_jet`, `_block_norms_F`,
  `_affine_jet_of_one_array`**: each a mathematical unit with a mathematical name, a few lines long, layout in its
  local suffixes.
- **`pack_vectors` / `unpack_vectors`**: checks first, then `ι` and `π` contiguous at the end
  (`packing.py:299-303`, `:382`). A reader skips to the end and sees the mathematics.
- **`equalizing_weight`**, **`probe_rescale_coordinates`**, **`t3_unscale_coordinates`**: the formula is the
  return line.
- **The signature comments** across all three modules state the typed space (`# Y*`, `# M r: Y`, `# Y, flipped`,
  `# ℝ per block`, `# P_in_i⊗V_i`). This is the structure Nick asked for, and it is done.
- **The module docstrings** of `jets.py` (`:5-80`) and `data_preparation.py` (`:5-43`) state the mathematics before
  the code: the two weights, Taylor everywhere, the three preparations.

---

## 6. Deviations from a clean specification

- **The space names are inverted relative to the lane brief**: the code's `Y*` is the measurements, `Y` the predual,
  `M: Y* → Y` (`docs/glossary.md:781`). Consistent inside the library; worth confirming it is the convention Nick
  holds.
- **The derivative converters are two typed maps each** (`Y*` derivative→Taylor and `Y` Taylor→derivative share
  `probe_derivatives_to_taylor`, `jets.py:1268-1271, 1280-1283`). Under "vectors and covectors are different types"
  this is one function for two maps, named for one.
- **`derivative_block_weight_to_taylor` takes either kind's block shape** (`jets.py:1576`), against the module rule
  that the kind is in the name.
- **Sibling probe functions accept different forms**: metric and flip take ragged or packed; dual-jet and derivative
  converters only ragged (`jets.py:19-22`, `:464-468`).
- **The dual jet is written in the engine as well as in `jets.py`** (§3.1).
- **The block split is written three times** (§3.3).
- **Two statements of the full-weight shape rule**, one loose (`_read_full_weight`, any middle axis may be 1, so `K`
  passes) and one strict (`_check_against_z`, only `W` and `C`).
- **Masking padding for a don't-care**: `ut3_unscale_coordinates` (§3.4).
- **`b = None` in derivative data means ones on the derivatives**, so the returned block weight is `k!`, not `None`
  (`jets.py:582-586`); correct, and documented, but `None` means different things before and after preparation.
- **`docs/entries_apply_probe.md:331-341`** describes `*_derivatives` methods and a "symmetric directional
  derivatives" API (`order` axis, one repeated direction `P`); the code in this lane has the jet shape `order` tuple,
  the box `F`, and `affine_jet`. That section is stale: no `probe_derivatives` method is defined anywhere in `t3toolbox/` (grep).
- **`jet_contract` is not called by any of the three modules.** Their only use of `contractions` is the private
  `_read_order` (11 sites). The connection is the flip convention, which exists for `jet_contract`'s readout.

---

## 7. Not determined

- Whether any compiled program depends on `_lowest_precision_dtype`'s exact rule (a dtype change is a compile-key
  change); I did not trace dtype through the engine.
- Whether later functions tolerate non-zero or non-finite padding after the §3.4 rewrite.
- The exact validation share of `jets.py`. I classified helpers and read every body, but did not recount lines;
  round 1's "about 145 of 330 code lines" matches what I see within ±30 depending on whether dtype and dispatch
  lines count as checking.
- Whether the oracle's split (`optimization/fitting.py:463-492`) can use `_modes` without changing its broadcast of
  `y` to `z`'s shape.
- Whether Nick wants the derivative converters split into four typed maps (`Y*` and `Y` versions) or accepts one
  array map read two ways. This is a typing question, not a simplification one.
