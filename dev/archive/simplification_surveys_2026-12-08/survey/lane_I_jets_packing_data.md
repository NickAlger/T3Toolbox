# Lane I: jets, packing, data preparation, the dense reference

Surveyed on branch `graded-messages` at `27b9341b`. Read-only. No tests run. Line numbers are of that commit.
Caller counts are `grep -w` over `t3toolbox/` (library, the module itself excluded), `tests/`, `examples/`, and
`docs/` without `docs/_build`. "lib 0 code" means every library hit is a docstring or a re-export, never a call.

---

## 0. The mathematics of each module, in a paragraph

**Jets (`backend/sampling/jets.py`).** A sampling function evaluated along `w + s_1 p_1 + ... + s_m p_m` is a
polynomial in `s`; the library stores it by its Taylor coefficients on the box `F = (n_1+1, ..., n_m+1)` (leading
"jet axes"). The arithmetic of these truncated polynomials (multiplying them through a contraction) lives in one
place, `contractions.jet_contract` (`backend/base/contractions.py:740`); `jets.py` contains none of it. What
`jets.py` holds is everything *around* a jet: (a) the input jet `affine_jet` (slot 0 is `w`, slot `e_j` is `p_j`) and
the one-hot input `index_to_one_hot`; (b) the change of coordinates between Taylor coefficients and derivatives,
slot `k` times or divided by `k_1!...k_m!`; (c) the data metric `M r = γ b² f² r` (a diagonal weight on the
measurement space, `b` one number per block, `f` one per measured number); (d) the "flip", reversing every jet axis,
and the "dual jet" = flip ∘ metric. The flip exists because the engine stores an element `c` of the predual `Y` so
that the pairing `<c, a> = Σ_k c[k] a[k]` becomes the corner coefficient `s^order` of the truncated product
`flip(c) · a`, which `jet_contract` computes. So **a dual jet is `flip(M r)`: a weighted residual with its jet axes
reversed, the engine's storage form of a seed.**

**Packing (`backend/sampling/packing.py`).** A per-mode object (`d` arrays, mode `i` of width `N_i`) is an element
of `⊕_i (lead ⊗ ℝ^{N_i})`. The uniform layer wants one array with the mode axis first so that `scan`/`vmap` run over
modes: packing is the zero-padding embedding into `ℝ^d ⊗ lead ⊗ ℝ^N` (`pad` the last axis to `N`, `stack`), and
unpacking is its left inverse given the `N_i` (`packed[i, ..., :N_i]`). Input jets with different jet sizes per mode
are also zero-filled on the jet axes (zero coefficients, the same polynomial). The entries index has no edge: packing
is `np.stack`, unpacking `tuple()`. The module also holds the *checkers* of the ragged form (the widths still exist
only there).

**Data preparation (`backend/sampling/data_preparation.py`).** Three conditioning transforms a user applies before a
fit, all diagonal: (1) rescale coordinates, `w_i ← w_i ⊙ s_i` (and for probe `y_i ← y_i ⊘ s_i`, the data living
in the dual of mode `i`'s coordinates), with `B_i ← B_i diag(s_i)` to map the fitted tensor back; (2) rescale the
jet variable, `s_j = ℓ_j s'_j`, i.e. slot `k` of sample and data times `ℓ^k`; (3) equalize: block norms `‖y_block‖`
and the block weight `1/max(‖y_block‖, floor·max)`. Prepared from the user's ragged data, for the user, before the
batch is made. The library itself calls none of them.

**The reference (`backend/reference/sampling_definitions.py`).** Every engine variable (`mu`, `nu_L_dot`, `eta_D_tilde`,
...) and output (`z`, `g`, `JtJp`, `Kp`, `f`, ...) as one dense einsum over the part of the network it names. Jets are
obtained independently of `jet_contract`: evaluate the einsum at complex roots of unity and take an FFT
(`_on_grid`, `_taylor`, lines 336-377), exact for polynomials of known degree.

---

## 1. Map

| Module | Lines | Docstring | Code | Validation-like | Public | What computes vs what checks |
|---|---|---|---|---|---|---|
| `jets.py` | 1,974 | 1,062 | 330 | 49 | 18 | ~60 lines of mathematics (metric 8, factorials 5, flip 1, inverse 6, affine jet 8, one-hot 4, dtype rule 5, conversions ~10); ~145 lines read, check and word refusals |
| `packing.py` | 948 | 349 (fn) | 258 | 79 | 13 | ~12 lines of mathematics (pad+stack 3, slice 1, stack 1, tuple 1, the size-1 rule ~6); the rest reads containers and refuses |
| `data_preparation.py` | 1,118 | 689 | 152 | 36 | 11 | ~30 lines of mathematics; `ut3_unscale_coordinates` alone is 41 code lines for one multiply |
| `reference/sampling_definitions.py` | 3,529 | 1,782 | 475 | 34 | 38 | its own small machinery (~250 lines) plus 2-8 line definitions |
| frontend `PackedVectors` (`uniform_tucker_tensor_train.py:58-362`) | ~300 | ~110 | ~100 | 26 | class + helpers | validation and comparisons; no arithmetic |
| frontend `LeastSquaresBatch` (`fitting.py:141-490`) | ~350 | ~120 | ~110 | ~20 | class | re-wrapping the backend batch's members as `PackedVectors` |

How they call each other: `data_preparation` imports nine private readers from `jets` (`data_preparation.py:94-96`);
`jets` imports `packing` for its form readers and refusal wording; the engine (`sampling_steps.py:923, 997, 1079`) and
the oracle (`backend/optimization/fitting.py:468-492`) call `jets._metric`; the transposes call `jets._flipped_held`
(12 sites in `probing.py`, `apply.py`, `ut3_sampling.py`, `utv_sampling.py`); the ragged frontend calls
`packing.check_vectors`/`check_index` on every sampling call (`manifold.py:757, 842, 892, 937, 982`, and the TT
methods); `t3toolbox.fitting` re-exports 21 of these functions (`fitting.py:91-131`).

**Conventions for a jet.** There are two independent choices, and so at most four forms; three are in use:

| | forward order | flipped (every jet axis reversed) |
|---|---|---|
| Taylor coefficients | everything a user and the library pass: `z`, `y`, `r`, `Jp`, and `c` (a transpose's argument) | the engine's seeds (`JtJp_seed`, `w_tilde`) and tilde variables: internal |
| derivatives (`k!` times Taylor) | user data at the boundary only; converted once | not used |

Plus one typing distinction that changes no array: an element of `Y*` (a measurement) converts to derivatives by
`×k!`, an element of `Y` (a weighted residual, `c`) the contragredient way, `÷k!` (`jets.py:1280-1283`). The library
already has **one** user-facing convention (Taylor, forward). The flip is an engine storage choice that leaks into the
public API only through six functions nobody in the library calls (finding I-1).

---

## 2. Call stacks

**(a) Derivative data to a batch** (`prepare_probe_derivative_data(order, y, block)`):

1. `jets.prepare_probe_derivative_data` `jets.py:1584` — *forwards only* (1 code line) with `kind='probe'`.
2. `jets._prepare_derivative_data` `jets.py:548` — reads `order` (`contractions._read_order`), per array
   `_require_probe_data` → `_require_ragged` → `packing._form` / `_ragged_refusal_end`, `_read_jet_axes`;
   `_read_block_weight`; chooses numpy/jax.
3. `jets._factorial_scaled` `jets.py:1249` → `_factorials` `jets.py:309`, `_lowest_precision_dtype` `jets.py:212`:
   **the mathematics**, `y / k!`.
4. `jets._taylor_block_weight` `jets.py:321` → same two helpers: **the mathematics**, `b · k!`.

Five layers for `(y / k!, b · k!)`.

**(b) Weighted residual on a packed frontend batch** (`batch.data_metric(r)`, probe, uniform):

1. `fitting.LeastSquaresBatch.data_metric` `fitting.py:442` — `ut3._require_packed` (mode sizes, `N`), then:
2. `fitting.LeastSquaresBatch.data` `fitting.py:319` — *re-wraps* the frontend batch as a backend batch (`_unwrapped`).
3. `fb.LeastSquaresBatch.data_metric` `backend/optimization/fitting.py:195` — *dispatches on kind only*.
4. `jets.probe_data_metric` `jets.py:1067` — `_read_scale`, `_probe_pairs` `jets.py:446` (38 code lines of checks:
   `_read_order`, `_read_jet_axes`, `_read_block_weight`, `_read_full_weight`, container checks).
5. `jets._metric` `jets.py:1027` — **the mathematics**, `γ b² f² r` with the dtype rule.
6. back in (1): `xnp.where(_real_slots(...), m, 0)` (masks the padding of the output), `PackedVectors(m, sizes)`.

**(c) A transpose's seed** (`probing.t3_probe_corewise_transpose(x, ww, c, order)`):
`probing.py:360` → `jets._flipped_held(c, order, None)` `jets.py:349` (flip if the form looks right, else hand `c` on
untouched "for the engine to refuse in its words") → `HeldVariables(JtJp_seed=...)` → engine. The public
`probe_flip_jet_axes` is **not** on this path.

**(d) The engine's adjoint seed from a residual**: `sampling_steps.w_tilde_step` `sampling_steps.py:979` → `_modes`
`:855`, `_with_K` `:884` → `jets._metric` + an inline flip `:997`. The public `probe_jet_to_dual_jet` is **not** on
this path either.

**(e) Packing a batch** (`LeastSquaresBatch(...).pack()`, frontend):
`fitting.py:342` → `self.data` `:319` (re-wrap) → `uniform_fitting.pack_batch` `uniform_fitting.py:39` (47 code
lines: forms, mode sizes agree, modes agree before the edge, `N`) → `packing.pack_vectors` `packing.py:216` (18
statements of checks, then **3 lines**: `pad`, `stack`) → `LeastSquaresBatch._from_data` `fitting.py:327` (re-wrap as
`PackedVectors`) → `LeastSquaresBatch.__init__` `fitting.py:261` (re-checks forms and sizes) → `PackedVectors.__post_init__`
→ `validate` (`uniform_tucker_tensor_train.py:123, 134`). On a refusal, `pack` rewrites the backend's message by
string surgery on the prefix `'pack_batch: '` (`fitting.py:366-372`; the same at `PackedVectors.pack`,
`uniform_tucker_tensor_train.py:217-223`, on `'pack_vectors: '`).

---

## 3. Findings

### Summary

| id | category | one line | rough size | confidence |
|---|---|---|---|---|
| I-1 | 3, 1 | Six public flip / dual-jet functions have no library caller; the engine flips by itself | −6 public names, ~40 code, ~450 doc lines; ~400 test lines | high |
| I-2 | 3, 4 | Derivative conversion is one table `k!` but is seven public functions (plus four helpers) | −5 to −6 public names, ~40 code, ~550 doc lines | high |
| I-3 | 3, 2iii | The data metric is split in three by kind (G3's *extended* criterion); one left-aligned formula fits all three | −2 public names, ~20 code | high on the math, medium on the call |
| I-4 | 2i | A bitwise test against the pre-arc block weighting, and a dtype rule built to pass it | 1 test; `_lowest_precision_dtype` at 9 sites | medium |
| I-5 | 1 | Validation in jets is ~145 of 330 code lines; the full-weight rule is stated twice; the backend sniffs a frontend class by name at 16 sites to word messages | ~60 to 100 code lines | high (counts), medium (what to drop) |
| I-6 | 3 | `packing.py`: 13 public names for ~12 lines of arithmetic; six data/full-weight checkers have one library caller | −7 public names | high |
| I-7 | 1, 3, 2iii | `PackedVectors` and a second `LeastSquaresBatch` class exist to carry the mode sizes through the uniform frontend | ~250 code, ~1,100 test lines | medium; a judgement for Nick |
| I-8 | 2ii | Masking of padding that is don't-care: `ut3_unscale_coordinates` selects both supercores; the frontend batch's metric masks its output | ~30 code lines | medium-high |
| I-9 | 3 | `data_preparation`: 11 public one/two-liners; no example uses any; two layers of validation around `rescale_coordinates` | −4 to −8 public names, ~80 code, ~700 doc lines | high (usage), judgement on which to keep |
| I-10 | 3, 4 | Kind-split pairs whose computation is the same map over a tuple or one array (`probe_`/`apply_` rescale, block norms, converters) | folds ~10 names into ~4 | medium |
| I-11 | 2iii | Refusals of inputs that worked and gave right answers (K6/K7) | small code, many tests | medium |
| I-12 | 4 | Terms this area added for the user: dual jet, flip, `Y`/`Y*`, contragredient, data metric, block/full weight, of the type of `z`, form, edge, mode sizes, per-mode object | glossary | medium |
| I-13 | other | The reference imports the library's `dense_probe` / `dense_apply` / `dense_entries` for `z`, `Jp`, `g`, `Kp` | 3 imports | high (fact); low (whether it matters) |
| I-14 | 1 | The oracle computes `<y, M y>` outside the engine with its own checks and masking (40 code lines) | ~40 code | medium (another lane's area) |

---

### I-1. Six public flip / dual-jet functions have no library caller

- *Category*: 3 (API surface), 1.
- *Where*: `jets.py:597` `probe_flip_jet_axes`, `:652` `apply_flip_jet_axes`, `:696` `probe_jet_to_dual_jet`, `:805`
  `apply_jet_to_dual_jet`, `:889` `probe_dual_jet_to_jet`, `:962` `apply_dual_jet_to_jet`; their private
  `_flipped_back` `:525`.
- *What is there*: the flips are `array[(slice(None,None,-1),)*m]`; the dual jet is `flip(_metric(r, b, f, None))`;
  its inverse divides by the metric's diagonal. Each has 30-100 docstring lines.
- *Why it may be more than is needed*: the library never calls them. The transposes flip through
  `jets._flipped_held` (12 sites); the engine forms its seed itself in `sampling_steps.w_tilde_step:997`
  (`_metric(...)[..., ::-1]`). Library hits: 6 and 5 for the flips, all docstring cross-references; **0** for the four
  converters. They are not re-exported by `t3toolbox.fitting` either (by design: "backend only"). Users: tests only —
  `probe_jet_to_dual_jet` 30 refs in 5 test files, `apply_jet_to_dual_jet` 25, inverses 16 and 17, flips 10 and 8;
  examples 0; docs 0. The converters exist because an earlier design (M arc) had them as the engine's entry; the
  engine moved, the functions stayed. The only "user" is someone driving `sampling_variables(..., w_tilde=...)` by
  hand, i.e. the tests.
- *Options*: (a) make all six private, or delete them and have the tests build a seed by `r[::-1]` and the metric (the
  reference already has its own `_dual_jet`, `sampling_definitions.py:793`). (b) Keep one private `_flipped`.
- *What would be lost*: a public name for "the engine's form of `Y`". Nothing a fit uses. Risk: none numerically.
- *Size*: ~40 code lines, ~450 docstring lines in `jets.py`; tests `test_jets.py::TestDualJet` and `TestTheFlip`
  (~220 lines), `test_type_laws.py` converters (~60), parts of `test_data_metric.py`, `test_dispatch.py` (21 refs),
  `test_jax_absent.py` (5 refs).
- *Before/after for a probe-derivative user*: nothing changes; neither example touches them.
- *Question for Nick*: none needed, I think; it is a clear removal. The principle that settles it and its siblings:
  **an engine's internal representation (here the flipped storage of `Y`) has no public converters; the public
  boundary is in the forms a user holds.**

### I-2. Derivative conversion: one table, seven public functions

- *Category*: 3, 4.
- *Where*: `jets.py:1266` `probe_derivatives_to_taylor`, `:1346` `apply_derivatives_to_taylor`, `:1418`
  `probe_taylor_to_derivatives`, `:1480` `apply_taylor_to_derivatives`, `:1531` `derivative_block_weight_to_taylor`,
  `:1584` `prepare_probe_derivative_data`, `:1681` `prepare_apply_derivative_data`; helpers `_factorials:309`,
  `_taylor_block_weight:321`, `_prepare_derivative_data:548`, `_factorial_scaled:1249`. All seven re-exported by
  `t3toolbox.fitting`.
- *What is there*: the mathematics is the table `K[k] = k_1!...k_m!` on the box `F`; data are divided by it on their
  leading jet axes, a block weight multiplied by it. Each converter is 4 code lines, three of them checks. The two
  `prepare_*` bundle `(y/K, b·K or K, validation/K)`. The block-weight converter is kind-free (trailing axes), while
  the four converters are split by kind; the dev record lists this as a known inconsistency (`09_DECISIONS.md:701`:
  it "cannot tell a coinciding apply `F + W` from a probe table: a known silent misreading kept for naming economy").
- *Why it may be more than is needed*: seven names and 400+ docstring lines for "multiply or divide by `k!`". Usage:
  examples use `probe_taylor_to_derivatives` / `apply_taylor_to_derivatives` (3 files each, for generating
  ground-truth data and in the MC-SGD example's operator), `prepare_probe_derivative_data` (3 files),
  `prepare_apply_derivative_data` (1), `apply_derivatives_to_taylor` (2); `derivative_block_weight_to_taylor` and
  `probe_derivatives_to_taylor` 0. Library callers: 0 (re-exports only).
- *Options*:
  - (a) **One table function** `jet_factorials(order) -> F-shaped array` (today's `_factorials`) and nothing else; the
    user divides or multiplies. One name; the user sees the mathematics.
  - (b) **One kind-free pair** `derivatives_to_taylor(order, jets)` / `taylor_to_derivatives(order, jets)`: on a tuple
    or list map over the modes, on one array act on its leading jet axes (the same rule for probe-ragged and apply;
    the leading axes are the jet axes in both). Plus `jet_factorials(order)` for the block weight. Three names.
  - (c) Keep `prepare_*` as the one-call recipe but kind-free; drop the other five.
- *Before (uniform probe-derivative example, lines 101, 154)*:
  ```python
  data = list(probe_taylor_to_derivatives((order,), dense_probe(A, affine_jet(ww, pp), (order,))))
  y_tr, block, _ = prepare_probe_derivative_data((ORDER,), data_tr, np.tile(omega, (d, 1)))
  batch = LeastSquaresBatch('probe', (ORDER,), affine_jet(ww_tr, pp_tr), y_tr, block_weight=block).pack()
  ```
  *After, option (a)*:
  ```python
  k = jet_factorials((ORDER,))                                     # [0!, 1!, ..., ORDER!]
  data = [z * k[:, None, None] for z in dense_probe(A, affine_jet(ww, pp), (ORDER,))]
  y_tr = [z / k[:, None, None] for z in data_tr]
  batch = LeastSquaresBatch('probe', (ORDER,), affine_jet(ww_tr, pp_tr), y_tr,
                            block_weight=np.tile(omega * k, (d, 1))).pack()
  ```
  *After, option (b)*: `taylor_to_derivatives(...)`, `y_tr = derivatives_to_taylor((ORDER,), data_tr)`,
  `block_weight = np.tile(omega, (d, 1)) * jet_factorials((ORDER,))`.
  The ragged MC-SGD example (`fit_hilbert_from_apply_derivatives.py:126-131`) uses `apply_taylor_to_derivatives`
  three times, once as the contragredient inside its transpose; under (b) that is `taylor_to_derivatives`, under (a)
  `* k[:, None]`.
- *What would be lost*: the shape check that the leading axes are exactly `F` (a size-1 jet axis would broadcast
  against `k`); the "trap" of no weight on derivative data (ones on derivatives are `k!` on Taylor) is no longer
  enforced by a returned table, only documented. Numerically nothing.
- *Size*: ~40 code lines, ~550 docstring lines (including the 85-line module example); tests
  `test_jets.py::TestTheDerivativeBlockWeight`, `TestDerivativeData`, `TestTheKindFirstConverters` (~420 lines) and
  `tests/_derivative_data.py` (95).
- *Question for Nick*: "When a transformation is a fixed diagonal scaling a user can write in one line given a table,
  does the library ship the table, or the transformation per object?" This case and I-9 (`rescale_direction` is the
  same with `ℓ^k` for `k!`) would both be settled by it.

### I-3. The data metric split in three by kind

- *Category*: 3, 2iii (a decision recorded as an extension of G3 that Nick called "acceptable, but maybe we can deal
  with these by reconsidering the batch design", `09_DECISIONS.md:662`).
- *Where*: `jets.py:1067` `probe_data_metric`, `:1159` `apply_data_metric`, `:1218` `entries_data_metric`; the backend
  batch dispatches among them (`backend/optimization/fitting.py:222-225`).
- *What is there*: all three call `_metric(r_X, block_X, full_X, gamma)` (`jets.py:1027`), whose rule is "the block
  weight sits on the leading axes of `r_X`". `entries_data_metric` is literally `apply_data_metric` at `order=()`
  (its docstring says so; `09_DECISIONS.md:702` lists it as against G3's own criterion).
- *Why it may be more than is needed*: the left-aligned rule already covers every case without a kind: ragged probe
  (row `b[i]` on `r[i]`), packed probe (`(d,)+F` on the leading `(d,)+F`), apply (`F` on `F`), entries (`()`).
  The split exists only so the function can refuse one coincidence: a per-slot block weight `(n+1,)` passed against a
  probe `r` with `d = n+1` modes (`jets.py:1130-1137`). That case is real but narrow; and a fit's user calls
  `batch.data_metric(r)`, which knows the kind.
- *Options*: (a) one `data_metric(order, r, block_weight, full_weight, minibatch_scale)`, form-parametric (tuple →
  per mode), block weight left-aligned; (b) keep only `batch.data_metric` public and make the free function private.
- *What would be lost*: the shape check against the coincidence above when called outside a batch (the batch could
  keep it, since it knows the kind). Performance unchanged.
- *Size*: two public names; ~10 code lines; ~150 doc lines; tests that pick the function from a dict keyed by kind
  (the dev notes count 34 such sites, `04_DESIGN...md:575`) become one call.
- *Before/after*: the examples never call the free metrics; `batch.data_metric(r)` is unchanged.
- *Question for Nick*: G3's extended criterion ("split when the structural check depends on the kind") is the
  principle at stake; it also split `*_data_block_norms`, `*_rescale_*` and the converters (I-10). Is the original
  criterion ("split when the computation depends on the kind") the one to keep?

### I-4. Bitwise equality with the pre-arc block weighting, and a dtype rule built for it

- *Category*: 2i.
- *Where*: `tests/test_data_metric.py:182` `test_through_the_metric_it_is_the_old_block_weighting_bitwise`
  (`np.array_equal` and dtype equality against a hand copy of the old code, in all four float32/float64 pairings);
  `jets._lowest_precision_dtype` `jets.py:212`, used by `_metric`, `_taylor_block_weight`, `_flipped_back`,
  `_factorial_scaled`, `_prepare_derivative_data`, `data_preparation._scaled`, `_scale_jet`, `ut3_unscale_coordinates`
  and `sampling_variables` (9 modules/sites); `_metric`'s docstring (`jets.py:1041-1044`) specifies the order of casts
  and squares ("each square is formed in it; the product `block**2 * full**2` only when both are given; then `* r_X`;
  `gamma` last").
- *What is there*: a result dtype of "the lowest floating precision of every input", with every operand cast before
  the square. The test pins that the new metric reproduces the old weighting to the last bit, including where a square
  formed in float64 and cast to float32 would differ.
- *Why it may be more than is needed*: Nick: "We do not require bitwise identical results" (2026-11-20,
  `09_DECISIONS.md:665`). The part of the dtype rule that matters for performance is "a float32 `r` stays float32";
  that is one line (`w = xnp.asarray(w, dtype=r.dtype)`), not a lowest-of-all rule across `r` and two weights.
- *Options*: (a) delete the bitwise test; replace with `allclose` to a dense formula; (b) replace
  `_lowest_precision_dtype` by "cast the weights to `r`'s dtype" in `_metric` and the converters.
- *What would be lost*: a float64 `r` with a float32 weight would compute in float64 (today: float32). That is the
  user's own mix; I see no stability loss.
- *Size*: one test (~35 lines), `_old_block_weighting` helper; `_lowest_precision_dtype` (5 lines) and ~15 call-site
  lines; docstring sentences about the dtype in a dozen functions.
- *Not checked*: whether any jit-compiled path relies on the result dtype being the lowest (a dtype change changes the
  compilation key).

### I-5. Validation volume in `jets.py`, two statements of one rule, and frontend-aware messages in the backend

- *Category*: 1 (shape validation is known; this notes what goes beyond shapes).
- *Where*: `_require_ragged:235`, `_require_sample_members:250`, `_require_probe_data:265`, `_require_one_array:278`,
  `_require_same_count:294`, `_read_scale:373`, `_read_block_weight:383`, `_read_jet_axes:405`,
  `_read_full_weight:423`, `_probe_pairs:446` (38 code lines), `_apply_pair:502`; inline checks in `affine_jet`
  (~22 of 35 lines), `index_to_one_hot` (~12 of 22), `derivative_block_weight_to_taylor` (~8 of 14). About 145 of 330
  code lines.
- *Beyond shapes*:
  - **Two statements of the full-weight rule.** `jets._read_full_weight` (`:423`, loose: "each axis between them 1 or
    `r`'s size", because the metric cannot tell `W`, `K`, `C` apart) and `packing._check_against_z` (`packing.py:882`,
    strict: only `W` and `C` axes may be 1, "modes agree"). The design note calls `_check_against_z` "the one
    statement" (`04_DESIGN...md:241`); the metric's looser rule is a second one.
  - **The backend recognises the frontend's `PackedVectors` by its type name** to tailor messages ("its `.unpack()` is
    the ragged form", "its `.array` is the packed array"): `jets._is_packed_vectors:227`,
    `packing._ragged_refusal_end:184`, `_packed_refusal_end:195`, 16 sites in `backend/`, 46 backend lines mention the
    class in a message. The import graph forbids the backend importing the frontend, so it sniffs a string.
  - **Message routing**: `_flipped_held` (`jets.py:349`) passes a malformed `c` through unflipped so that the engine
    "refuses it in its words"; `PackedVectors.pack` and `LeastSquaresBatch.pack` rewrite backend messages by stripping
    a string prefix (`uniform_tucker_tensor_train.py:217-223`, `fitting.py:366-372`).
  - **The error-type taxonomy** (wrong container → `TypeError`, wrong shape → `ValueError`) was set layer-wide by the
    orchestrator, not Nick (`04_DESIGN...md:617`); it is why most readers check the container separately from the
    shape.
- *Options*: for the matcher arc, mostly. Independently of it: drop the backend's knowledge of `PackedVectors` (a
  `PackedVectors` passed to the backend fails like any other non-array object); drop message rewriting; let one rule
  for the full weight serve both.
- *What would be lost*: friendlier messages naming the exact fix.
- *Size*: ~60-100 code lines across jets/packing/data_preparation, many refusal tests.

### I-6. `packing.py`: 13 public names for about 12 lines of arithmetic

- *Category*: 3.
- *Where and callers* (library code / tests / examples+docs):

| Function | line | code | mathematics | lib | tests | ex+docs |
|---|---|---|---|---|---|---|
| `form_of` | 124 | 5 | `'ragged'` if tuple/list else `'packed'` | 0 code | 13 | 0 |
| `pack_vectors` | 216 | 36 | pad last axis to `N`, zero-fill jet axes to `F_in`, stack | 6 files | 152 (19) | 0 / 2 |
| `unpack_vectors` | 339 | 17 | `packed[i, ..., :N_i]` | 11 files | 52 (8) | 0 / 2 |
| `pack_index` | 434 | 9 | `stack(index)` | 5 files | 35 (8) | 0 / 6 |
| `unpack_index` | 471 | 8 | `tuple(index)` | 1 (frontend batch) | 11 (4) | 0 |
| `check_vectors` | 536 | 4 | widths and `W` of a ragged sample | ragged frontend, every call | 24 | 0 |
| `check_index` | 586 | 7 | count, dtype, one `W` | ragged frontend, every call | 10 | 0 |
| `check_probe_data`, `check_apply_data`, `check_entries_data` | 694, 740, 773 | 2, 2, 1 | `y` against `z`'s shape | 1 each (backend `batch.check`) | 13, 4, 6 | 0 |
| `check_probe_full_weight`, `check_apply_full_weight`, `check_entries_full_weight` | 805, 836, 857 | 2, 2, 1 | full weight against `z`'s shape | 1 each (`batch.check`) | 4, 5, 3 | 0 |

  Private: `_form:151`, `_given:163`, `_is_member:172`, `_ragged_refusal_end:184`, `_packed_refusal_end:195`,
  `_read_int:207`, `_read_sizes:306`, `_read_shape:319`, `_read_stack:330`, `_index_member:385`,
  `_require_index_members:405`, `_require_input_jets:499`, `_require_ragged_sample:622`, `_check_data:641`,
  `_check_against_z:882` (the engine and the oracle also call this one).
- *Why 79 validation-like lines*: the checkers are a public API of their own (because the widths exist only before
  packing); each packer re-checks its container, its integers, `N`, `len_P`; and every refusal is worded with its fix
  (the `_given` / `_*_refusal_end` family). The arithmetic is `pack_vectors:299-303` and `unpack_vectors:382`.
- *Distinct packed objects*: input jets (with `len_P` jet axes); the probe objects of the type of `z` (`z`, `y`, full
  weight, `r`, `c`, `Jp`); the entries index; the coordinate scales. *Pack/unpack pairs*: `pack_vectors`/`unpack_vectors`,
  `pack_index`/`unpack_index`, `PackedVectors.pack`/`.unpack`, frontend `LeastSquaresBatch.pack`/`.unpack`, and
  backend `pack_batch` (no unpack).
- *What each layer takes*:

| Layer | per-mode objects | entries index | block weight, apply/entries data |
|---|---|---|---|
| ragged backend | tuple/list of `d` arrays | tuple/list of `d` int arrays | one array |
| uniform backend | one bare array `(d,)+...+(N,)` | one int array `(d,)+W` | one array |
| ragged frontend | tuple/list | tuple/list | one array |
| uniform frontend | `PackedVectors` | one bare int array | one array |

- *A simpler rule*: "the uniform layer takes packed arrays; `pack(vectors, N)` and `unpack(array, mode_sizes)`
  convert; an index is `np.stack` / `tuple`". That is already the backend's rule; the extra surface is the six data
  checkers, `form_of`, the index pair, and the frontend class (I-7).
- *Options*: (a) fold the six data/full-weight checkers into `LeastSquaresBatch.check` (their only library caller),
  keeping `_check_against_z`; (b) drop `form_of` (a user's `isinstance(x, (tuple, list))`); (c) drop
  `pack_index`/`unpack_index` for `np.stack`/`tuple` (the frontend batch uses `unpack_index` once).
- *What would be lost*: a user checking data before making a batch would make the batch and call `check` (the batch
  needs no tensor). Nothing numerical.
- *Size*: −7 public names; ~25 code lines; ~400 docstring lines; `test_packing.py` classes `TestFormOf`,
  `TestCheckData`, `TestCheckFullWeight`, `TestPackIndex` (~400 lines) shrink or merge into batch tests.
- *Before/after*: examples unchanged (they call `batch.pack()` only).

### I-7. `PackedVectors` and the second `LeastSquaresBatch`

- *Category*: 1, 3, 2iii (the class was ruled by Nick 2026-11-24; the twin batch "after seeing both designs").
- *Where*: `uniform_tucker_tensor_train.py:58-303` (class), `:306-361` (`_given_where_packed`, `_real_slots`,
  `_require_packed`, 18 call sites); `fitting.py:134-490` (frontend batch, `_member_form`, `_unwrapped`, `_from_data`,
  `pack`, `unpack`, `take`, `data_metric`, `check`). `PackedVectors` appears 106 times in
  `uniform_tucker_tensor_train.py`, 56 in `fitting.py`, 16 in `uniform_manifold.py`, 22 in `jets.py`, 277 times in 19
  test files; 0 examples.
- *What it adds over `(array, mode_sizes)`*: the mode sizes travel with the array, statically, so (1) every uniform
  frontend method compares them with the tensor's `shape` and `N` (`_require_packed`), also under `jit`; (2)
  `unpack()` needs no argument; (3) `allclose`/`corewise_equal` over the real slots. Nothing else: no arithmetic.
- *What it costs*: a second batch class whose job is to hold `PackedVectors` members and convert to/from the
  backend batch (`.data`, `_from_data`), re-validation at each re-wrap, a `repr` and messages qualified by module
  because the two batch classes share a name, a refusal of the backend batch at every frontend entry, the backend's
  name-sniffing (I-5), a separate `allclose` implementation, and `test_packed_frontend.py` (1,115 lines).
- *The risk it closes*: a bare packed array built for other mode sizes at the same `N` is read with the tensor's
  sizes, silently (`04_DESIGN...md:464`). It can only arise if the user packs data of the wrong widths; a check on the
  ragged form before packing (`check_vectors`, which the ragged frontend already runs on every call) catches the same
  mistake.
- *Options*:
  - (a) Keep as is.
  - (b) The uniform frontend takes bare packed arrays (as the uniform backend does) and returns bare arrays;
    `ux.unpack(z)` (or `unpack_vectors(z, ux.shape)`) unpacks with the tensor's sizes; `batch.pack(shape, N)` checks
    the ragged widths against the given mode sizes and then packs. One `LeastSquaresBatch` class (the backend's),
    since its members are then plain arrays.
  - (c) Keep `PackedVectors` as the return of `ux.probe` only (a convenience to unpack), but accept bare arrays.
- *Before/after for a probe-derivative user*: the examples are unchanged under (b): they call `batch.pack()` and never
  see a `PackedVectors`. A user sampling a uniform tensor directly changes
  `z = ux.probe(PackedVectors.pack(ww, N=ux.N)); z.unpack()` to `z = ux.probe(pack_vectors(ww, N=ux.N));
  unpack_vectors(z, ux.shape)`.
- *What would be lost*: the automatic width check on the uniform frontend (G1); `unpack()` without an argument.
- *Size*: under (b), roughly −100 code lines in the class and helpers, −110 in the frontend batch, ~−900 docstring
  lines, most of `test_packed_frontend.py`.
- *Question for Nick*, at the level of the principle: **"Is a precondition the caller can check once on the ragged
  form (widths before packing) worth a wrapper type that re-checks it at every uniform call?"** The same question
  decides whether the uniform layer needs its own batch class. I would not decide this without him: it was his
  ruling, it closes a silent wrong answer, and it touches the public frontend.

### I-8. Masking padding that is don't-care

- *Category*: 2ii.
- *Where*:
  - `data_preparation.ut3_unscale_coordinates:893-1016`. The mathematics is `B_i ← B_i diag(s_i)`. The code checks
    four shapes against the Tucker supercore (`:981-997`), then masks the scales, the Tucker supercore **and the TT
    supercore** by selection (`:1007-1013`), then multiplies. The TT supercore is not changed by the mathematics; it is
    selected only so that its padding comes back zero.
  - `fitting.LeastSquaresBatch.data_metric:459-461`: after the backend metric, the output's padding is set to zero
    with `_real_slots` ("the padding is masked with the mode sizes, which the backend metric does not have").
- *Why it may be more than is needed*: the padding of an output is don't-care. Nothing downstream reads it except a
  reduction, and the reductions that matter (the oracle's sums, the engine's) mask their own inputs.
- *Options*: `ut3_unscale_coordinates` becomes the shape read plus
  `tucker * scales.reshape((d,) + (1,)*(B.ndim-2) + (N,))`, returning `tt_supercore` as given (≈4 lines);
  `data_metric` drops the two masking lines.
- *What would be lost*: outputs whose padding is exactly zero. A test asserting zero padding would need changing.
  Caveat: the sums in the oracle's `_y_metric_y_terms` (`backend/optimization/fitting.py:488`) **do** need their
  selection (they sum over the padding); leave those.
- *Size*: ~25 code lines in `ut3_unscale_coordinates`, 2 in the batch, plus `_selected` (`data_preparation.py:1019`).
- *Confidence*: medium-high; I did not check every test that inspects these outputs' padding.

### I-9. `data_preparation`: eleven user one-liners, none used in an example

- *Category*: 3.
- *Where and callers*:

| Function | line | code | mathematics | lib | tests | ex | docs |
|---|---|---|---|---|---|---|---|
| `_scaled` | 122 | 3 | last axis × (or ÷) scale | internal | 0 | 0 | 0 |
| `_block_norms_F` | 135 | 3 | `sqrt(Σ y²)` per slot | internal | 0 | 0 | 0 |
| `probe_data_block_norms` | 145 | 4 | `(d,)+F` norms | re-export | 16 (6) | 0 | 0 |
| `apply_data_block_norms` | 209 | 5 | `F` norms | re-export | 15 (6) | 0 | 0 |
| `entries_data_block_norms` | 263 | 3 | `‖y‖` | re-export | 10 (5) | 0 | 0 |
| `equalizing_weight` | 307 | 8 | `1 / max(x, floor·max x)` | re-export | 16 (5) | 0 | 0 |
| `_slot_factors` | 366 | 6 | `ℓ^k` table | internal | 0 | 0 | 0 |
| `_scale_jet` | 380 | 4 | slot `k` × `ℓ^k` | internal | 0 | 0 | 0 |
| `_read_lengths` | 391 | 6 | checks | internal | 0 | 0 | 0 |
| `_read_direction_order` | 406 | 5 | checks | internal | 0 | 0 | 0 |
| `probe_rescale_direction` | 417 | 9 | sample and `y` slot `k` × `ℓ^k` | re-export | 22 (5) | 0 | 1 |
| `apply_rescale_direction` | 514 | 9 | same, `y` one array | re-export | 20 (5) | 0 | 1 |
| `probe_rescale_coordinates` | 608 | 10 | `w_i ⊙ s_i`, `y_i ⊘ s_i` | frontend wrapper | 74 (5) | 0 | 0 |
| `apply_rescale_coordinates` | 716 | 10 | `w_i ⊙ s_i`; **`y` returned unchanged** | frontend wrapper | 46 (5) | 0 | 0 |
| `t3_unscale_coordinates` | 803 | 9 | `B_i diag(s_i)` | `TuckerTensorTrain.unscale_coordinates` | 35 (6) | 0 | 0 |
| `ut3_unscale_coordinates` | 893 | 41 | same, uniform (I-8) | `UniformTuckerTensorTrain.unscale_coordinates` | 35 (6) | 0 | 0 |
| `_selected` | 1019 | 3 | `where(mask, x, 0)` | internal | 0 | 0 | 0 |
| `check_coordinate_scales` | 1029 | 14 | checks only | frontend wrappers | 18 (4) | 0 | 0 |

- *What a user calls*: all eleven public names, through `t3toolbox.fitting`; *what the library calls*: none, except the
  frontend's `rescale_coordinates` wrappers and `unscale_coordinates` methods. **One-liners** (after their checks):
  the three block norms, `equalizing_weight`, both `rescale_direction`, both `rescale_coordinates`,
  `t3_unscale_coordinates`. `apply_rescale_coordinates` takes `y` only to return it.
- *Two layers of validation*: `fitting.probe_rescale_coordinates` (`fitting.py:505`, 10 code lines, all checks) wraps
  the backend function of the same name (10 code lines, ~8 checks) for a two-line multiply; the frontend exists
  because the backend does not check the scales' widths (`fitting.py:523-533`).
- *What is not a one-liner in spirit*: the probe kind's `y ⊘ s` (the data live in the dual coordinates) and the
  `ℓ^k` on the data are gotchas worth a function or a worked recipe; the block norms and equalizing weight are not.
- *Options*: (a) keep `rescale_coordinates` (kind-free) with `unscale_coordinates` as the pair a user needs, and
  `rescale_direction` (kind-free); move block norms and the equalizing weight to a how-do-I recipe
  (`1 / np.maximum(n, 1e-6 * n.max())`); (b) keep all, but one checked layer (put the width check in the backend
  function and delete the frontend wrapper); (c) move all of it to a how-do-I page.
- *Before/after for a probe-derivative user*: unchanged; neither example calls these. (The uniform example computes
  its own per-order RMS weight, `order_rms`, rather than `probe_data_block_norms` + `equalizing_weight`, which is
  itself evidence of how the helpers are used.)
- *Size*: options (a)+(b): −6 public names, ~50 code lines, ~600 docstring lines, part of
  `test_data_preparation.py` (1,043 lines).

### I-10. Kind-split pairs whose computation is the same map

- *Category*: 3, 4.
- *Where*: `probe_`/`apply_` × {`derivatives_to_taylor`, `taylor_to_derivatives`, `prepare_..._derivative_data`,
  `data_metric`, `data_block_norms`, `rescale_direction`, `rescale_coordinates`, `flip_jet_axes`, `jet_to_dual_jet`,
  `dual_jet_to_jet`}, plus `entries_data_metric`, `entries_data_block_norms`: 22 public functions where the probe
  version is "the apply version mapped over a tuple of modes". The dev record: "16 kind-switched helpers became 28
  functions" (`04_DESIGN...md:573`), from G3's extended criterion.
- *Option*: one function each, form-parametric (a tuple or list maps over modes; one array is acted on directly).
  With I-1, I-2, I-3 and I-9 applied, what remains kind-split is small.
- *What would be lost*: the refusal of a probe tuple where apply data are due by the function's name (a tuple would
  be read as probe, which is what it is).
- *Question for Nick*: the same as I-3 (which G3 criterion holds).

### I-11. Refusals of inputs that worked (history)

- *Category*: 2iii.
- *Where*: `packing._require_ragged_sample:622` refuses a packed apply sample in the data checkers although "only `W`
  is read off it, but the checkers take one form" (its own message, `packing.py:635-636`); the rescalings refuse data
  at another jet shape; a list member of a sample, a generator store, a number member on the oracle's sums
  (`04_DESIGN...md:626-629`, `09_DECISIONS.md:661`). On the ragged layer the entries index must be a tuple:
  `x.entries(np.array([9, 4, 7]))`, the released form, is refused (`04_DESIGN...md:456-460`).
- *Why it may be more than is needed*: each refusal was justified by "structural problems always error" or "the
  container is the form", applied to inputs that gave right answers. Each costs a test and a message.
- *Option*: for each, accept what is unambiguous. The index case was Nick's own call against an axis-order
  coincidence; the others were the orchestrator's.
- *Confidence*: medium; I read the cited code for `_require_ragged_sample` only.

### I-12. Nomenclature added in this area

- *Category*: 4.
- Terms a reader of these modules meets: jet, input jet, jet shape, box `F`, slot, jet axes, flip/flipped, dual jet,
  data metric, `Y`, `Y*`, `X*`, contragredient, block, block weight, full weight, minibatch scale, of the type of `z`,
  data-space object, per-mode object, form (ragged/packed), edge, mode sizes, padding, junk, mask-holder, raw
  primitive, kind, `RaggedOrPacked`.
- A user fitting from probe derivatives needs: jet, input jet, jet shape, Taylor coefficient vs derivative, block
  weight, full weight, packed. With I-1 the dual jet and the flip leave the public vocabulary; with I-3 and I-10 "kind"
  matters only to the batch; "data metric" could be "the weight applied to a residual" in user text, with `Y`/`Y*`
  kept for the contributor pages (the `c` vs `residual` typing of the transposes did fix a real bug and is worth its
  words, see §4).

### I-13. The reference is not fully independent of the library

- *Category*: other.
- *Where*: `sampling_definitions.py:199-201` imports `probing`, `apply`, `entries`; `_dense_sample:662` and `_z:674` call
  `probing.dense_probe`, `apply.dense_apply`, `entries.dense_entries`. So `z`, `Jp`, `g`, `JtJp`, `Kp`, `f`,
  `r_block_sumsq` go through library code. Its docstring acknowledges this ("it uses nothing of the library but the
  `dense_*` functions", `:263-264`).
- *Why it matters*: CLAUDE.md says the reference "shares no code with what it tests". A mistake in `dense_probe`'s jet
  handling would be shared. The dense functions are themselves short `einsum`s over the input jets; the reference
  already builds every subnetwork with its own `_tensor`/`_subnetwork`, so it could sample the dense tensor itself.
- *Size*: ~10 lines to inline. Not a simplification; a note for the independence aim. Not proposing a merge.

### I-14. The oracle's own weighted sums of the data

- *Category*: 1 (adjacent lane).
- *Where*: `backend/optimization/fitting.py:421-492` `_y_metric_y_terms` (40 code lines) and `_check_data_space:495`.
- *What is there*: `<y, M y>` per block and per stack element, computed outside the engine, with the batch's checks
  repeated against shapes read off the frame and a selection on the uniform layer. The engine has the same weighted sum
  (`sampling_steps._weighted_sum:908`, `r_block_sumsq_step:1061`).
- *Option*: ask the engine for these sums (it already computes `f` and `r_block_sumsq` from `r`; `y` is `r` at `z = 0`).
  Not checked whether that would cost a sweep. Another lane owns the oracle.

---

## 4. What is right and should stay

- **`jet_contract` as the one implementation of jet arithmetic.** `jets.py` implements none; the reference has an
  independent route (FFT at roots of unity, `sampling_definitions.py:336-377`), which is the right kind of
  independence: exact, digit-stable, and sharing nothing with `jet_contract`.
- **Taylor coefficients as the one internal convention.** Derivatives exist only at the user boundary. Good; the
  simplification is in the number of boundary functions (I-2), not the convention.
- **`_metric` as the one place the weights are applied** (`jets.py:1027`), called by the engine, the oracle and the
  metrics. The formula `γ b² f² r` with a left-aligned block weight is simple and covers every kind (which is what
  makes I-3 possible).
- **The transposes take `c ∈ Y`, with no weight inside** (M arc). It fixed a real silent wrong answer (a weighted user
  following the docstrings got the unweighted gradient) and puts the weight beside the transpose, where the objective
  is. This typing earns its words.
- **Two weights (block, full).** Mathematically one diagonal weight `ω = b ⊗ f`; the split matches the block structure
  of the measurement space and keeps the common case (a weight per mode and slot) tiny and free of size-1 broadcasting
  questions. After four reversals (`09_DECISIONS.md:674`) this design is the first that stopped generating edge cases.
  I would keep it.
- **`pack_vectors`/`unpack_vectors` themselves**: one packer for every per-mode object, one unpacker; the jet-axis
  zero-fill for input jets of differing sizes is a real need.
- **`check_vectors` / `check_index`**: the ragged frontend calls them on every sampling call; they catch wrong widths
  where widths still exist.
- **`affine_jet`**: 25 example references in 6 files; a user would otherwise hand-build the slot layout of
  `w + Σ s_j p_j` (including zero cross terms), which is error-prone for `m ≥ 2`. Its validation (~22 lines) is
  heavy but the function earns its place.
- **`index_to_one_hot`**: the engine's entries path uses it (`sampling_steps.py:799`).
- **The reference's machinery** (`_Setting`, `_subnetwork`, `_frame_form`/`_raw_form`/`_seeded`, `_jacobian_transpose`,
  `_Kp_by_finite_differences` with an exact stencil). Each public definition is 2-8 lines on top of it. The size of the
  module (3,529 lines) is 1,782 docstring lines and a uniform 15-line signature for each of 38 public functions
  (~550 lines); the code (475) is proportionate. All 38 public names are used by tests: 36 are the engine's variable
  names, compared generically with `getattr(sdef, name)` (`tests/test_sampling_variables.py:92` and five other files);
  `JtJp` and `JtJp_seed` are called directly. The *number* of definitions mirrors the engine's variable table (4
  letters × bases × grades); if that number is too large, it is the engine's lane, not the reference's.

---

## 5. Themes

1. **Public functions left behind when the engine moved.** The dual-jet converters and flips were the engine's entry
   in the M arc; the engine now does that work itself, and six public functions remain with tests as their only
   callers (I-1). *Principle*: an internal representation has no public converters; delete public functions whose only
   callers are their own tests.
2. **One mathematical operation, many names.** Multiply by `k!` (7 names), by `ℓ^k` (2), by `s_i` (2 + 2 unscale),
   the metric (3), block norms (3). The split comes from G3's *extended* criterion (the check depends on the kind),
   which Nick accepted only tentatively. *Principle*: split by kind only when the computation differs; a function that
   maps over a tuple of modes or acts on one array is one function.
3. **A table vs a transformation per object.** Where the mathematics is "scale slot `k` by a table", shipping the table
   and letting the user write one line is often smaller and clearer than a function per object kind (I-2, I-9).
4. **The checks outweigh the arithmetic about ten to one** in `packing.py` and about two to one in `jets.py`, and some
   of them do work beyond shapes: wording messages for a frontend class the backend may not import, rewriting
   backend messages by string prefix, passing malformed input through so a later layer can word the refusal (I-5).
   *Principle*: a refusal names what is wrong; it does not need to know which layer's class the caller holds.
5. **Carrying a check across layers with a type.** `PackedVectors` exists so a check that belongs before packing can be
   repeated after it; it brought a second batch class with it (I-7). Whether that is worth it is Nick's call.
6. **Junk-in-clean-out survivals** where only an output's padding is made clean (I-8). Reductions over padding need
   masking; outputs do not.
7. **Bitwise reproduction of the code a slice replaced** (I-4), against Nick's stated "we do not require bitwise
   identical results".

---

## 6. Not determined

- Whether `_lowest_precision_dtype`'s result dtype is relied on by a jitted path (a change of dtype changes the compile
  key). Would need a run of `tests/test_dispatch.py` after the change.
- Which tests inspect the padding of `ut3_unscale_coordinates`' output or of `batch.data_metric`'s packed output
  (I-8). A grep for `_real_slots` / zero-padding asserts in `test_data_preparation.py` and `test_packed_frontend.py`.
- Whether the oracle's `<y, M y>` could come from the engine without an extra sweep (I-14).
- Whether any user outside this repo (T3Polynomial port, P18) uses the data checkers or the dual-jet converters. I
  searched only this repository.
- Stale docs noticed and left alone: `docs/entries_apply_probe.md:312, 336, 377` and `docs/batching_and_stacking.md:86,
  158, 438-453` still describe a `sum_over_probes` flag (the code has `sum_over_samples`) and separate
  `{probe,apply,entries}_derivatives` methods (the code takes `order` on the plain methods).

---

## Appendix: the 40 functions of `jets.py`

Callers: library code (not docstrings or re-exports) / tests (refs, files) / examples (refs, files) + docs refs.

| Function | Line | Code | The mathematical function | Lib | Tests | Ex / docs |
|---|---|---|---|---|---|---|
| `_lowest_precision_dtype` | 212 | 5 | min-precision float dtype of the inputs | jets ×5, data_prep, sampling_variables | 0 | 0 |
| `_is_packed_vectors` | 227 | 1 | is it the frontend class (by name) | jets ×9, data_prep | 0 | 0 |
| `_require_ragged` | 235 | 5 | check: tuple/list of ≥1 | jets, data_prep, frontend fitting | 0 | 0 |
| `_require_sample_members` | 250 | 7 | check: each member an array with an axis | data_prep, frontend fitting | 0 | 0 |
| `_require_probe_data` | 265 | 3 | check: ragged, each leads with `F` | jets, data_prep | 0 | 0 |
| `_require_one_array` | 278 | 5 | check: not a tuple/list/PackedVectors | jets, data_prep | 0 | 0 |
| `_require_same_count` | 294 | 5 | check: equal lengths | data_prep, frontend fitting | 0 | 0 |
| `_factorials` | 309 | 5 | `K[k] = Π k_j!` on `F` | jets | 2 (1) | 0 |
| `_taylor_block_weight` | 321 | 8 | `b · K` (copy, dtype) | jets | 0 | 0 |
| `_flipped` | 341 | 1 | reverse the jet axes | jets | 0 | 0 |
| `_flipped_held` | 349 | 9 | reverse the jet axes of a transpose's `c` if well formed | 12 sites (probing, apply, ut3_, utv_sampling) | 0 | 0 |
| `_read_scale` | 373 | 3 | check: `γ` is a scalar | jets | 0 | 0 |
| `_read_block_weight` | 383 | 11 | check: block weight shape exact | jets, backend fitting ×2, sampling_variables | 0 | 0 |
| `_read_jet_axes` | 405 | 5 | check: leads with `F` | jets, data_prep | 0 | 0 |
| `_read_full_weight` | 423 | 11 | check: full weight loose rule | jets | 0 | 0 |
| `_probe_pairs` | 446 | 38 | check probe `r`, weights; pair mode `i` with `b[i]`, `f[i]` | jets | 0 | 0 |
| `_apply_pair` | 502 | 9 | check apply/entries `r`, weights | jets | 0 | 0 |
| `_flipped_back` | 525 | 12 | `flip(dual) / (b² f²)` | jets | 0 | 0 |
| `_prepare_derivative_data` | 548 | 27 | `(y/K, b·K or K, val/K)` | jets | 0 | 0 |
| `probe_flip_jet_axes` | 597 | 9 | reverse jet axes, probe | 0 code | 10 (2) | 0 |
| `apply_flip_jet_axes` | 652 | 3 | reverse jet axes, apply | 0 code | 8 (1) | 0 |
| `probe_jet_to_dual_jet` | 696 | 4 | `flip(b² f² r)` per mode | 0 | 30 (5) | 0 |
| `apply_jet_to_dual_jet` | 805 | 3 | `flip(b² f² r)` | 0 | 25 (5) | 0 |
| `probe_dual_jet_to_jet` | 889 | 4 | inverse, per mode | 0 | 16 (4) | 0 |
| `apply_dual_jet_to_jet` | 962 | 3 | inverse | 0 | 17 (4) | 0 |
| `_metric` | 1027 | 16 | `γ b² f² r`, block left-aligned, dtype rule | engine ×3, oracle ×3, jets | 2 (2) | 0 |
| `probe_data_metric` | 1067 | 5 | `M r`, probe, ragged or packed | backend batch; re-export | 69 (6) | 0 |
| `apply_data_metric` | 1159 | 4 | `M r`, apply | backend batch; re-export | 41 (6) | 0 |
| `entries_data_metric` | 1218 | 4 | `M r`, entries (= apply at `()`) | backend batch; re-export | 27 (4) | 0 |
| `_factorial_scaled` | 1249 | 6 | `jet ÷ K` or `jet × K` on leading axes | jets | 0 | 0 |
| `probe_derivatives_to_taylor` | 1266 | 4 | `y_i ÷ K` | re-export | 14 (4) | 0 |
| `apply_derivatives_to_taylor` | 1346 | 5 | `y ÷ K` | re-export | 15 (4) | 2 (2) |
| `probe_taylor_to_derivatives` | 1418 | 4 | `y_i × K` | re-export | 20 (8) | 12 (3) / 3 |
| `apply_taylor_to_derivatives` | 1480 | 5 | `y × K` | re-export | 20 (7) | 16 (3) / 2 |
| `derivative_block_weight_to_taylor` | 1531 | 14 | `b × K` on trailing axes | re-export | 21 (4) | 0 |
| `prepare_probe_derivative_data` | 1584 | 1 | forwards to `_prepare_derivative_data` | re-export | 38 (7) | 8 (3) / 5 |
| `prepare_apply_derivative_data` | 1681 | 1 | forwards | re-export | 25 (5) | 4 (1) / 2 |
| `_affine_jet_of_one_array` | 1753 | 8 | slots of `w + Σ s_j p_j` for one array | jets | 0 | 0 |
| `affine_jet` | 1769 | 35 | input jet of `w + Σ s_j p_j`, ragged or packed | 0 code; re-exports (fitting, top level) | 139 (22) | 25 (6) / 8 |
| `index_to_one_hot` | 1884 | 22 | `e_index` per mode | engine (`sampling_steps.py:799`); re-exports | 41 (13) | 0 |
