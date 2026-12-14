# Lane G: the backend's base utilities (`t3toolbox/backend/base/`)

Surveyor's scope: `common.py`, `linalg.py`, `corewise.py`, `contractions.py`. Read in full. Nothing in the repo
was modified. Counts come from `grep` over `t3toolbox/`, `tests/`, `examples/`+`docs/` (word match, the defining
module excluded); "code" is the non-blank, non-comment body lines from `functions.csv`.

**How to read the call-site counts.** Unless marked *calls*, a count is the number of matching **lines**, which
includes prose mentions in docstrings and docs. Where it mattered I re-counted actual calls (marked *calls*), and
for `corewise` I split library code from library doctests.

---

## 1. Map

| Module | What it is, in terms of the mathematics | Size (code / doc lines) |
|---|---|---|
| `common.py` | No mathematics. Plumbing: (a) "numpy or jax?" inferred from the input arrays, and `get_backend` which hands back the array module plus a `map` and a `scan`; (b) the machinery that lets objects ride through `jax.jit` as static structure (`ValueHashedMasks`, `ValueHashedFields`, `partition_static`, `_rebuilt`, `require_concrete_masks`); (c) small mask helpers (`prefix_mask`, `_supercore_real_slots`, `_select_real_slots`); (d) odds and ends (`.npz` save/load, `randn`, `ExplicitEquality`, `xcat`/`xappend`/`xprepend`, `xwhile`). | 231 / 132 |
| `linalg.py` | Dense linear algebra on (stacks of) matrices: truncated SVD with the TT-SVD tail rule; SVD of the three unfoldings of a 3-tensor (`left/right/up_svd`) and the "orthogonalize one core, push the remainder into its neighbour" steps (`*_svd_pair`); the **pad-safe SVD** (SVD of a zero-padded matrix whose null directions are kept on the real rows); the clipped/damped reciprocal of a spectrum and the damped pseudo-inverse; **pinned completions** (extend a fixed orthonormal block by more orthonormal columns), plain and padded. | 228 / 581 |
| `corewise.py` | The library's raw core tuples treated as a Euclidean vector space ("coordinates", not tensors): add, sub, scale, map, dot, norm, sum, equality, over nested tuples of arrays, with "stack" variants that keep leading batch axes and optional masks that make padding not count. | 113 / 188 |
| `contractions.py` | Two interpreters. `contract`: an einsum where an uppercase letter is a block of zero or more axes (`W`, `K`, `C`). `jet_contract`: the same, with a block `P` of jet axes that multiply as truncated polynomials (Taylor coefficients). | 379 / 201 |

**Who calls whom inside `base/`.** `linalg` and `corewise` import `common` (for dispatch). `linalg` imports
`contractions` (two calls, in `pinned_leading_columns`). `contractions` imports `common` (dispatch and `xscan`).
Nothing in `base` imports the algebra folders; two functions in `common` (`_supercore_real_slots`,
`_select_real_slots`) take an algebra function (`ut3_apply_masks`, ...) as a *parameter* to get around that.

**Who uses `base/` from outside.** Everything. The dispatch pair (`tree_contains_jax`/`is_jax_ndarray` then
`get_backend`) occurs at ~290 sites in 49 files. `contract` is called on 113 lines in 10 library files (the
others still use plain `einsum`, e.g. 43 lines in `tucker_tensor_train.py`, 27 in `t3_linalg.py`).
`jet_contract` is called only from `backend/sampling/sampling_steps.py`.

---

## 2. Call stacks

**(a) `contract('Cia,Cib->Cab', P, A)`** (from `linalg.pinned_leading_columns`, `linalg.py:997`)

| Step | Where | What the layer adds |
|---|---|---|
| `contract` | `contractions.py:368` | parse `len_X=` kwargs (none here); `ndims` tuple; call the cached expander; dispatch |
| `_expanded_subscripts` (lru-cached on string, ndims, lens) | `contractions.py:324` | on a miss: parse, solve group sizes, pick fresh letters, build `'zia,zib->zab'`-style string. On a hit: one dict lookup |
| ↳ `_parse_grouped_subscripts` | `:145` | syntax checks |
| ↳ `_solve_group_lengths` → `_co_travel_runs` | `:207`, `:177` | exact rational row-reduction for the block sizes |
| `tree_contains_jax` → `get_backend(True, use_jax)` | `common.py:447`, `:325` | pick `np`/`jnp` (the `True` and the returned map/scan are unused here) |
| `xnp.einsum(expanded, ...)`; for ≥3 operands on numpy with `optimize=_pairwise_path(...)` (cached) | `contractions.py:431-435`, `:88` | the work |

Depth on a cache hit: 3 Python frames to `einsum`. Nothing only forwards. Fine.

**(b) Ragged orthogonalization of one TT core** (`TuckerTensorTrain.left_svd_tt_core`)

| Step | Where | Adds |
|---|---|---|
| `TuckerTensorTrain.left_svd_tt_core` | `tucker_tensor_train.py:2968` | unwrap/rewrap |
| `t3_left_svd_tt_core` | `t3_orthogonalization.py:~215-252` | choose core `ii`; last core vs. middle core |
| `linalg.left_svd_pair` | `linalg.py:358` | `left_svd`, then one einsum pushing `S Vᵀ` into the neighbour |
| `linalg.left_svd` | `linalg.py:236` | reshape the left unfolding, reshape back |
| `linalg.truncated_svd` | `linalg.py:89` | `svd`, then the rank rule |
| `xnp.linalg.svd` | | the work |

Four library frames, each adding one real thing. `right_svd_pair` (`:404`) adds a fifth that **only forwards**
(swap axes, call `left_svd_pair`, swap back); `right_svd` and `up_svd` likewise swap axes and call `left_svd`.
That is the matricization written as axis swaps, not indirection without content.

**(c) Uniform orthogonalization step with padding** (`ut3_orthogonalization.py:148`)

`ut3_…_svd` (`ut3_orthogonalization.py:~130`) → `linalg.pad_safe_svd` (`linalg.py:566`) → `_haar_sketch` (cached,
`:553`), one `qr`, one small `svd`, one `qr`. Then the caller multiplies `U` by `out_mask` anyway
(`ut3_orthogonalization.py:150`; `ut3_svd.py:265-267`, `:275-277`). Two frames; dense.

**(d) Norm of a stack of tangents** (`T3Tangent.corewise_norm`, `manifold.py:495`)

`corewise_stack_norm` (`corewise.py:349`) → `corewise_stack_dot` (`:226`) recursing once per tuple level
(2 levels: the two families, then the cores) → `_mask_children`, `_selected` → `xnp.sum`. At **every**
recursion level `tree_contains_jax` re-walks the whole subtree and `get_backend` is called again
(`corewise.py:252-253`), which is harmless in cost but shows the dispatch pattern being applied
mechanically rather than once.

**(e) `jet_contract` product step** (from `sampling_steps.py:102`)

`jet_contract` (`contractions.py:740`: ~20 lines of checks, `_read_order`, `_read_jet_string` cached) →
`_jet_roles` (cached, `:603`: decide ride/product/readout, carrier, partners) → for each multi-index of the
looped partners: `contract` (path (a)), or `_jet_scan` (`:716`) → `xscan(_jet_scan_body(...))` (`:682`, cached
body) → `contract` per step. Depth 4–6 frames to `einsum`; each stage has a job.

---

## 3. Findings

### Summary

| id | cat. | One line | Rough size | Conf. |
|---|---|---|---|---|
| G1 | 1 | `get_backend` returns `(xnp, xmap, xscan)` but ~266 of ~286 call sites want only `xnp`, and most are a two-line `use_jax = …; xnp,_,_ = get_backend(flag, use_jax)` | ~100–290 lines across 49 files; a concept (`is_uniform` flag) at 266 sites | high |
| G2 | 1, 4 | Two value-hashing mixins (`ValueHashedMasks`, `ValueHashedFields`) do one job; with the mask holders as fields, the geometries could be plain frozen dataclasses | ~30 lines, one concept | medium |
| G3 | 1, 2ii | The "host masks are static structure" design is what requires value hashing, read-only copies (3 places), `require_concrete_masks` (32 refs), `partition_static`'s bool-array rule, `StaticSkeleton` | ~100 lines in `base`, plus guards elsewhere | medium (judgement) |
| G4 | 1 | `contract`'s group-size solver: exact rational row-reduction + co-travel runs (~110 code lines); a 20-line propagation gives the same verdict on all 118 library strings, and no library `contract` call passes `len_X=` | ~85 lines | medium-high |
| G5 | dead | `_grouped_einsum` (dead; its logic is copied into `contract`), `items_are_uniform` (0 uses anywhere), plus stale comments describing them | ~20 code + ~25 comment lines | high |
| G6 | 1, 3 | `corewise.py`: add/sub/scale/neg/zeros_like/logical_not/sum are each `corewise_map(op)`; `dot`/`norm` are `stack_dot`/`stack_norm` with `n_stack=0`; `err`, `relerr`, `logical_not`, `sum`, `dot` have no library-code caller | ~45 code lines, ~120 doc lines; 7 public names | high |
| G7 | 2ii | `mask=` on corewise dot/norm/equal + `_supercore_real_slots`/`_select_real_slots` in `common`: masked comparison of uniform objects. This *is* what "padding is don't-care" implies; it is not overhead | keep; ~30 lines | high |
| G8 | 2i | `pad_safe_svd`: the real need is a correctness property of the real block (no lost directions). A few lines exist only for "bitwise zero" claims | 2–4 lines | medium |
| G9 | 2ii | `pad_safe_pinned_completion`: masked at entry (needed), final multiply by `sm` zeroes unselected columns (padding cosmetics) | 1–2 lines | medium |
| G10 | docs/other | Stale rank-rule comment on 14 signature lines of `left/right/up_svd` and the `*_svd_pair` family: says per-singular-value cut, code is the tail-Frobenius rule | 14 lines | high |
| G11 | 1 | `xcat`/`xappend`/`xprepend` (47 lines incl. type checks) serve 3 call sites in 2 files; the array branch is reached from one site at most | ~35 lines | medium |
| G12 | 1 | `xmap` = `jax_map`, a weak-ref cache of scan adapters (~25 lines) to stop `lax.map` recompiling; 9 `xmap(` calls in the library | ~25 lines | medium |
| G13 | 3 | `linalg` pair functions: `right_svd_pair` only forwards; `up_svd`, `down_svd_pair`, `pinned_leading_columns`, `filtered_reciprocal` have one external caller each | small | medium |
| G14 | 2iii | History in code comments: `contractions.py:19-22`, `:60-62`, `:66-84` (the 104 named functions; `trs_*_to_tWCi` names that no longer exist); `filtered_reciprocal` "bit for bit what it always computed" (`linalg.py:742`, also `sharing.py:660`) | ~30 comment lines | high |
| G15 | 1 | Private names imported across modules: `contractions._read_order` (3 sites, 2 files), `common._supercore_real_slots`/`_select_real_slots` (16 sites, 6 files), `common._rebuilt` (2) | naming only | high |
| G16 | other | `_rebuilt` recognises jax's placeholder leaves by type *name* (`'PytreeLeaf'`, module starts with `'jax'`) | 7 lines | medium |

### G1. `get_backend`: a triple where one value is wanted (cat. 1)

- **Where.** `common.py:325-348`. Call sites: `xnp, _, _ = get_backend(` on 266 lines; `xnp, xmap, _` 5; `xnp, xmap, xscan` 7;
  `xnp, _, xscan` 8 (grep over `t3toolbox/`). First argument: `False` 197 times, `True` 97, a variable 13. The
  preceding `use_jax = tree_contains_jax(...)` or `= is_jax_ndarray(...)` line occurs 106 times; the other ~185
  sites inline the inference into the call.
- **What is there.** "numpy or jax" is inferred bottom-up: `tree_contains_jax(T)` (`common.py:447`) walks nested
  sequences and returns `True` if any leaf is a `jnp.ndarray` (a jit tracer counts, so this works under `jit`).
  Then `get_backend(is_uniform, use_jax)` returns `xnp ∈ {np, jnp}` and a `(map, scan)` pair chosen by
  `is_uniform` (ragged Python loops; numpy loops that stack; or `lax.map`/`lax.scan`). The `is_uniform` flag
  affects only the map/scan, which 266 sites discard. The jax-absent warning in `get_backend`
  (`:340-342`) can fire only when `use_jax=True` was *requested* (a constructor's flag); an inferred `True`
  implies jax is installed.
- **Why it may be more than needed.** Each site carries a flag that means nothing to it, and two lines to say
  "the array module of these inputs". A reader has to learn `get_backend`'s triple and the `is_uniform` flag to
  read a function that only wants `xnp.einsum`.
- **Options.**
  1. Add `xnp_of(*arrays) -> np | jnp` (`return jnp if tree_contains_jax(arrays) else np`) and use it at the
     ~266 xnp-only sites: `xnp = xnp_of(A, B)`. Keep `get_backend` for the ~20 sites that want map/scan.
  2. Same, and also replace `get_backend` at the 20 map/scan sites with explicit `xscan_of(use_jax, is_uniform)`.
  3. Leave it; it is uniform and greppable.
- **Lost / risk.** Nothing functional. A wide mechanical edit (49 files), so it collides with any other branch;
  scripted edits have broken aligned comments before (memory note), so it wants a diff read.
- **Size.** ~100 lines (the `use_jax =` lines where `use_jax` is not reused) to ~290 lines touched; no test
  code tied to it except `tests/test_dispatch.py`'s 11 `get_backend` lines.
- **Question for Nick.** None needed at the principle level; it is "one call says one thing".

### G2. Two value-hashing mixins for one job (cat. 1, 4)

**The mechanism in plain words.** `jax.jit` compiles a function once per *static structure* of its inputs and
keeps the compiled program in a dictionary. For our classes registered as pytrees, jax splits an object into
*children* (the arrays it traces) and *aux data* (everything else: shapes, masks, parameters), and the aux data
is part of the dictionary key, compared with Python's `hash` and `==`. The rank masks are boolean numpy arrays
that sit in the aux data (the code reads sizes like `int(mask.sum())` from them, which needs concrete values).
Numpy arrays have no hash, and a dataclass with `eq=False` compares by identity, so a mask holder rebuilt with
the same contents each optimizer iteration would be a new key and jax would recompile every iteration. The fix
is to hash and compare the holder by *content*: `(shape, dtype, raw bytes)` of each mask.

- **Where.**
  - `ValueHashedMasks` (`common.py:599-632`, 9 code lines): hash/eq from `self.data`'s arrays. Subclasses:
    `UT3Masks` (`uniform_tucker_tensor_train.py:398`), `UT3FrameMasks`, `UT3VariationsMasks`
    (`uniform_frame_variations_format.py:49`, `:547`).
  - `ValueHashedFields` (`common.py:635-712`, ~30 code lines): hash/eq from *all* dataclass fields, with any
    numpy array replaced by `(shape, dtype, bytes)`, recursively through tuples; plus
    `require_parameters_are_fields` (`:671-694`), which raises if an instance carries a non-field attribute.
    Subclasses: `ManifoldGeometryOps`, `CorewiseGeometryOps`, `UniformManifoldGeometryOps`,
    `UniformCorewiseGeometryOps` (`backend/optimization/geometry.py:290, 546, 779, 1132`), `LeastSquaresOracle`
    (`backend/optimization/fitting.py:567`), `StaticSkeleton` (`common.py:716`).
- **Why it may be more than needed.** The mask holders are frozen dataclasses whose fields *are* the masks
  (`uniform_tucker_tensor_train.py:406-407`), so `ValueHashedFields` alone covers them; `ValueHashedMasks` is
  the special case. Separately, a plain `@dataclass(frozen=True)` (default `eq=True`) already hashes and
  compares by its fields when every field is hashable. Of the six `ValueHashedFields` subclasses, three have
  only hashable fields: the two ragged geometries (`groups`, a tuple of int tuples) and `LeastSquaresOracle`
  (no fields). The two uniform geometries hold `masks`/`var_masks` as *tuples of raw numpy arrays*
  (`geometry.py` fields at `:795-797`, `:1142-1143`); if those fields held the existing value-hashed mask
  holders (`UT3Masks`, `UT3VariationsMasks`) instead, they too would be plain frozen dataclasses.
- **Options.**
  1. One mixin: delete `ValueHashedMasks`, make the three mask holders `ValueHashedFields`. Saves ~10 lines and
     one name; behaviour identical.
  2. (1), and make the geometries and the oracle plain `@dataclass(frozen=True)`, with mask fields holding mask
     holders. `ValueHashedFields` then serves only the mask holders and `StaticSkeleton`. The
     `require_parameters_are_fields` guard (~12 code lines) goes or moves; the risk it guards (a hand-written
     `__init__` hiding a parameter from the key) is a documented rule in
     `docs/contributor/parameters_not_closures.md` §"Known limits".
  3. Leave both: ~40 lines total, well documented.
- **Lost / risk.** Option 2 changes what the geometry fields hold (backend data stays tuples of arrays, but the
  geometry's mask fields become objects); `geometry.py:831, 850-851, 1154` build them and would change. The
  guard in option 2 is lost unless kept.
- **Size.** 10 (opt. 1) to ~35 (opt. 2) lines in `common`; a few lines in `geometry.py`.
- **Question for Nick.** Is a runtime guard for "parameters are fields" worth a mixin, or is the written rule
  enough? (Same question applies to any guard that protects a convention rather than a mathematical property.)

### G3. Host masks as static structure: the cost of the design (cat. 1, 2ii; needs discussion)

- **Where.** Everything below exists because masks are compile-time constants rather than traced arrays:
  `ValueHashedMasks`/`ValueHashedFields`' array path (G2); defensive read-only copies in three places
  (`UT3Masks.__post_init__`, `UT3FrameMasks.__post_init__`, `readonly_mask_copies` `common.py:529` used at
  `geometry.py:831, 850-851, 1154`), needed because the hash is *cached* and a caller could mutate an aliased
  array; `require_concrete_masks` (`common.py:783`, 32 references in 13 files); `_is_static_leaf`'s rule that a
  bool numpy array is static (`common.py:723`); `partition_static`/`rebuild_static`/`StaticSkeleton`
  (`common.py:716-780`, ~30 code lines, 5 pytree registrations/closures in `geometry.py`, `optimizers.py`,
  `uniform_padded_frames.py`); the "host vs traced" split in `linalg` (`pad_safe_svd` accepts traced masks,
  `pad_safe_pinned_completion` requires host masks, `linalg.py:1057`).
- **Why it may be more than needed.** It is a coherent design with a performance reason (no recompile, host
  integer sizes), and each piece is small. But together it is ~100 lines in `base` and a concept every uniform
  contributor must learn. The memory note "Part 2 idea: traced masks" (dev/howdoi/IDEA_traced_masks_for_part2.md)
  is the alternative: masks as traced leaves would make value hashing, read-only copies, the concrete-mask guard
  and the static-leaf rule unnecessary, at the price of not reading sizes from masks on the host.
- **Options.** (1) Leave; it works. (2) Drop only the hash *caching* (`ft.cached_property` on `_content_key`,
  `_fields_key`): then no read-only copies are needed (hash recomputed per lookup; masks are small). Saves the
  three copy sites (~15 lines). (3) The Part 2 traced-mask design, out of scope here.
- **Size.** (2): ~15–20 lines. (3): most of the ~100.
- **Question for Nick.** Is "masks are compile-time structure" a settled principle of the uniform layer, or
  open for Part 2? That one answer settles G2's shape, the copies, and the guards.
- **Confidence.** Medium; I did not measure the cost of hashing masks without the cache.

### G4. `contract`'s group-size solver is more general than any caller (cat. 1)

- **Where.** `_solve_group_lengths` (`contractions.py:207-320`, 91 code lines) and `_co_travel_runs`
  (`:177-204`, 19 code lines); the `len_<G>=` keyword parsing (`:420-425`); the "underdetermined" error
  (`:336-346`). Design: `docs/contributor/contractions_internals.md` §3-4.
- **What is there.** Unknowns are the axis counts of the blocks; each operand gives one linear equation
  (`sum of its block counts = ndim - lowercase count`). The solver row-reduces over exact `Fraction`s, decides
  identifiability from the string's rank, merges blocks that always appear adjacent ("co-travel runs") since
  their split cannot matter, and checks integrality and nonnegativity.
- **Evidence (script `g_solver.py` in the scratchpad).** I extracted all 118 distinct literal subscript
  strings passed to `contract`/`jet_contract` in `t3toolbox/` (jet strings with `P` deleted, as the steps see
  them) and compared the exact solver's identifiability verdict with a simple propagation (repeat: find an
  operand with exactly one block of unknown size; solve it). **Identical verdict on all 118.** No plain
  library string needs the co-travel rule to be determined. The only underdetermined strings are the jet step
  strings (where `jet_contract` always supplies every block size via `_jet_group_lens`, `:642`) and the
  docstring example `'WCo,WCa->Cao'`. **No library `contract` call passes `len_X=`** (0; tests: 4 lines).
- **Why it may be more than needed.** ~110 lines of exact linear algebra and a run-merging rule that today
  serve only error messages for strings nobody writes.
- **Options.**
  1. Propagation solver (~20 lines): solve single-unknown equations until stuck; then if any block is
     unknown, raise "supply len_X"; finally check every equation (consistency, nonnegative). Keep `len_X=`
     (jet_contract uses it internally).
  2. (1) plus keep `_co_travel_runs` if Nick wants the `'WKCi,Cio->WKCo'` convenience for users.
  3. Leave: the interpreter is deliberate, and the docs page justifies each rule.
- **Lost / risk.** A user string that only the rank argument can solve (a block pinned by a combination of
  equations, none with a single unknown) would ask for `len_X`. I could not construct a library example. The
  "decided from the string alone" property is kept by propagation too (it never looks at values).
  `tests/test_contractions_interpreter.py` has tests pinned to the current solver (e.g.
  `TestSplitInvariance`, per the internals doc); those would shrink with it.
- **Size.** ~85 code lines; ~70 lines of `contractions_internals.md` §3-4.
- **Question for Nick.** Should an interpreter's internals be sized to the strings the library writes, or to
  the full language it could accept? (Applies equally to the sampling engine.)

### G5. Dead code (high)

| Member | Where | Evidence | Note |
|---|---|---|---|
| `_grouped_einsum` | `contractions.py:108-120` | 0 calls anywhere; `contract` repeats its body at `:429-435` | The comment block `:66-84` says "Every grouped contraction below routes its einsum through `_grouped_einsum`" (false) and names `trs_*_to_tWCi` functions that no longer exist. Listed in `dev/HANDOFF.md:105`; also cited in `docs/contributor/deferred_and_rejected.md:145`. |
| `items_are_uniform` | `common.py:474-493` | 0 lines in `t3toolbox/` (outside itself), `tests/`, `examples/`, `docs/` | Exported in `__all__`. |
| `is_numpy_ndarray` | `common.py:99` | 0 library uses; 42 test lines in 6 files | Test helper living in the library. |
| `_jax_map_adapter` | `common.py:289` | used only by `jax_map` | fine, private |

Size: ~35 lines with docstrings; ~25 lines of stale comment.

### G6. `corewise.py` is a tree-map library with redundant members (cat. 1, 3)

- **What it is.** Arithmetic on the raw core tuples as one long coordinate vector. It is what
  `jax.tree_util.tree_map` would give, but written so it works without jax (jax is optional, so `tree_util`
  cannot be the dependency). `corewise_map` (`corewise.py:132`, 3 code lines) *is* that general tree map.
- **Redundancy.**
  - `corewise_add`, `_sub`, `_scale`, `_neg`, `_zeros_like`, `_logical_not`, `_sum` are each
    `corewise_map(op, ...)`; their bodies re-implement the recursion (8, 8, 4, 4, 1, 9, 6 code lines). The only
    extra is the length check in add/sub/dot (`:62-65`), which `corewise_map` lacks (it uses bare `zip`, which
    silently truncates on mismatched lengths).
  - `corewise_dot(X, Y)` equals `corewise_stack_dot(X, Y, 0)`; `corewise_norm` equals
    `corewise_stack_norm(X, 0)` (same sums: `stack_dot` with `n_stack=0` sums over all axes).
- **Call sites** (*calls*, library code / library doctests / tests): `add` 11/3/21; `sub` 11/14/48; `scale`
  14/6/58; `zeros_like` 5/0/2; `map` 3/0/5; `neg` 2/0/0; `sum` 0/0/0 (only via `stack_sum`); `dot` **0**/5/18;
  `stack_dot` 18/0/11; `stack_scale` 1/0/3; `stack_sum` 3/0/3; `norm` 2/12/104; `stack_norm` 3/1/5; `err`
  **0**/0/3; `relerr` **0**/0/18; `logical_not` **0**/0/1; `equal` 20/0/39.
- **Options.**
  1. Write the elementwise ops as one-liners over `corewise_map` (and give `corewise_map` the length check);
     remove `corewise_err`, `corewise_relerr`, `corewise_logical_not` (tests write `norm(sub(a,b))/norm(a)`),
     make `corewise_sum` private or fold it into `stack_sum`.
  2. Also merge `dot`/`norm` into `stack_dot`/`stack_norm` with `n_stack=0` default (one function each).
  3. Leave; it is small and greppable.
- **Lost / risk.** None functional. `relerr` is used in 18 test lines; `norm` in 104 test lines, so (2) is a
  test-side rename. The `NDArrayTree` alias is recursive, which an inline annotation cannot say, so it may stay.
- **Size.** ~35 code lines and ~120 docstring lines; 4–7 public names.

### G7. Masked corewise comparison (cat. 2ii) — this one earns its place

- **Where.** `mask=` on `corewise_dot`, `_stack_dot`, `_norm`, `_stack_norm`, `_err`, `_relerr`, `_equal`;
  helpers `_mask_children`, `_selected` (`corewise.py:446-471`); in `common`, `_supercore_real_slots`
  (`:860`: run the algebra's masking function on arrays of ones to get the real-slot pattern) and
  `_select_real_slots` (`:871`).
- **Assessment.** If padding is don't-care, comparing two uniform objects must ignore padding. These
  helpers are the direct expression of that principle (`uniform_tucker_tensor_train.py:707-708`,
  `uniform_frame_variations_format.py:376-377, 733-734`). Not overhead. Only quibbles: the masks enter at the
  leaf as `xnp.where` (not multiplication) so that nan/inf junk cannot leak, which the brief says callers need
  not guard against; multiplication would do if junk is finite. And `_supercore_real_slots` builds the
  real-slot masks by pushing `np.ones` through `apply_masks` (an allocation of every supercore's size, on the
  host, per call); cheap enough, but a mask-only function in algebra would say it directly.

### G8. `pad_safe_svd`: correctness, not cosmetics; a few bitwise-only lines (cat. 2i)

- **What it guarantees beyond an SVD.** For a zero-padded matrix, the SVD of the real block, with the
  null-space singular vectors (σ ≈ 0) supported on real rows/columns. Without it, a black-box SVD of a
  rank-deficient real block (common at a zero-padded warm start) can place null vectors on padded rows; the
  mask then erases them and `U`'s real block is no longer orthonormal (the doctest at `linalg.py:630-642` shows
  a 0.26 orthonormality defect). That is a property of the **real** entries and genuinely needed by the
  uniform orthogonalization and T3-SVD (8 callers in 4 files; `ut3_orthogonalization.py:148, 204`,
  `ut3_svd.py:261, 274, 468, 636`, `tt_orthogonalization.py:52`, `uniform_padded_frames.py:301`).
- **Lines that exist for bitwise claims only.**
  - `linalg.py:708`: zero `W1` on surplus rows for non-pinned columns ("exact-arithmetic-zero dirt"): makes
    `U` bitwise zero on pads instead of roundoff-small. Roundoff mass on padded rows perturbs real-block
    orthonormality only at roundoff level, and callers re-mask columns anyway.
  - `linalg.py:712`: `ss` beyond `q = min(n, m)` forced to exact zero (they are roundoff-level already).
  - The docstring's bitwise bullet points (`:589-594`, `:613-616`).
  - Not cosmetic: `:711` (pinned triplets carry the artificial σ ≈ c and *must* be zeroed), `:693` (the `t`
    classification is structural to the algorithm), `:716-722` (the permutation and sign fix make `Vᵀ`
    consistent with `U`).
- **Without them** the function is the same algorithm minus 2 lines; the saving is in what the docstring
  promises and what tests pin (`tests/` has 15 lines referencing `pad_safe_svd`; I did not check how many
  assert `== 0.0`).
- **Not determined.** Whether a simpler algorithm (e.g. SVD of `[A | c·diag(pad rows)]`) would meet the
  real-block property at the same cost. `docs/pad_safe_svd.tex` records alternatives; I did not read it.

### G9. `pad_safe_pinned_completion` (cat. 2ii, small)

`linalg.py:1003-1091`, 34 code lines. Masking inputs at entry (`:1077-1078`) is necessary: junk in the
pinned block would change the QR of the real block. The host permutations (`:1080-1085`) are what makes
Gram-Schmidt order hold; needed. The final `* sm[...]` (`:1091`) zeroes unselected columns: padding
cosmetics, and the `np.minimum(position, …)` clamp at `:1090` exists only to give unselected columns a valid
index before they are zeroed. Saving ~1 line; not worth a change on its own. Requires host masks
(`require_concrete_masks`, `:1057`), unlike `pad_safe_svd`: see G3.

### G10. Stale rank-rule comment on the directional SVDs (high)

Every signature comment for `rtol`/`atol` in `left_svd`, `right_svd`, `up_svd`, `left_svd_pair`,
`right_svd_pair`, `up_svd_pair`, `down_svd_pair` (14 lines: `linalg.py:240-241, 283-284, 322-323, 363-364,
409-410, 452-453, 501-502`) says "removes singular values satisfying sigma < maximum(atol, rtol*sigma1)", a
per-singular-value cut. The code (`truncated_svd`, `:215-220`) uses the tail-Frobenius rule: keep the
smallest r with `‖σ[r:]‖ < max(atol, rtol·‖σ‖)`. `truncated_svd`'s own docstring is right (and repeats
`min_rank` where `max_rank` is meant, `:111`). A documentation fix, but it is a wrong statement of what the
truncation computes.

### G11. `xcat`, `xappend`, `xprepend` (cat. 1)

`common.py:372-436`, 36 code lines incl. 9 type-check lines. Calls: `xcat` 4 and `xprepend` 6 in
`t3_orthogonalization.py:384-421` (ragged tuples of cores: there `tuple(a) + tuple(b)` is the whole
operation), `xappend`/`xprepend` once in `sampling_variables.py:1450` (`RaggedOrPacked`: ragged tuple or
packed array). Options: inline as tuple concatenation in `t3_orthogonalization`; keep one
`xprepend`/`xappend` pair for the sampling site, or write its two branches there. Saves ~30 lines. Medium
confidence that the array branch is reached only from `sampling_variables.py:1450` (I did not trace
`t3_orthogonalization`'s inputs under the uniform layer; it is a ragged module).

### G12. `jax_map`'s adapter cache (cat. 1)

`common.py:287-322`, ~15 code lines and a long comment. `jax.lax.map` builds a fresh lambda per call, and
`lax.scan` caches on the body's identity, so `lax.map` recompiles each eager call; the fix keeps one adapter
per body in a `WeakKeyDictionary`, holding the body by weak reference. It is correct and documented.
Alternative: the 9 `xmap(` call sites (in `uniform_padded_frames`, `utv_operations`, `ut3_linalg`,
`sampling_variables`, ...) write their bodies as scan bodies with an empty carry and call `xscan`, and
`xmap`/`jax_map`/`numpy_map`/`ragged_map` (≈70 lines incl. signatures) go. Cost: each body gets a dummy carry
argument. Needs discussion; medium.

### G13. One-caller members of `linalg` (cat. 3)

`right_svd_pair` (2 external calls) only forwards to `left_svd_pair` with swapped axes; `up_svd` (1 external),
`down_svd_pair` (1), `pinned_leading_columns` (1, `padded_frames.py:410`), `filtered_reciprocal` (1,
`sharing.py:664`, plus `damped_pseudo_inverse`). Each names a real mathematical operation (an unfolding's SVD,
a pinned truncated SVD, a spectral filter), so my recommendation is **keep**: they follow the mathematics, and
their docstrings, though long, are mostly runnable checks of the math. This is the "abstraction that pays"
case; listed for calibration.

### G14. History in code comments (cat. 2iii)

`contractions.py:19-22`, `:60-62` (the ~104 named contractions removed 2026-07-17, migration recipe),
`:66-84` (the dispatcher note: refers to dead `_grouped_einsum` and to vanished `trs_*` functions), the
"Historically..." paragraph `:82-84`; `linalg.py:742-743` and `sharing.py:660` ("bit for bit what it always
computed", a bitwise-compatibility promise, cat. 2i/2iii). Per `CLAUDE.md` ("describes the library as it is
today"), these belong in release notes. ~30 comment lines.

### G15. Private names used across modules

`contractions._read_order` (`uniform_tucker_tensor_train.py:216`, `jets.py:462, 514`);
`common._supercore_real_slots` / `_select_real_slots` (imported by name into `geometry.py:59`,
`utv_operations.py:35`; called via `common.` from 3 frontend modules); `common._rebuilt` (`fitting.py:1227`,
`uniform_tucker_tensor_train.py:1896`). Either they are public utilities (drop the underscore) or they belong
beside their users. Naming only.

### G16. `_rebuilt` reads jax internals by name

`common.py:580-596`. jax rebuilds a pytree from placeholder leaves to learn its structure; a validating
constructor would reject those. The function detects placeholders by `type(leaf) is object` or the type's
name being `'PytreeLeaf'` from a module starting with `'jax'`. It works across the supported jax range per the
docstring; it will break silently if jax renames the class. Two callers. Alternative: don't validate in
`tree_unflatten` at all (construct via `object.__new__` always, as jax's own docs recommend). Needs
discussion; I did not check what validation is lost.

### Shape validation volume

`_check_pinned_operands` (`linalg.py:836`, 12 lines), `jet_contract`'s checks (`contractions.py:857-884`, ~20
lines), `_read_order`/`_read_jet_string` (~25 lines), `GroupLengths.__post_init__`, `corewise` length checks
(~20 lines), `xcat` family type checks (9). For the matcher arc.

---

## Member tables

Recommendation key: **keep** · **inline** (at its call sites) · **merge** · **remove** · **discuss**.
Calls are "lib / tests / ex+docs" lines (word matches, prose included) unless marked.

### `common.py`

| Kind | Name | Line | Code | What | lib / tests / ex+docs | Rec. |
|---|---|---|---|---|---|---|
| dispatch | `jax_available` | 68 | 6 | try-import jax | 30 / 59 / 4 | keep |
| dispatch | `NDArray` | 77 | 3 | `np.ndarray` or union with `jnp.ndarray` | 2417 / 1 / 19 | keep |
| dispatch | `RaggedOrPacked` | 81 | 1 | TypeVar: tuple of arrays or one array | 15 / 1 / 0 | keep |
| dispatch | `is_ndarray` | 89 | 3 | numpy-or-jax array predicate | 51 / 1 / 2 | keep |
| dispatch | `is_jax_ndarray` | 94 | 3 | jax array predicate (true for tracers) | 30 / 45 / 3 | keep |
| dispatch | `is_numpy_ndarray` | 99 | 1 | `isinstance(x, np.ndarray)` | **0** / 42 / 0 | remove (tests write `isinstance`) |
| dispatch | `is_boolean_ndarray` | 102 | 8 | bool-dtype array predicate, two definitions | 3 / 0 / 0 | inline (3 frontend validation sites) |
| dispatch | `jax_or_warn` | 120 | 5 | warn once if jax requested but absent | 5 / 0 / 1 | keep |
| dispatch | `to_jax` | 132 | 1 | `jnp.array` with absent-jax warning | 39 / 125 / 41 | keep |
| dispatch | `to_numpy` | 136 | 1 | `np.array` | 19 / 14 / 8 | inline (it is `np.asarray`) |
| dispatch | `ragged_scan` | 144 | 11 | Python-loop scan returning tuples | via `get_backend` | keep (private) |
| dispatch | `numpy_scan` | 189 | 4 | `ragged_scan` + `np.stack` | via `get_backend` | keep (private) |
| dispatch | `ragged_map` | 221 | 10 | Python-loop map | via `get_backend` | keep or merge per G12 |
| dispatch | `numpy_map` | 256 | 4 | `ragged_map` + stack (annotation wrong: says `f` takes a carry) | via `get_backend` | as above |
| dispatch | `jax_scan` | 282 | 1 | `= jax.lax.scan` | via `get_backend` | keep |
| dispatch | `jax_map`, `_jax_map_adapter` | 289-322 | ~15 | `lax.map` with a cached scan adapter | via `get_backend` (9 `xmap(` calls) | discuss (G12) |
| dispatch | `get_backend` | 325 | 18 | `(xnp, xmap, xscan)` from `(is_uniform, use_jax)` | 306 lines / 49 files | discuss (G1) |
| dispatch | `tree_contains_jax` | 447 | 3 | any jax leaf in nested sequences | 298 / 6 / 18 | keep |
| dispatch | `tree_to_jax` | 453 | 3 | move all leaves to jax | 5 / 4 / 12 | keep |
| dispatch | `tree_block_until_ready` | 463 | 2 | wait for async jax | 8 / 10 / 8 | keep |
| dispatch | `randn` | 440 | 4 | `np.random.randn`, optionally to jax | 39 *calls* (`randn(…use_jax`) | keep |
| loops | `xwhile` | 351 | 7 | `lax.while_loop` or a Python while | 3 / 0 / 4 | keep |
| structure | `xcat` | 372 | 10 | join two arrays (axis 0) or two tuples | 4 / 6 / 0 | inline (G11) |
| structure | `xappend` | 393 | 13 | append to array or tuple | 1 / 2 / 0 | inline (G11) |
| structure | `xprepend` | 416 | 13 | prepend to array or tuple | 7 / 2 / 0 | inline (G11) |
| structure | `items_are_uniform` | 474 | 10 | are all items same-shape arrays | **0 / 0 / 0** | remove |
| io | `save_core_families` | 496 | 2 | `.npz` save of tuples of tuples | 8 / 0 / 16 | keep |
| io | `load_core_families` | 509 | 7 | inverse | 6 / 0 / 12 | keep |
| jit-key | `readonly_mask_copies` | 529 | 6 | read-only copies of mask arrays | 4 / 0 / 0 (1 file) | discuss (G3) |
| equality | `ExplicitEquality` | 540 | 9 | mixin: `==` raises, unhashable | 26 / 0 / 5 | keep |
| jit-key | `_rebuilt` | 580 | 7 | pytree unflatten that skips validation on jax placeholders | 4 / 0 / 0 | discuss (G16) |
| jit-key | `ValueHashedMasks` | 599 | 9 | content hash/eq over `.data` masks | 9 / 1 / 6 | merge into `ValueHashedFields` (G2) |
| jit-key | `ValueHashedFields` (+`_value_key`, `_fields_key`) | 635 | ~20 | content hash/eq over all fields | 8 / 2 / 4 | discuss (G2) |
| jit-key | `require_parameters_are_fields` | 671 | 12 | raise on non-field instance attributes | 0 / 0 / 1 (called internally) | discuss (G2) |
| jit-key | `StaticSkeleton` | 716 | 1 | value-hashed holder of a tree skeleton | 2 / 0 / 2 | keep |
| jit-key | `_is_static_leaf` | 723 | 3 | int/bool or host bool array | internal | keep |
| jit-key | `partition_static` | 735 | 10 | split a data tuple into traced leaves + static skeleton | 9 / 0 / 4 | keep |
| jit-key | `rebuild_static` | 764 | 10 | inverse | 5 / 0 / 0 | keep |
| mask | `require_concrete_masks` | 783 | 9 | raise if a mask is a tracer | 32 / 2 / 6 | discuss (G3) |
| mask | `prefix_mask` | 809 | 1 | `np.arange(pad) < ranks[..., None]` (30-line docstring) | 67 / 2 / 6 | keep (12 files use it) |
| validation | `require_pads_cover` | 841 | 4 | raise if a pad width < largest size | 5 / 0 / 0 | keep |
| mask | `_supercore_real_slots` | 860 | 2 | real-slot bool masks by masking ones | 9 / 2 / 0 | keep; make public or move (G15) |
| mask | `_select_real_slots` | 871 | 3 | `where(real, sc, 0)` | 7 / 0 / 0 | keep; as above |

### `linalg.py`

| Name | Line | Code | What it computes; guarantee beyond the textbook op; who needs it | lib calls | tests / ex+docs | Rec. |
|---|---|---|---|---|---|---|
| `pad_or_truncate` | 41 | 12 | `np.pad` with negative widths meaning truncation | 6 (5 files) | 0 / 0 | keep |
| `truncated_svd` | 89 | 29 | thin SVD + rank rule: tail-Frobenius `‖σ[r:]‖ < max(atol, rtol‖σ‖)`, then clip to `[min_rank, max_rank]`; tolerances refuse stacks (rank would differ per element). Used by the ragged T3-SVD, which needs the tail rule for its error bound | 8 (2 files) | 4 / 2 | keep |
| `left_svd` | 236 | 7 | SVD of the left unfolding `(i a) × j` | 3 | 0 / 0 | keep |
| `right_svd` | 279 | 5 | right unfolding, via `left_svd` on swapped axes | 3 | 0 / 0 | keep |
| `up_svd` | 318 | 4 | SVD with the middle index as columns | 1 | 0 / 0 | keep |
| `left_svd_pair` | 358 | 6 | orthogonalize core 0, push `S Vᵀ` into core 1 | 3 | 0 / 0 | keep |
| `right_svd_pair` | 404 | 5 | mirror; forwards to `left_svd_pair` | 2 | 0 / 0 | keep or inline (G13) |
| `up_svd_pair` | 447 | 6 | orthogonalize TT core over its middle index, push into the Tucker core | 2 | 0 / 0 | keep |
| `down_svd_pair` | 496 | 6 | orthogonalize the Tucker core, push into the TT core | 1 | 0 / 0 | keep |
| `_haar_sketch` | 553 | 3 | fixed-seed Haar orthogonal `M×M` (cached), so `pad_safe_svd` is deterministic | internal | – | keep |
| `pad_safe_svd` | 566 | 43 | SVD of a zero-padded matrix; null directions on real rows/cols; **no tolerance**; masks may be traced; "bitwise zero on pads" (2 lines only for that, G8). Needed by uniform orthogonalization and T3-SVD at rank-deficient points | 8 (4 files) | 15 / 11 | keep (trim G8) |
| `filtered_reciprocal` | 726 | 9 | `f(s) = s/(s²+ε²)`, exactly 0 below `rcond·s₁`; double `where` so no division by zero even unselected (jit/grad-safe). Needed by the tied (shared) solve | 1 + internal | 9 / 3 | keep |
| `damped_pseudo_inverse` | 782 | 9 | `V f(S) Uᵀ` and `S`; Tikhonov or clipped pinv; basis-free so padding-transparent | 4 (2 files) | 5 / 3 | keep |
| `_check_pinned_operands` | 836 | 12 | shape checks | internal | – | matcher arc |
| `pinned_completion` | 857 | 19 | `k` orthonormal columns continuing `pinned`, from seeds in order; sign-fixed Householder QR; **no threshold**, works for degenerate seeds. Needed by padded frames (rank continuation) | 2 (1 file) | 19 / 3 | keep |
| `pinned_leading_columns` | 940 | 15 | pinned truncated SVD: leading `k` left singular vectors of `(I−PPᵀ)A`, completed | 1 | 12 / 4 | keep |
| `pad_safe_pinned_completion` | 1003 | 34 | `pinned_completion` of the real block of a padded matrix, any mask pattern, Gram-Schmidt order preserved via host permutations; bitwise 0 on junk rows; host masks required | 2 (1 file) | 14 / 4 | keep (G9) |

numpy vs jax differences in `linalg`: none in results; `truncated_svd` with `rtol`/`atol` calls `int(...)` on a
data-dependent count, so it cannot run under `jit` (by design: the output shape depends on it).

### `corewise.py`

| Name | Line | Code | What | lib code / lib doctest / tests (*calls*) | Rec. |
|---|---|---|---|---|---|
| `NDArrayTree` | 43 | 1 | recursive type of nested tuples of arrays | 0 outside | keep |
| `corewise_add` | 46 | 8 | `X + Y` leafwise | 11 / 3 / 21 | keep, as one line over `map` |
| `corewise_sub` | 71 | 8 | `X − Y` | 11 / 14 / 48 | keep, as one line |
| `corewise_scale` | 96 | 4 | `s·X` | 14 / 6 / 58 | keep, as one line |
| `corewise_zeros_like` | 116 | 1 | `scale(X, 0)` | 5 / 0 / 2 | keep or inline |
| `corewise_map` | 132 | 3 | general leafwise map | 3 / 0 / 5 | keep; add length check |
| `corewise_neg` | 154 | 4 | `−X` | 2 / 0 / 0 | inline (`scale(X, -1)`) |
| `corewise_sum` | 171 | 6 | sum given axes in every leaf | **0** / 0 / 0 | make private / fold into `stack_sum` |
| `corewise_dot` | 196 | 10 | total inner product (all axes) | **0** / 5 / 18 | merge into `stack_dot(n_stack=0)` |
| `corewise_stack_dot` | 226 | 14 | inner product per stack element | 18 / 0 / 11 | keep |
| `corewise_stack_scale` | 269 | 9 | scale each stack element | 1 / 0 / 3 | keep |
| `corewise_stack_sum` | 299 | 7 | sum over stack axes | 3 / 0 / 3 | keep |
| `corewise_norm` | 326 | 4 | total norm | 2 / 12 / 104 | merge into `stack_norm(n_stack=0)` |
| `corewise_stack_norm` | 349 | 3 | norm per stack element | 3 / 1 / 5 | keep |
| `corewise_err` | 376 | 1 | `‖X_true − X‖` | **0** / 0 / 3 | remove |
| `corewise_relerr` | 385 | 1 | relative error | **0** / 0 / 18 | remove (tests inline) |
| `corewise_logical_not` | 394 | 9 | leafwise `not` | **0** / 0 / 1 | remove |
| `corewise_equal` | 419 | 9 | bitwise equality, optional mask | 20 / 0 / 39 | keep |
| `_mask_children` | 446 | 6 | split a mask tree | internal | keep |
| `_selected` | 460 | 6 | `where(mask, x, 0)` | internal (+7 lib mentions) | keep |

Does it duplicate `jax.tree_util`? In purpose, yes; it cannot be replaced by it because jax is optional.
`corewise_map` is the five-line tree map; most of the module could be stated as uses of it.

### `contractions.py`

| Name | Line | Code | What | lib / tests / ex+docs | Rec. |
|---|---|---|---|---|---|
| `_pairwise_path` (cached) | 88 | 11 | greedy pairwise numpy einsum path (BLAS each step) | internal / 2 / 3 | keep |
| `_grouped_einsum` | 108 | 3 | dead duplicate of `contract`'s dispatch | **0 / 0 / 1** | remove (G5) |
| `_parse_grouped_subscripts` | 145 | 24 | syntax checks, split terms | internal | keep |
| `_co_travel_runs` | 177 | 19 | merge always-adjacent blocks | internal | discuss (G4) |
| `_solve_group_lengths` | 207 | 91 | exact rational solve for block sizes | internal | discuss (G4) |
| `_expanded_subscripts` (cached) | 324 | 31 | grouped string → plain einsum string | internal | keep |
| `contract` | 368 | 13 | the interpreter's entry | 113 *calls* in 10 files / 121 / 129 | keep |
| `GroupLengths` | 507 | 4 | frozen record of block sizes `P, W, K, C` | 46 (2 files) / 30 / 2 | keep |
| `_read_order` | 539 | 9 | validate a jet shape tuple | 3 external calls / 2 / 0 | keep; public or move (G15) |
| `_read_jet_string` (cached) | 566 | 17 | validate a jet string, find jet operands | internal | keep |
| `_jet_roles` (cached) | 603 | 23 | choose ride/product/readout, carrier, partners | internal / 2 | keep |
| `_jet_group_lens` | 642 | 1 | `len_X` kwargs for the blocks a string names | internal | keep |
| `_multi_indices` | 651 | 1 | multi-indices inside the box | internal | keep |
| `_placed_in_box` | 658 | 5 | zero-pad a part into the box at an offset | internal | keep |
| `_shifted_up` | 671 | 3 | shift a jet one slot up with zero fill | internal | keep |
| `_jet_scan_body` (cached) | 682 | 18 | the memoized scan body | internal / 4 | keep |
| `_jet_scan` | 716 | 9 | scan over a partner's coefficients | internal / 1 | keep |
| `jet_contract` | 740 | 97 | the jet interpreter | 92 *calls* (1 file) / 64 / 1 | keep |

**`contract` internals, stage by stage.** (1) kwargs `len_X=` → dict; (2) `ndims`; (3) `_expanded_subscripts`
(cached on string, ndims, lens): parse → solve block sizes → assign fresh letters → plain einsum string;
(4) infer numpy/jax; (5) `einsum`, with `optimize=_pairwise_path(grouped string)` for ≥3 numpy operands (cached
per grouped string). Nothing is reshaped, so every axis of every block can be sharded
(`tests/test_contractions_sharding.py`). Caches: `_expanded_subscripts`, `_pairwise_path`, and on the jet side
`_read_jet_string`, `_jet_roles`, `_jet_scan_body`; all `maxsize=None`.

**Rarely used options.** `len_X=`: 0 library `contract` calls, 4 test lines; used internally by `jet_contract`
for every call. Sharding hooks: none in the code (sharding is a property, checked by a test). `over_orders`:
`'loop'` and `'scan'` both used (sampling engine passes its `form` through).

**Does `jet_contract` share or duplicate `contract`?** It shares: every arithmetic step is a `contract` call on
the string with `P` deleted from the operands taken one coefficient at a time; parsing reuses
`_parse_grouped_subscripts`. Its own code is the polynomial bookkeeping (which operand keeps `P`, offsets,
flips, the scan form).

**Is 379 lines proportionate?** About 190 belong to `contract`; of these ~110 are the solver (G4), which is
oversized for the strings the library writes. About 190 belong to `jet_contract`, which implements three cases
(ride, product, readout) × two forms (scan, loop) × any number of jet variables; I judge that proportionate to
what it computes. The scan form alone (~40 lines: `_jet_scan_body`, `_jet_scan`, `_shifted_up`, the
`scannable` logic and two branches) exists for a compile-size property (one program size at every order under
`jit`), a performance reason under principle III. Two "PART 2" notes (`:485-491`, `:899-917`) mark known open
questions; the second concerns a 3-way tie in `_pairwise_path` that makes numpy pick the costly order inside a
product step, held by an expected-failure test.

---

## 4. What is right and should stay

- **`contract` and `jet_contract`** as designs. Per-call cost on a cache hit is a dict lookup plus the einsum.
  The no-reshape property is real and tested by compiling.
- **`pad_safe_svd`, `pinned_completion`, `pad_safe_pinned_completion`.** They guarantee properties of the
  *real* entries (orthonormal real blocks at rank-deficient points; completions in Gram-Schmidt order with no
  tolerance), which a black-box SVD or QR does not. These are not junk-in-clean-out machinery even though
  their docstrings speak of bitwise zeros.
- **The directional SVDs** (`left/right/up_svd`, the pairs). One function per matricization, each a few lines;
  they read as the mathematics.
- **`filtered_reciprocal` / `damped_pseudo_inverse`.** Small, one formula, double-`where` for safe gradients.
- **Inference of numpy vs jax from the inputs** (`tree_contains_jax`). The *inference* is good; only its
  packaging (G1) is heavy.
- **`prefix_mask`.** A one-liner with a long docstring, but used in 12 files; a name for "slot j is real iff
  j < rank" is worth having.
- **`partition_static`/`rebuild_static`.** A small, general device that keeps backend data as plain tuples
  under `jit`; given host masks (G3) it is the economical choice.
- **Masked corewise comparisons (G7).** The direct expression of "padding is don't-care".

## 5. Themes

1. **One call should say one thing.** `get_backend` returns three things and takes a flag that 90% of callers
   do not use; `corewise_dot` and `corewise_stack_dot(…, 0)` say the same thing twice; add/sub/scale/neg
   re-implement the tree recursion `corewise_map` already does. Principle: a helper's signature carries only
   what its typical caller uses; special cases are default arguments, not siblings.
2. **Internals sized to the language, not to the library's use.** The block-size solver handles strings the
   library never writes (G4); `jax_map`'s weak cache serves 9 sites (G12). Principle: size an interpreter's
   generality to the strings it is given, and let the error message cover the rest.
3. **"Bitwise" survives in promises more than in code.** In `base`, bitwise-only code is ~3 lines
   (`pad_safe_svd:708, 712`; `pad_safe_pinned_completion:1091`) and one promise ("bit for bit what it always
   computed"). The heavier `pad_safe_*` machinery is about real entries, not padding.
4. **Host masks as compile-time structure carry a tail of devices** (value hashing, read-only copies,
   concrete-mask guards, static-leaf rule). Whether that design stays is one decision for Nick that settles
   several findings (G2, G3).
5. **History lives in code comments** (contractions module header and dispatcher note). Principle from
   `CLAUDE.md` already covers it.

## 6. Not determined

- Whether a simpler algorithm than "sketch–project" would give `pad_safe_svd`'s real-block property at the same
  cost: needs reading `docs/pad_safe_svd.tex` and a test at rank-deficient padded inputs.
- How many tests assert bitwise `== 0.0` on padding from `pad_safe_svd`/`pad_safe_pinned_completion` (would be
  freed by dropping the bitwise lines): needs a read of `tests/test_*pad_safe*`, `test_linalg*`.
- Whether `_rebuilt` could stop validating in `tree_unflatten` without losing a real check (G16).
- The cost of not caching mask hashes (G3 option 2): a short benchmark of an optimizer loop.
- Whether any user-facing doc teaches `len_X=` in a way that depends on the rank-based solver
  (`docs/grouped_contractions.md`); I read only the internals page's §3-4.
- I did not trace whether `t3_orthogonalization`'s `xcat`/`xprepend` ever receive arrays (G11).
