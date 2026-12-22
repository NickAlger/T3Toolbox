# Lane H: the sampling engine and its named entries

Surveyor's report, 2026-12-08, branch `graded-messages` at `27b9341b`. Read-only; nothing in the repo was changed.
Files read in full: `backend/sampling/sampling_variables.py` (sv), `sampling_steps.py` (st), `probing.py`,
`utv_sampling.py`; read in part: `apply.py`, `entries.py`, `ut3_sampling.py`, `jets.py` (the helpers the engine uses),
`base/common.py` and `base/contractions.py` (the helpers the engine calls), `optimization/fitting.py:650-720` (the
oracle, the engine's one client besides the named entries), `optimization/optimizers.py:370-430`. Background:
`docs/entries_apply_probe.md`, `dev/refactor/03_DESIGN_sampling.md`, `dev/validator/DECISIONS.md` ruling 17.
Graph facts (rows, closures) were confirmed by importing the module and calling `_closure` (a few seconds; no tests
run). Caller counts are `grep -w` hits over `t3toolbox/`, `tests/`, `examples/` and `docs/` (excluding
`docs/_build`); test counts are lines that mention the name, so they include imports.

---

## 1. Map

### The modules, in terms of the mathematics

| Module | Lines (code) | What it holds |
|---|---|---|
| `sampling_variables.py` | 2,332 (649) | **The engine.** The declared graph (which partial contraction is built from which, by which step), its derivation for the corewise point, the entries kind and the Gauss-Newton adjoint; the resolver (`_closure`); the runner (`_run`); `HeldVariables`; the frame readers (`frame_form`, `frame_shape`, `frame_stack_shape`, `frame_padded_width`); `computed_names`; the checks and the uniform masking. A 347-line module docstring holds the graph as tables. |
| `sampling_steps.py` | 1,124 (301) | **The recurrences**, one function per update of one site: `mu_step` is `mu[i+1] = mu[i] L_i(xi_i)`, `mu_tilde_step` its product-rule adjoint, and so on, 39 steps, each a sum of `jet_contract` terms (92 calls, one per term). Plus the whole-variable steps (`r`, `f`, the seed `w_tilde`), the sweep start values, the entries gather/scatter. Private (`__all__ = []`). |
| `probing.py`, `apply.py`, `entries.py` | 679, 496, 525 | **The named entries of the ragged layer**, eight per kind: the point's value `t3_K`, the tangent `tv_K`, its transpose `tv_K_transpose`, the corewise trio (`_corewise_tangent`, `_transpose`, `_hessian`), each one engine call; the ambient transpose (own code, CP factors); the dense oracle `dense_K` (own code, explicit loops). |
| `ut3_sampling.py`, `utv_sampling.py` | 334, 171 | **The uniform twins** of the 18 engine entries (no ambient, no dense), each one engine call, plus `ut3_full_sum` (apply at ones). |

How they call each other: frontend method (e.g. `T3Tangent.probe_transpose`) → named entry (layer check, maybe
the flip of `c`) → `sampling_variables` → `_closure` (which rows) → `_run` per row → `xmap`/`xscan` → a step of
`sampling_steps` → `jet_contract` → `contract` → `einsum`. The oracle (`backend/optimization/fitting.py:687-689`) is
the only other caller of the engine: it calls `computed_names` and `sampling_variables` directly.

### The engine in plain words (lane question 1)

**A sampling variable** is one partial contraction of the sampled network. The network is a tree: the chain of
TT cores, a Tucker core under each, an input vector under each Tucker core. Cut an edge and contract one side:

- `xi[i]` = the leaf below Tucker edge `i` (`D_i w_i`); `mu[i]` = everything left of bond `i`; `nu[i]` = everything
  right of bond `i`; `eta[i]` = everything but leaf `i` (the trunk). Then `z` (the output), `r = z - y`,
  `f = ½<r, M r>`, and the blocks `V_tilde`, `H_tilde` (gradients with respect to a Tucker core and a TT core).
- A suffix says the basis when it is not the letter's usual one (`nu_L` is `nu` through the `L` cores instead of `R`).
- A **grade** says what else is put into the network: `_dot` a direction in the cores (derivative, product rule:
  one term per site), `_tilde` the seed `w_tilde` (the residual, through the data metric, at one input: the adjoint),
  `_tilde_dot` both (second derivative).
- Every variable is a tuple over sites (or bonds) of arrays laid out `P + W + [K] + C + (edge,)`: jet axes, samples,
  directions, base points, then its own open index.

**A step** (`sampling_steps.py`) is one update at one site: e.g. `mu_dot_step` computes
`mu_R_dot[i+1] = mu_R_dot[i] R_i xi_i + mu[i] H_i xi_i + mu[i] U_i xi_U_dot_i`, three `jet_contract` calls with
literal strings. It knows nothing of layout, masks or other sites.

**A rule** is a row `Rule(name, (driver, step), reads, needs, carries_K, start)` (sv:384). The driver says how the
step runs over the sites: `site` (a map), `left`/`right` (a sweep from bond 0 or bond d; the carry is the variable
itself), `whole` (once). `reads` names variables, frame stores (`D U L R`) or call arguments (`w y Vc V H D_dot
L_dot ...`). `needs` are facts of the call (which arguments were given; manifold or corewise; whether `Jp` or
`JtJp_seed` is held). `start` is the sweep's boundary value: ones, zeros, or a node (apply's seed on bond d).

**The graph** is a tuple of rows per (kind, call type). Only two are written: probe and apply on a manifold frame
(sv:407-566). The rest are derived at import: the corewise point's graphs by dropping rows that read `U R V H Vc`
and renaming by a 13-entry table (`_corewise`, sv:695); entries from apply by three step substitutions (gather for
the leaf, scatter for the Tucker block; `_entries`, sv:579); and for each graph the "twins", a copy of the
residual's adjoint path seeded by `Jp`, which makes `JtJp` (`_jp_twins`, sv:652). Sizes: probe-manifold 58 rows
making 50 names (13 private), corewise 43, apply 51/37, entries 49/36.

**Resolving a request** (`_closure`, sv:851, `lru_cache`d on `(kind, want, held names, facts)`): depth first, for each
wanted name that is not held, take the first of its rows whose `needs` are all present, visit what it reads (and
its start node) first, and append it. The result is the list of rows to run, each once, in dependency order. A
missing argument raises with the chain that needed it.

**Running** (`sampling_variables`, sv:2023): read the layout and call type off the frame's structure (`frame_form`),
check containers and stacks, read the setting (d, jet box `F`, `W`, `C`, `K`, sizes), pick numpy or jax from the
inputs and one result dtype (lowest precision among what the closure reads), cast once, then `_run` each row
(sv:1461): a `whole` row calls its step on whole values; a `site` row slices bond variables to sites (`mu` at `i`,
`nu` at `i+1`) and maps the step; a sweep builds its start value and scans the step through the sites.

**Batch axes**: the steps' strings carry `P W K C` as groups; the engine passes `lens = GroupLengths(P, W, K, C)`
with `K = 0` for rows that do not carry the direction stack. `sum_over_samples=False` passes `keep_W=True` to the
block steps, which then have a second body whose output keeps `W`.

**Jets**: `order` is the jet shape; every term is `jet_contract`, which multiplies truncated polynomials; tilde
variables are stored with their jet axes reversed ("flipped"), so the adjoint recurrence is the same product as the
forward one and a block is the corner coefficient of a product (a "readout").

**Ragged and uniform**: one engine, layout read off the frame. On the uniform layout `xmap`/`xscan` are
`jax.lax.map`/`jax.lax.scan` (or numpy loops), jet terms scan over orders, every input is masked on entry and every
output on exit. On the ragged layout the site loop is a Python loop (unrolled under `jit`).

**Packing**: the engine never converts. Ragged per-mode arguments are tuples; uniform ones one packed array; the
other form is refused with a message naming the packer or converter.

**Cached or compiled**: graphs derived once at import, with invariant checks and a loop running `_closure` for every
corewise public name (sv:890-893); `_closure` memoized; step bodies memoized on `(step, lens, order, form, keep_W)`
(sv:1418-1441) so scan bodies are stable objects. Nothing is jitted inside the engine: it is traced into the
caller's `jit`.

---

## 2. Call stacks

Marked **[fwd]**: the layer only forwards (with at most a check).

### 2.1 The tangent probe transpose, traced (lane question 1)

`T3Tangent.probe_transpose(frame, ww, c)`; mathematically Algorithm 8 of the paper: `J^T c` at the frame.

| # | Call | `file:line` | What the layer adds |
|---|---|---|---|
| 1 | `T3Tangent.probe_transpose` | `manifold.py:762` (body :841-844) | checks `ww` (`packing.check_vectors`, `packing.py:536`); wraps the blocks in a `T3Tangent` |
| 2 | `tv_probe_transpose` **[fwd]** | `probing.py:129` (body :173-177) | refuses a uniform frame (`_require_layout`, sv:1897); flips `c`'s jet axes (`jets._flipped_held`, `jets.py:349`; identity at `order=()`); holds it as `HeldVariables(JtJp_seed=...)` |
| 3 | `sampling_variables('probe', frame, ww, ('JtJp',), held=...)` | sv:2023 | everything below |
| 3a | `_closure_facts` | sv:1640 | kind and order checks; `frame_form` (sv:1839) → `('ragged','manifold')`; facts `{_manifold, held:JtJp_seed}`; `_closure` (sv:851) → 11 rows: `xi`, `mu`, `_Jp.xi_tilde`, `_Jp.mu_tilde`, `nu`, `_Jp.nu_tilde`, `_Jp.eta_tilde_top`, `eta`, `_Jp.V_tilde`, `_Jp.H_tilde`, `JtJp` (its third route, built by `_jp_twins`, sv:676) |
| 3b | checks | sv:2250-2287 | `_require_ragged_engine_sample` (sv:1917); the held per-mode form (sv:2256); `_read_setting` (sv:1119) reads `K` off the held seed (sv:1160-1169) since no direction is given; `_check_stacks` (sv:1178); `_read_block_weight`; `_check_held` (sv:1407 → `_expected` sv:1337, `_check_form` sv:1359) |
| 3c | dtype | sv:2290-2317 | `tree_contains_jax`, `get_backend` (`common.py:325`), `_lowest_precision_dtype` (`jets.py:212`), `_cast` (sv:1509) |
| 3d | `_run` per row | sv:1461 | site rows: `_at_sites` (sv:1453) → `ragged_map` (`common.py:221`) → `_site_body.body` (sv:1430) **[fwd: tuple adapter]** → e.g. `xi_step` (st:77). Sweeps: `start_ones`/`start_zeros` (st:1088/1104) → `ragged_scan` (`common.py:144`) → `_sweep_body.body` (sv:1438) **[fwd]** → e.g. `mu_tilde_step` (st:166) → `_with_end` (sv:1444) |
| 4 | a step, e.g. `mu_tilde_step` | st:166 | two `jet_contract` terms: `mu_tilde[i+1] = mu_tilde[i] L xi + mu[i] L xi_tilde` |
| 5 | `jet_contract` | `contractions.py:740` | at `order=()` exactly one `contract` call |
| 6 | `contract` | `contractions.py:368` | grouped string → `einsum` |
| 7 | `g_step` (the `JtJp` row) | st:1004 | pairs `(V_tilde, H_tilde)` |

What it computes, in the paper's letters: `ξ = D w`; `μ` left through `L`; `ξ̃ = D c̃`; `μ̃` left (two terms);
`ν` right through `R`; `ν̃` right; the top slots of `η̃`; `η = μ U ν`; `Ṽ = η̃ ⊗ w + η ⊗ c̃` and
`H̃ = μ̃ ξ ν + μ ξ̃ ν + μ ξ ν̃`. That is Algorithm 8, recognisably, once one knows that the "twin" path
(`_Jp.*`) is just the residual's adjoint with `c` in place of `M r`.

Depth from the frontend to `einsum`: 9 frames, of which 2 only forward (the named entry, the body adapters).

### 2.2 `x.probe(ww)`

`TuckerTensorTrain.probe` (`tucker_tensor_train.py:3699`, body :3803-3804: `check_vectors`, then) →
`t3_probe` **[fwd]** (`probing.py:54`, 2 lines: `_require_layout`, one engine call wanting `z`) → engine (corewise
call; closure `xi, mu, nu, eta, z` on the point, one sweep each way) → steps → `jet_contract` → `einsum`.

### 2.3 Uniform: `UT3Tangent.apply_transpose(frame, ww, c)`

`uniform_manifold.py:696` (`_require_packed`, `_require_no_edge`) → `utv_apply_transpose` (`utv_sampling.py:134`:
`_require_layout`, `_flipped_held(c, order, 0)`, engine wanting `JtJp`, then `_remasked_transpose_output` :101,
which builds the result's variation masks and multiplies the blocks by them again) → engine (uniform: every input
masked on entry sv:2302-2309, sweeps through `jax.lax.scan`, every output masked on exit sv:2330-2331).

### 2.4 A fit's gradient: `LocalModel.gradient`

`optimizers.py:374` → `LeastSquaresOracle.query(frame, batch, ('g',), Vc, held)` (`fitting.py:650`; it re-reads the
frame form, then `computed_names` (sv:1768) to find which hold-list names the call computes anyway, then the
engine with `want = ('g',) + extras`) → engine (closure for `f, g` on a manifold frame: 17 rows, five sweeps:
`mu`, `nu_L`, `mu_tilde`, `nu`, `nu_tilde`; with `Vc` given `z` reads `eta` and the `nu_L` sweep is skipped) →
`geom.project`.

### 2.5 Corewise Hessian `x.probe_corewise_hessian(ww, c, ẋ)`

`tucker_tensor_train.py:4207` → `t3_probe_corewise_hessian` **[fwd]** (`probing.py:370`; holds the flip of `c` as
`w_tilde`, the residual's seed) → engine wanting `Kp` on the point (17 rows: four left and four right sweeps, the
tilde-dot readouts).

---

## 3. Findings

### Summary

| id | category | one line | rough size | confidence |
|---|---|---|---|---|
| H1 | 1 | The `_Jp.*` twin path, `JtJp_seed`, three `JtJp` routes and the `held:` facts exist so one call can run two adjoints at once; one library call needs that | ~50 code lines, 10 rows per manifold graph, 2 names; ~10 lines in 18 wrappers | medium |
| H2 | 1 | The `_frame.*`/`_raw.*` private nodes and `identity_step` exist so one call can carry two directions at once; the same one library call | 6 rows, 1 step, a docstring paragraph | medium-high |
| H3 | 1 | `HeldVariables` re-implements a dictionary (41 slots, 9 methods, pytree registration) | ~75 lib lines + 131 test lines | high on facts |
| H4 | 2ii | Every uniform output is masked on exit, the sweep starts are masked, and the utv transposes mask again; only the entry masking is needed for correct real entries | ~25 lib lines; tests asserting zero padding | medium |
| H5 | 3 | 18 uniform twins whose bodies equal the ragged ones but for the layer check | 18 functions, ~470 lines (mostly docstring) | high on facts |
| H6 | 3 / 1 | 37 named entries are 2-7 line wrappers with exactly one library caller each (a frontend method) | up to ~1,500 lines in 5 files | high on facts |
| H7 | 1 | `keep_W` doubles the body of 6 readout steps, for `sum_over_samples=False`, which no library code passes | ~45 duplicated lines | high |
| H8 | 4 | On a corewise point names lose their basis (`nu` means `nu_L`): a rename table, 5 shape entries, 4 held slots | ~30 lines; a name table to learn | high on facts |
| H9 | 3 | The sample `'w'` can be wanted (a one-hot row for entries, special cases in four places); no library caller | ~35 lines | high |
| H10 | 1 | A second declaration of shapes (`_SHAPES`, `_KIND_SHAPES`, codes `'VD'`,`'HL'`, ...) beside the graph | ~55 lines + 4 helpers | medium |
| H11 | 3 | `dense_probe`/`dense_apply`/`dense_entries` are reference definitions living in the operational modules | ~280 lines move, none go | medium |
| H12 | 3 | Three ambient transposes (CP factors, own code) with no library or example caller | ~60 code, ~190 lines | high on facts |
| H13 | 4 / other | The paper-to-code map in `docs/entries_apply_probe.md` §8 names deleted functions (`compute_sigma`, ...); nothing maps the paper's letters to the engine's | a table | high |
| H14 | other | Library tables read only by tests; import-time self-checks | ~20 lines | high |
| H15 | other | Statics `lens, order, form` on 39 steps; `form` is fixed by layout | ~40 sig lines + 92 kwargs | medium |
| H16 | other | Validation: 61 `raise`, 133 code lines inside them, ~230 of 649 checking; one reaches past shapes (`PackedVectors` by type name) | one line, per the brief | high |

### H1. Two adjoints in one call: the twins, `JtJp_seed`, and the three routes of `JtJp`

- *Category*: 1 (abstraction that serves one call shape).
- *Where*: sv:399-402 (`_HELD_JP`, `_HELD_SEED`, `_WHOSE_C`), sv:632-677 (`_JP_PATHS`, `_twin`, `_jp_twins`),
  sv:720-723 and 731-734 (path checks in `_corewise`, `_manifold`), sv:1134-1169 (reading `K` off a held seed),
  sv:2276-2279, sv:1342 and 1599 (`JtJp` in `_expected` and `_mask_variable`), the docstring rows sv:93-102 and
  184-191 and paragraph sv:118-125. Callers that build the held seed: `tv_K_transpose`,
  `t3_K_corewise_transpose`, `ut3_K_corewise_transpose`, `utv_K_transpose` (12 functions), through
  `jets._flipped_held` (`jets.py:349`, 19 lines).
- *What is there*: the residual's adjoint path (`w_tilde → xi_tilde → mu_tilde → ... → V_tilde, H_tilde → g`) is
  copied at import under private names `_Jp.*`, with `carries_K=True` and the seed reading `Jp` instead of `r`.
  `JtJp` is the twin of `g`, with three routes: from `variations` (compute `Jp`, seed with `M Jp`), from a held
  `Jp`, from a held `JtJp_seed`. The transposes use the third: `HeldVariables(JtJp_seed=flip(c))`.
- *Why it may be more than is needed*: mathematically there is one adjoint, `g(seed)`, the transpose of the sampling
  map applied to a seed: `g = g(M r)`, `J^T c = g(c)`, `JtJp = g(M J p)`. The twin path exists only so that a single
  engine call can compute two different adjoints (e.g. `JtJp` and `Kp`, whose curvature reads the residual's
  adjoint). The one library call that asks for two at once is the exact Hessian-vector product,
  `optimizers.py:406` (`('JtJp', 'Kp')`); the same class already has a separate `Kp` query (`_curvature_block`,
  `optimizers.py:424-428`). The held-seed route exists because the transposes have no other way to give the engine
  their `c`. Ruling 17 (`dev/validator/DECISIONS.md:211`) asks for "a seed entry that carries `K`"; the code
  implemented it as a held slot of a new name.
- *Options*:
  (a) **One adjoint per call, seeded by `r` or by an argument `c`.** The engine takes `c` (type `Y`, forward order,
  optional `K`); a first row `w_tilde ← flip(c)` (needs `c`) precedes the row from `r`. Rows on the adjoint path
  carry `K` when the seed does (the steps' strings already put `K` on the tilde operand: `mu_tilde_step` is
  `'PWKCa,Caib,PWCi->PWKCb'`). Each transpose becomes `sampling_variables(kind, frame, ww, ('g',), c=c)`; each corewise
  Hessian `(... ('Kp',), c=c, core_directions=...)`. The oracle computes `JtJp` as two engine calls in one query:
  `Jp` (holding what it computes), then `g` with `c = batch.data_metric(Jp)` and that `held`. Gone: the twins,
  `_JP_PATHS`, `_twin`, `JtJp_seed`, `held:Jp`/`held:JtJp_seed`, `_WHOSE_C`, the held-seed `K` reading, `_flipped_held`
  at 12 call sites; `JtJp` leaves the engine's vocabulary.
  (b) Keep the twins but give the seed an argument (ruling 17 taken literally); removes only the held-seed devices.
- *What would be lost, and the risk*: one engine call computing `JtJp` together with `g` or `Kp`. Performance:
  the two adjoint paths are different sweeps in either design; the plain sweeps (`xi, mu, nu, eta`) are shared if
  the oracle threads `held` between its two calls (it already holds exactly those names, `fitting.py:685-692`), so
  I expect no recomputation; the cost is one more Python-level engine entry per hvp (checks, closure lookup), nothing
  under `jit`. Risk: the weight and the minibatch scale `γ` are applied in a different place (today the engine
  applies `b² f²` to `Jp` and the oracle scales by `γ` afterwards); getting `γ` twice or not at all is the bug to
  test for. Callers: the 12 wrappers, the oracle; tests on the routes (`test_sampling_functions.py` "the engine's
  second route to `JtJp`", `test_sampling_graph.py:191, 261`).
- *Size*: ~50 code lines of sv, 10 rows per manifold graph, ~25 docstring lines, two public names; the 12 wrappers
  lose a line each.
- *The question for Nick*: **does one engine call need to compute everything at once, or one adjoint (and, H2, one
  direction) per call?** The first is the stated aim ("every public variable at every grade can be wanted"); the
  second is what the mathematics has and what the library uses. This case is the example; H2 is its sibling.

### H2. Two directions in one call: `_frame.*`, `_raw.*`, `identity_step`

- *Category*: 1.
- *Where*: rows sv:431-447 (`_frame.nu_L_dot`, `_frame.eta_D_dot`, `_raw.nu_L_dot`, `_raw.eta_D_dot`, and four
  `identity_step` rows that give the public names `nu_L_dot`, `eta_D_dot`); `identity_step` st:930; the paragraph
  sv:104-116; `_COREWISE_RENAME` entries for `_raw.*`.
- *What is there*: a manifold call may carry the direction in both forms at once (`variations = (V, H)` for `Jp`,
  `core_directions = (D_dot, L_dot)` for `Kp`); the public names `nu_L_dot` and `eta_D_dot` would then mean two
  things, so each form gets private nodes and the public name is a route over them.
- *Why it may be more than is needed*: the only call with both directions is the same exact hvp
  (`optimizers.py:406-407`). With one direction per call, `nu_L_dot` and `eta_D_dot` simply have two rows each,
  one needing `variations`, one needing `core_directions`, like `z` with and without `Vc`.
- *Options*: split the exact hvp into its `JtJp` query and its `_curvature_block` query (both exist); drop the
  private nodes and `identity_step`; a call with both directions raises.
- *What would be lost*: the single query. Sweeps: the `JtJp` and `Kp` closures share only `xi, mu, nu, eta`, which
  the model holds (exact mode builds with `g`, which computes `nu` and `eta`), so no sweep is repeated. Medium-high
  confidence; not measured.
- *Size*: 6 rows (8 on probe with the identities), one step function, ~15 docstring lines.
- *The question for Nick*: as H1.

### H3. `HeldVariables` re-implements a dictionary

- *Category*: 1 (and 4: one more class name).
- *Where*: sv:911-1035 (41 typed `Optional` fields, `slots`, `_require_slot`, `keys`, `__getitem__`,
  `__contains__`, `__iter__`, `__len__`, `__eq__` that raises, `with_values`, a pytree registration). Users outside
  the engine: `fitting.py:681` (`HeldVariables()`, `.with_values`), `optimizers.py:329` (a field typed `typ.Any`).
  Tests: `test_held_variables.py` (131 lines), 90 test lines in 15 files mention it.
- *What is there*: a frozen record that "reads like a dictionary over its filled slots". The 41 field comments
  repeat the shape table (`_SHAPES`), which the engine uses for the real check (`_check_held`, sv:1407).
- *Why it may be more than is needed*: the design records Nick's ruling (O-8) "the natural datatype for held
  variables really is a dictionary". A `dict` is a jax pytree with static keys already, has every method the class
  provides, and `{**held, **more}` is `with_values`. What the class adds: refusing an unknown name at construction
  (the engine could refuse unknown held names where it refuses unknown wanted names, `_closure_facts` sv:1671-1678),
  immutability (a dict passed in is not mutated by the engine), and `==` raising.
- *Options*: `held: dict` (a `typ.Mapping[str, ...]`); the engine checks its keys against the kind's names once.
- *What would be lost*: the early refusal at construction; the class name as documentation. Performance: none
  (same pytree structure, so the same compilation keys).
- *Size*: ~75 library lines go, ~5 come back in `_closure_facts`; `test_held_variables.py` mostly goes.
- *The question for Nick*: none beyond confirming O-8 meant a plain dict.

### H4. Uniform path: masking on exit, on the sweep starts, and again in the utv transposes

- *Category*: 2ii.
- *Where*: exit masking sv:2328-2331 via `_mask_variable` (sv:1588, 20 lines); start masking in `_run`
  sv:1489-1491; `_remasked_transpose_output` and `_gauge_masks_over_Knew` `utv_sampling.py:88-111` (re-multiply the
  engine's already masked blocks; the docstring says "the real block is unchanged bit for bit"). Entry masking
  sv:2302-2309 via `_masked` (sv:1563). Tests: `test_sampling_uniform.py` asserts "every output's padding is exactly
  zero" (its docstring, item 1).
- *What is there*: every input is selected to zero in its padding on entry; every output again on exit; the
  ones that start a sweep are zeroed on padded bond slots; the utv transposes multiply by the result's masks a third
  time.
- *Why it may be more than is needed*: masking the stores (`D U L R`) on entry already makes every real entry
  right: a padded slot of a carried variable only ever meets a padded (zeroed) slot of the next core. I checked the
  sweeps by hand: `mu[i+1][b] = Σ_a mu[i][a] L[a,·,b] xi`; with `L`'s padded rows and columns zero, ones on padded
  slots of the start bond contribute nothing, and `close_step`'s sum over bond `d` sees zeros in the padded slots.
  The exit masking only makes the don't-care padding of the outputs zero. Inputs whose padding reaches a sum over
  the padded axis (`y` in `f`, `r_block_sumsq`; `V` and `D_dot` in `Jp` and so `Jp_norm_sq`) do need their entry
  masking; I would keep entry masking of every input as is, one easy statement.
- *Options*: drop the exit masking (sv:2330-2331 and `_mask_variable`), the start masking (3 lines), and the utv
  re-multiplication (keep attaching the masks to the result, which the `UT3Variations` needs).
- *What would be lost, and the risk*: "padding out is exactly 0", which `docs/uniform_equivalence_contract.md` does
  not promise and `CLAUDE.md` calls don't-care. Risk: a consumer that sums over a padded axis of an engine output.
  The ones I looked at mask themselves (`UniformManifoldGeometryOps.inner`, `geometry.py:924`, "the MASKED
  coordinate"; `PackedVectors.unpack` slices). I did not check the gauge projection or every uniform optimizer
  path; one run of the uniform fitting tests with the exit masking removed would settle it. Performance: one fewer
  `where` per output; small.
- *Size*: ~25 library lines; the zero-padding assertions in `test_sampling_uniform.py` relax to real-entry
  comparisons.

### H5. The 18 uniform twins

- *Category*: 3.
- *Where*: `ut3_sampling.py:54-334` (12 engine entries and `ut3_full_sum`), `utv_sampling.py:39-171` (6);
  `_require_layout` sv:1897 (called 36 times, once per entry, with the twin's name written out).
- *What is there*: each body is the ragged twin's body with `'uniform'` in the layer check, `lead=1` or `0` in
  `_flipped_held` (where the packed probe array has its mode axis), and for utv transposes the re-mask of H4. The
  engine itself already serves both layouts and reads the layout off the frame.
- *Why it may be more than is needed*: the computation and the check are the same function (the engine); the
  twins exist as names per layer and to refuse the other layer's object. The frontend calls each from a different
  class, so it does not need two names to pick a layout.
- *Options*: (a) one backend function per operation for both layouts, its signature comment giving both forms
  (`ww: len=d tuple, or packed (d,)+F_in+W+(N,)`); the utv mask attachment moves to `UT3Tangent`. (b) Keep the
  twins (the G3 reading: one mathematical operation per function, split when the argument check depends on the
  type, and the container check does).
- *What would be lost*: the typed per-layer signature, and the refusal naming the twin. Performance: none.
- *Size*: 18 functions, ~470 lines (code ~95 lines; the rest signatures and docstrings); tests mentioning them
  ~110 lines.
- *The question for Nick*: **when one backend implementation serves both layers, should each layer still have its
  own named function?** (Principle: G3's "split when the computation or the argument check depends on the type";
  here only the container check does.)

### H6. The named entries as a layer

- *Category*: 3 (and 1: a forwarding layer).
- *Where*: the 37 engine entries (table in Appendix D), e.g. `probing.py:54-85` (`t3_probe`, 2 code lines).
- *What is there*: each entry is `_require_layout`, sometimes the flip of `c` into a held seed, and one engine call
  wanting one name. Each has exactly one library caller, its frontend method (`TuckerTensorTrain.probe` →
  `t3_probe`, ...); every other mention is a doctest or a test.
- *Why it may be more than is needed*: after H1 every entry is literally
  `sampling_variables(kind, x, sample, (name,), order=order, c=c, core_directions=..., sum_over_samples=...)[0]`, a
  table of {`z`, `Jp` along `variations`, `g` at `c` on a frame, `Jp` along `core_directions`, `g` at `c` on a point,
  `Kp` at `c`} × 3 kinds × 2 layouts. The backend user already has the engine.
- *Options*: (a) frontend methods call the engine directly; backend users call the engine; the named entries go.
  (b) Keep the 18 ragged named entries as the backend's typed API, drop the uniform ones (H5). (c) Keep all; they
  are cheap once H1 removes the seed trick from them.
- *What would be lost*: typed, kind-specific backend signatures (Nick's G3, 2026-11-24) and the one-name-per-operation
  discoverability for raw-`.data` users (`CLAUDE.md`: "the backend aims to let them do everything the frontend
  does"; they still can, through the engine). Performance: none.
- *Size*: up to ~1,500 lines in the five files (code ~180; the rest signatures and docstrings); tests that call
  them ~250 lines, rewritable as engine calls.
- *The question for Nick*: **is a call `sampling_variables(kind, x, ww, ('Jp',), ...)` an acceptable backend API, or
  does every sampling operation deserve a named function?** A one-liner bloated by a 30-line docstring is the brief's
  "tell"; but these were Nick's deliberate surface, so this is his call.

### H7. `keep_W`: two bodies in six readout steps

- *Category*: 1.
- *Where*: `V_tilde_step` st:261-269, `H_tilde_step` st:287-300, `V_tilde_dot_step` st:581-589, `H_tilde_dot_step`
  st:613-650 (nine terms twice), `V_top_step` st:727-731, `H_readout_step` st:746-751; plumbing `_is_block` sv:1352,
  `_site_body` sv:1428. (`V_scatter_step` st:821-827 genuinely differs: a set versus an add.)
- *What is there*: each readout written twice, the output spec `'WKCio'` or `'KCio'`, so that every string stays a
  literal first argument (`03_DESIGN_sampling.md` §7.3: an accepted cost of the literal-string rule).
- *Why it may be more than is needed*: no library code passes `sum_over_samples=False` (the library's mentions are
  docstrings and wrappers passing the caller's value on; the oracle and optimizers never pass it); tests pass it 30 times; `docs/contributor/fitting_internals.md:136`
  names per-sample gradients (SVRG) as its use. The flag is meaningful mathematics; the doubled body is not.
- *Options*: (a) one body with the output spec built (`'PWKCi,PWo->' + ('W' if keep_W else '') + 'KCio'`), losing the
  literal-string property for six strings (the sharding sweep test reads literals; it would need these six listed);
  (b) keep. Not recommended: summing after a `W`-kept contraction, which costs `|W|` times the block's memory.
- *Size*: ~45 duplicated lines.
- *The question for Nick*: is the literal-string rule worth 45 duplicated lines here? (Principle: "strings written
  out so the code reads statically" against "one body per mathematical operation".)

### H8. On a corewise point names lose their basis

- *Category*: 4.
- *Where*: `_COREWISE_RENAME` sv:685-691 (13 entries), the rename and its invariant in `_corewise` sv:712-719,
  `_SHAPES` entries sv:832-837, `HeldVariables` slots sv:977-981, the docstring table sv:135-149;
  `test_sampling_corewise.py` (220 lines) tests through that table.
- *What is there*: the same quantity (`nu` through the base point's `L` cores) is `nu_L` on a manifold call and `nu`
  on a corewise call; likewise `eta_D`/`eta` and six more. A name with a basis is unknown on a point (O-13).
- *Why it may be more than is needed*: a reader learns two names for one array and a table between them. The
  derived graph already drops every row that reads `U` or `R`, so keeping the manifold names would need no rename,
  only the drop.
- *Options*: keep the manifold names on a point (a point is the frame `(B, G, G, G)` restricted to the rows that
  read only `D` and `L`).
- *What would be lost*: names that read naturally on a point, where there is no `R` to contrast with. Performance:
  none (the sweeps are the same).
- *Size*: ~30 library lines, 5 table entries, 4 held slots, a docstring table.
- *The question for Nick*: one name per quantity everywhere, or names that drop what is redundant in context?

### H9. The sample `'w'` as a wantable output

- *Category*: 3.
- *Where*: the entries row and its step sv:737-742, `w_one_hot_step` st:777-800 (24 lines); `_names` adds `'w'`
  sv:896-904; `w_given` sv:1684-1685 and sv:2329; `_mask_variable` sv:1596-1597; docstring paragraphs sv:207-209,
  sv:2087-2090, sv:2110-2113.
- *What is there*: `want` may include `'w'`; for probe and apply it is the sample echoed back, for entries the
  one-hot vectors built on demand.
- *Why it may be more than is needed*: no library code wants `'w'` (searched `('w'`, `'w',)`); 10 test files do. It
  mirrors the reference module's `w` function.
- *Options*: not wantable; `index_to_one_hot` already gives the entries kind's vectors to anyone who wants them.
- *Size*: ~35 library lines.

### H10. A second declaration of shapes

- *Category*: 1.
- *Where*: `_SHAPES` sv:797-838 (index kind `bond/site/mode`, jet code `F/leaf/none`, size code `rL rR nD nU N V H
  VD HL`), `_KIND_SHAPES` sv:842-847 (two identical dicts for apply and entries), `_table_name`, `_entry`, `_shape`,
  `_count`, `_expected`, `_per`, `_is_block` (sv:787-1404); `_SIZE_MASKS` sv:1542.
- *What is there*: a table of every variable's shape in a small code language, used to check held variables, to
  mask outputs (H4), to find the block rows for `keep_W` (H7), and to place bond variables at sites. The same shapes
  are written a third time in the `HeldVariables` field comments (H3) and a fourth in the docstring table, which
  `test_sampling_graph.py:79` checks equals `_SHAPES`.
- *Why it may be more than is needed*: if H3 (dict), H4 (no exit masking) and H7 are taken, the table serves the
  held-shape check and the bond/site placement only. The bond/site fact is already in `_BOND_OFFSET` and the
  letter.
- *Options*: keep a much smaller table (index kind per letter), or derive shapes for the held check from a dry
  computation of the closure on the setting. Low priority; it follows from H3/H4.
- *Size*: ~55 lines today; perhaps 35 could go after H3/H4.

### H11. The dense oracles live in the operational modules

- *Category*: 3 (placement).
- *Where*: `probing.py:441-679` (`_dense_contract_one_mode`, `_dense_jet`, `dense_probe`), `apply.py:385-496`
  (`dense_apply`), `entries.py:403-525` (`dense_entries`).
- *What is there*: dense ground truth by explicit loops, sharing nothing with the engine. Library callers:
  `backend/reference/sampling_definitions.py:670-678` only (everything else is doctests: `data_preparation.py`,
  `jets.py`, `manifold.py:746`, `uniform_manifold.py:586`). Tests: 92 / 52 / 34 lines in 18 / 13 / 10 files.
- *Why it may be more than is needed*: the folder table of `CLAUDE.md` says the reference folder holds "dense
  definitions of the sampling quantities, written to be read and used as test oracles"; these are exactly that, but
  sit beside the code they test, and `apply.py` imports `probing` only to reach `_dense_jet` and `_require_per_mode`.
- *Options*: move the three to `backend/reference/` (a module of their own or into `sampling_definitions`).
- *Size*: ~280 lines move; none go. Test imports change (~60 lines).

### H12. The ambient transposes

- *Category*: 3.
- *Where*: `probing.py:180` (21 code lines), `apply.py:73` (28), `entries.py:93` (12, building `eye(N)[index]`
  and calling the apply one). Frontend: static methods `TuckerTensorTrain.{probe,apply,entries}_ambient_transpose`.
- *What is there*: the adjoint of sampling on the full tensor space, returned as CP factors; frame-free, no engine.
- *Callers*: library 0 beyond the frontend wrappers; examples and docs 0 (outside docstrings); tests 7, 3, 8 lines.
- *Why it may be more than is needed*: a rank-`d` (probe) or rank-1 (apply) CP tensor written from `ww` and `c` is a
  few lines a user who wants it can write; it is documented as one of "three transpose flavours", so it is part of
  a taxonomy rather than a need.
- *Options*: keep (taxonomy), or drop with a how-do-I recipe.
- *The question for Nick*: is a mathematically complete set of transposes a goal in itself, when one of the three
  has no caller?

### H13. Nothing maps the paper's letters to the engine

- *Category*: 4 / other (a documentation indicator, but the one that most affects principle II).
- *Where*: `docs/entries_apply_probe.md` §8 maps Algorithms 5-8 to `compute_xi`, `compute_mu`, `compute_sigma`,
  `compute_tau`, `compute_deta`, `assemble_tangent_z`, ...: none of these exist (0 hits in `t3toolbox/`).
- *What is there*: the engine renamed the paper's `σ, τ, δη, δξ, δz` (and the tilde quantities of Algorithm 8) by the
  grammar `<letter>[_basis][_tilde][_dot]`: from the code, `σ` is `mu_R_dot`, `τ` is `nu_L_dot`, `δη` is
  `eta_D_dot`, `δξ` is `xi_U_dot`, `δz` is `Jp`, `ẑ` is `z`, the paper's gauge cores `P, Q, O` are `L, R, U`.
- *Why it matters*: the grammar is regular and good, but Nick reads code by matching it to the paper, and the bridge
  points at deleted code.
- *Options*: a ten-row paper ↔ engine table in the engine's module docstring (or §8 rewritten). Cheap.

### H14. Library tables read only by tests; import-time self-checks

- *Category*: other.
- *Where*: `_PROBE_GRAPH`, `_PROBE_COREWISE_GRAPH` (sv:753-754), `_STORES`, `_ARGUMENTS`, `_DIRECTION_MASKS`, `_DRIVERS`
  (sv:757-769): each defined in the library and read only by tests (1 library hit each, the definition; 21, 7, 5, 7,
  3, 1 test hits). `_DIRECTION_MASKS` repeats `_UNIFORM_MASKS`. Import-time invariants raising `RuntimeError` in
  `_entries`, `_corewise`, `_manifold`, the graph loop sv:744-752, and the closure loop sv:890-893.
- *Options*: move the test-only tables into the tests; keep one import-time check (the closure loop) or none.
- *Size*: ~20 lines.

### H15. The statics on every step

- *Category*: other (signature weight).
- *Where*: `*, lens, order, form` on all 39 steps (st), 92 `over_orders=form` keyword arguments.
- *What is there*: `form` is `'scan'` on the uniform layout and `'loop'` on the ragged one, fixed by the engine
  (sv:2323); the user's choice waits for Part 2's plan.
- *Options*: drop `form` (always `'scan'`; on numpy both are loops) and leave the choice to Part 2; ~40 signature
  lines and 92 keyword arguments go. Risk: ragged jax would scan over orders instead of unrolling, a performance
  change (likely smaller programs, unknown runtime). Low priority.

### H16. Validation volume

One line, per the brief: `sampling_variables.py` has 61 `raise` statements whose message text fills 133 of its 649
code lines; with their conditions, `_check_stacks` (67), `_require_uniform_engine_arguments` (40), `_check_form`
(21), `_require_ragged_engine_sample` (19) and the checks in `_closure_facts` and the main function, about 230 lines
check. Beyond shapes: `_check_form` (sv:1371) recognises the frontend's `PackedVectors` by its type's name, the
backend knowing a frontend class; and `_uniform_index` (sv:1610) reads index values on the host to raise an
`IndexError` that the padded gather would otherwise turn into a silent zero.

---

## 4. What is right and should stay

| Design | Why it pays |
|---|---|
| **The step functions** | Each is one update of the paper's recurrences, one `jet_contract` per product-rule term, its formula in the docstring and its string at the call site (`mu_tilde_step` st:166 is `mu_tilde[i+1] = mu_tilde[i] L xi + mu[i] L xi_tilde`). 92 calls with 33 distinct strings replaced 188 calls with 117 strings. A mathematician can check them line by line. |
| **The graph as plain rows and the closure** | The dependency structure of the sweeps is data a reader can scan; each variable is computed once and only if read; `held` reuse falls out. This is the interpreter idea working. |
| **Drivers and starts** | `site/left/right/whole` and `ones/zeros/node` are exactly the shapes of the computations and their boundary conditions. |
| **Apply's adjoint as the plain recurrence started from the seed** | The seed sits on the ones closing bond `d`, so `nu_tilde` is `nu_step` started from it; no adjoint kernels for apply or entries. Mathematically elegant and code-saving. |
| **The flip of dual jets** | Forward and adjoint are the same truncated product; it halves the kernels. At `order=()` it is the identity. |
| **The corewise graph derived from the manifold one** | Each sweep runs once on a point (Nick firm); writing the corewise rows by hand would be ~90 more rows. |
| **Entries by three step substitutions** | Gather for the leaf, scatter-add for the Tucker block (memory `W × n`, not `W × N`). |
| **The `Vc` route and the short `_top` nodes** | Performance (principle III): `Vc` saves the `nu_L` sweep for `z` at a frame; the top nodes compute only the jet slots a block reads (two of `n+1` for a line). Removing either costs sweeps or slots. |
| **Weights only in the engine; no `use_jax`, no `chunk_size`** | The transposes take `c` in `Y` with no metric, so weights thread through nothing but the engine's whole steps. |
| **The dense reference and `test_sampling_definitions.py`** | Every variable against an independent dense definition: the test that lets the engine be refactored safely. |
| **`computed_names`** | Two lines of code; it keeps an engine call's output exactly `want` (Nick firm); its one user is the oracle's hold list. Its 22-line signature mirrors the engine's on purpose. |

---

## 5. Themes

1. **The machinery grows where one call is asked to do everything at once.** Private nodes (`_frame`, `_raw`), twins
   (`_Jp.*`), held seeds (`JtJp_seed`, `held:` facts), `identity_step` and three routes for `JtJp` all exist so that a
   single engine call can carry two directions and two adjoints. The mathematics has one adjoint, seeded by whatever
   you pair with, and one direction. A principle that would settle H1, H2 and the `c` entry together: **one engine
   call computes along at most one direction and one seed; a caller who needs two makes two calls with `held`.**
   About 15 of the 58 probe-manifold rows exist for this; the other ~43 are each a line of the mathematics.
2. **Layout as a type, twice.** The engine is polymorphic over ragged/uniform, yet every operation has two named
   functions (H5), and the uniform path guards the don't-care padding both on entry and on exit (H4). The principle
   "junk is don't-care, the caller supplies finite values" keeps the entry masking (needed for right real entries)
   and drops the exit masking.
3. **What the graph knows is declared again.** Shapes in `_SHAPES`, in 41 `HeldVariables` field comments and in two
   docstring tables tested against the code; names in a rename table; test-only tables in the library (H3, H8, H10,
   H14). Each second declaration needs a test that the two agree.
4. **The step layer is thin and honest; the weight is in the signatures and docstrings.** `sampling_steps.py` has 497
   signature lines against 301 code: one line per array by house style (the shape comment repeats what the
   contraction string says) and the same three statics on 39 functions. That is the cost of the signature style, not
   a sign of hidden complexity. In the entry modules the ratio is extreme: ~180 code lines under ~1,300 lines of
   signatures and docstrings.

---

## 6. Not determined

- **Whether anything reads the padding of an engine output** (H4). One run of the uniform fitting and geometry tests
  with sv:2330-2331 removed would answer it.
- **The cost of two engine calls in the exact hvp** (H1, H2) under `jit`: I argued from the closures that no sweep is
  repeated; not measured. The oracle would also need to thread `held` between its two calls.
- **Where `γ` and the weights go** when `JtJp` is assembled in the oracle (H1); a slip here doubles or drops the scale.
- **Whether `form='scan'` on ragged jax is faster or slower** (H15).
- **Whether outside code (T3Polynomial's planned port) calls the backend named entries** (H5, H6): not searchable here.
- I did not read `jets.py`, `packing.py`, `data_preparation.py` beyond the helpers named, nor the reference module
  beyond its imports of the dense functions; nor `tests/_generic_twin.py`.

---

## Appendix A. The declared graph against the mathematics (lane question 2)

The probe kind on a manifold frame, 58 rows. "Math" means the row is one line of the recurrences; "device" means it
exists for the machinery.

| Variable(s) | Step and its string(s) | The mathematics | Verdict |
|---|---|---|---|
| `xi` | `xi_step` `'PWo,Cio->PWCi'` | `ξ_i = D_i w_i` | math |
| `mu`; `nu`, `nu_L` | `mu_step`, `nu_step` | `μ_{i+1} = μ_i L_i(ξ_i)`; `ν_i = R_i(ξ_i) ν_{i+1}` (or `L`) | math |
| `eta`, `eta_D` | `eta_step` `'PWCa,Caib,PWKCb->PWKCi'` | `η_i = μ_i U_i ν_{i+1}` (or `L`, `ν_L`) | math |
| `z` (2 routes) | `z_step` | `z_i = η_D,i D_i`, or `η_i Vc_i` (centers; saves a sweep) | math + perf |
| `r`, `f`, `r_block_sumsq`, `w_tilde` | whole steps | `r = z - y`; `f = ½⟨r, M r⟩`; per-block sums; `w̃ = flip(M r)` | math (the flip is a storage convention) |
| `xi_tilde`, `mu_tilde`, `nu_tilde`, `eta_tilde`, `nu_L_tilde`, `eta_D_tilde` | 2-term steps | product rule of the seed at one input | math |
| `_eta_tilde_top`, `_eta_D_tilde_top` | `eta_tilde_top_step` (corner loop) | the slots of `η̃` a block reads | perf device |
| `V_tilde`, `H_tilde` (2 routes each), `g` | readouts | `Ṽ = corner(η̃ ⊗ w + η ⊗ w̃)`; `H̃` three readouts | math; the `_corewise` route is never taken on the manifold graph (exists for the derivation) |
| `xi_U_dot`, `mu_R_dot`, `_frame.nu_L_dot`, `_frame.eta_D_dot`, `Jp` | 3-term steps | the paper's `δξ, σ, τ, δη, δz` | math; the `_frame` names are a device (H2) |
| `xi_dot`, `mu_dot`, `_raw.nu_L_dot`, `_raw.eta_D_dot`, `Jp` raw route | same steps, raw direction | the derivative along `(D_dot, L_dot)` | math; `_raw` names a device (H2) |
| `nu_L_dot`, `eta_D_dot` (×2 each) | `identity_step` | none | device (H2) |
| `Jp_norm_sq` | whole | `⟨Jp, M Jp⟩` | math |
| `xi_tilde_dot` ... `H_tilde_dot`, `Kp` | 6-term and 9-term steps | second derivative of `⟨seed, z⟩` | math |
| `JtJp_seed`, six `_Jp.*`, `JtJp` (×3) | copies of the tilde rows | `J^T M J p` = the adjoint seeded by `M Jp` | device (H1) |

Apply adds `z = close(mu[d])`, `nu_tilde` = `nu_step` started from the seed, one-readout blocks: all math. Entries:
the gather and the scatter: math.

**What in a rule's code is not mathematics**: the `keep_W` second bodies (H7); the corner loops of the three `_top`
steps (index arithmetic for the lowered corner, st:236-244); the whole steps' handling of ragged tuple versus packed
array versus kind (`_modes` st:855, `_with_K` st:884, branches in `r_step`, `g_step`, `w_tilde_step`,
`r_block_sumsq_step`, ~40 lines): layout juggling inside the "steps know nothing of layout" layer; `get_backend` in
eight steps.

**497 signature lines against 301 code** (lane question 2): about 156 lines are the `*, lens, order, form` block
repeated on 39 functions; about 230 are one line per array argument with a shape comment (house style); the rest
`def` and return lines. The code is 92 `jet_contract` calls at two lines each plus the whole steps. It says the
steps are small and close to the mathematics; the signatures restate what the strings already say.

## Appendix B. The machinery's concepts (lane question 3)

| Concept | Where | Math or device | Needed? |
|---|---|---|---|
| sampling variable / message | everywhere | math (a partial contraction) | yes |
| grade: plain, dot, tilde, tilde-dot | names, rows | math (derivative, adjoint) | yes |
| basis suffix (`_L`, `_R`, `_U`, `_D`) | names | math (the frame's gauges) | yes |
| `Rule` row, `driver`, `start` | sv:384 | device that encodes the math | yes (the interpreter) |
| route (several rows per name, first applicable) | `_closure` | device | yes for `z`/`Vc`, `Jp` frame/raw; no for `nu_L_dot`, `eta_D_dot`, `JtJp` (H1, H2) |
| `needs` / facts (`_manifold`, `_corewise`, `held:Jp`, `held:JtJp_seed`) | sv:395-400 | device | the `held:` facts go with H1 |
| `carries_K` | `Rule` | device | yes; under H1 it becomes "carries the seed's or the direction's `K`" |
| private node `_x` | rows | device | `_top`: perf, keep; `_frame`/`_raw`/`_Jp`: H1, H2 |
| twin, `_JP_PATHS`, `JtJp_seed` | sv:632-677 | device | H1 |
| closure | sv:851 | device (graph walk) | yes |
| `HeldVariables` | sv:912 | device (a dict) | a dict suffices (H3) |
| `computed_names` | sv:1768 | device | yes, small |
| frame form: layout × call type, told by tuple length | sv:1839 | device (type by structure) | yes while the engine is polymorphic; "a count of four is a ragged frame or a uniform point" is a wart |
| derived graphs (corewise rename, entries table) | sv:579, 695 | device | derivation yes; rename H8 |
| `_ZERO_NAMES` (apply's absent tildes) | sv:605 | math fact as an error message | small |
| flip / dual jet / corner / readout | st, jets | math | yes |
| short node / top slots | st:220 | perf | yes |
| shape table and its codes | sv:797 | device | smaller after H3/H4 (H10) |
| `lens`, `form`, `keep_W` statics | st | device | `form` H15, `keep_W` H7 |
| `_Setting` | sv:1042 | device (a record of the call's sizes) | yes, internal |
| seed `w_tilde` | rows | math (`flip(M r)`) | yes |
| types `P, Y*, Y flipped, P* flipped, X*` | docstring | math documentation | doc only |

New words the engine brought to the vocabulary (module docstring and the dev glossary; few reach
`docs/glossary.md`): grade, route, need/fact, driver, start, carries_K, private node, twin, short node/top, held,
computed names, frame form, call type, kind, block, seed, flip, box, corner, readout, ride. Removable with the
findings: twin, `JtJp_seed`, the `held:` facts, `_frame`/`_raw`, the corewise rename, `HeldVariables` as a class name.

## Appendix C. Options and flags (lane question 5)

| Option | Carried by (lane) | Library callers using it | Could it live in one place? |
|---|---|---|---|
| `sum_over_samples` | engine, `computed_names`, 9 ragged transposes/Hessians + 3 ambient, 6 ut3, 3 utv (45 signature lines library-wide incl. frontend); 6 steps via `keep_W` | none pass `False` | it is per operation by nature; the doubled step bodies are the part that could go (H7) |
| `order` | engine, 39 steps, 30 entries, frontend | everywhere | no: it is the jet shape, an argument by Nick's firm ruling |
| `lens`, `form` | 39 steps | engine only | `form` could go (H15); `lens` is the group record `jet_contract` needs |
| `block_weight`, `full_weight` | engine and its whole steps only | the oracle | already in one place |
| `variations`, `core_directions`, `Vc`, `held` | engine; each entry passes one | entries, oracle | already in one place; H1/H2 restrict to one direction per call |
| `use_jax` | none (inferred) | | done |
| `chunk_size` | none (removed) | | done |
| `kind` | engine, whole steps (static) | | fine |

## Appendix D. The named entries (lane question 4)

Code lines from the survey's `functions.csv`. "Requests" is what the entry asks of the engine. Library caller is the
one frontend method; tests are lines (files) mentioning the name; ex+docs excludes `docs/_build` and docstrings in
`t3toolbox/`.

| Function | `file:line` | code | Requests | Library caller | tests | ex+docs |
|---|---|---|---|---|---|---|
| `t3_probe` | probing:54 | 3 | `z`, point | `TuckerTensorTrain.probe` | 25 (8) | 10 |
| `tv_probe` | probing:92 | 3 | `Jp`, `variations` | `T3Tangent.probe` | 9 (3) | 2 |
| `tv_probe_transpose` | probing:129 | 5 | `JtJp`, held `JtJp_seed = flip(c)` | `T3Tangent.probe_transpose` | 5 (4) | 2 |
| `t3_probe_ambient_transpose` | probing:180 | 21 | own code | `TTT.probe_ambient_transpose` | 7 (2) | 0 |
| `t3_probe_corewise_tangent` | probing:254 | 5 | `Jp`, `core_directions`, point | `TTT.probe_corewise_tangent` | 4 (1) | 1 |
| `t3_probe_corewise_transpose` | probing:301 | 6 | `JtJp`, held seed, point | `TTT.probe_corewise_transpose` | 14 (5) | 2 |
| `t3_probe_corewise_hessian` | probing:370 | 7 | `Kp`, held `w_tilde = flip(c)`, `core_directions` | `TTT.probe_corewise_hessian` | 9 (4) | 1 |
| `dense_probe` | probing:534 | 2 (+59) | own loops | reference module | 92 (18) | 13 |
| `t3_apply` | apply:39 | 3 | `z` | `TTT.apply` | 16 (7) | 2 |
| `t3_apply_ambient_transpose` | apply:73 | 28 | own code | `TTT.apply_ambient_transpose` | 3 (1) | 0 |
| `tv_apply` | apply:141 | 3 | `Jp` | `T3Tangent.apply` | 5 (4) | 3 |
| `tv_apply_transpose` | apply:174 | 5 | `JtJp`, held seed | `T3Tangent.apply_transpose` | 6 (5) | 0 |
| `t3_apply_corewise_tangent` | apply:225 | 5 | `Jp`, point | `TTT` | 2 (1) | 0 |
| `t3_apply_corewise_transpose` | apply:272 | 6 | `JtJp`, point | `TTT` | 10 (5) | 2 |
| `t3_apply_corewise_hessian` | apply:325 | 7 | `Kp` | `TTT` | 11 (4) | 2 |
| `dense_apply` | apply:385 | 2 | `_dense_jet` | reference module | 52 (13) | 19 |
| `t3_entries` | entries:47 | 3 | `z` | `TTT.entries` | 11 (5) | 0 |
| `t3_entries_ambient_transpose` | entries:93 | 12 | one-hots, then apply's | `TTT` | 8 (3) | 0 |
| `tv_entries` | entries:151 | 3 | `Jp` | `T3Tangent.entries` | 6 (3) | 0 |
| `tv_entries_transpose` | entries:186 | 5 | `JtJp`, held `c` (no flip) | `T3Tangent.entries_transpose` | 7 (4) | 0 |
| `t3_entries_corewise_tangent` | entries:239 | 5 | `Jp`, point | `TTT` | 4 (1) | 0 |
| `t3_entries_corewise_transpose` | entries:288 | 6 | `JtJp`, point | `TTT` | 7 (4) | 0 |
| `t3_entries_corewise_hessian` | entries:342 | 7 | `Kp` | `TTT` | 10 (4) | 1 |
| `dense_entries` | entries:403 | 14 | numpy indexing | reference module | 34 (10) | 0 |
| `ut3_entries`, `ut3_apply`, `ut3_probe` | ut3:54, 66, 79 | 3 each | `z` | `UniformTuckerTensorTrain.*` | 6, 2, 6 | 0, 0, 3 |
| `ut3_full_sum` | ut3:93 | 6 | apply `z` at ones | `UniformTTT` sum | 3 (1) | 12 |
| `ut3_{apply,entries,probe}_corewise_tangent` | ut3:115, 154, 192 | 4-5 | `Jp` | `UniformTTT` | 4 each | 0 |
| `ut3_{apply,entries,probe}_corewise_transpose` | ut3:131, 171, 209 | 6 | `JtJp`, held seed | `UniformTTT` | 7, 5, 8 | 1, 0, 0 |
| `ut3_{probe,apply,entries}_corewise_hessian` | ut3:237, 290, 313 | 6-7 | `Kp` | `UniformTTT` | 9, 8, 8 | 0 |
| `utv_{probe,apply,entries}` | utv:39, 56, 72 | 4 | `Jp` | `UT3Tangent.*` | 6, 4, 3 | 0, 1, 0 |
| `utv_{probe,apply,entries}_transpose` | utv:114, 134, 154 | 5 | `JtJp`, held seed, then re-mask | `UT3Tangent.*_transpose` | 6, 4, 7 | 0 |

**Totals**: 43 public functions: 37 are one engine call (18 ragged, 18 uniform, `ut3_full_sum`), 3 ambient, 3 dense.
The cross product is 3 kinds × {point value, tangent, tangent transpose, corewise tangent, corewise transpose,
corewise Hessian, ambient transpose} × {ragged, uniform but no ambient} + 3 dense = 21 + 18 + 3 = 42, plus the full
sum. No derivative entries remain (jets go through `order`). Frontend methods on top: 15 + 12 + 6 + 6 = 39.

**Near-identical apart from the names requested**: all 37 engine entries; within a kind they differ only in the name
wanted and which of `variations`, `core_directions`, held seed they pass; across layouts only in the layer check and
the `lead` of the flip. **Would fewer entries serve a user better?** The frontend user never sees them. A backend
user gains a typed signature per operation and a name to search for; she loses nothing by calling the engine with a
name if H1 makes the transposes plain calls (today a transpose by hand needs the flip and the held `JtJp_seed`,
which no user should have to know). That is H6's question.

**The `dense_*` functions** compute the sampling of a dense tensor by explicit loops over modes and jet multi-indices
(`_dense_jet`, probing:464), independent of the engine. They are the ground truth for the reference module and ~180
test lines (H11).

## Appendix E. History (2iii), padding (2ii) and bitwise (2i) (lane questions 6, 7)

**History.** The engine replaced the 2026.5.0 kernels wholesale; I found no adapter, no `*_from_sweep`, no
`SamplingKind` remnant and no old name in the lane's code. Remnants are in words: refusals that name the 2026.5.0
one-array index form (`_require_ragged_engine_sample` sv:1937-1940, `dense_entries`, `t3_entries_ambient_transpose`;
a type rule, fine to keep), doctests that demonstrate the "changed in this release" argument order of the
transposes (probing:214-228, 345-356; for the docstring unit), and 13 plan identifiers in code comments (`P11`,
`P12`, `O-18`, `E5`, `F6`, `round 1`, ...; e.g. sv:1204 "A removable check, pending O-18"). The old optimizer call
shim (`_translates`) is outside this lane. The one substantive history item is H13: the paper-to-code map names the
deleted kernels.

**Padding (2ii).** The uniform path masks by selection (`where`) on entry, for every input including the sample and
held variables (sv:2302-2309); masks the start bond of each sweep (sv:1489-1491); masks every output on exit
(sv:2330-2331); and the utv transposes multiply by the masks again (utv:101-111). The steps see no mask (good). Entry
masking of the stores is what makes the real entries right; the rest is H4. `_uniform_index` (sv:1610) is not padding
cleanliness but a structural check that keeps an out-of-range numpy index from reading a masked zero column.

**Bitwise (2i).** None in the engine. The only bitwise language is utv:20 and :108 ("the real block is unchanged bit
for bit"), describing the re-mask of H4, not requiring anything; and `test_sampling_stacks.py` "held stacked
variables ... bit for bit" (a test's tolerance, outside the lane). The dtype rule (lowest precision among the
inputs read, sv:2310-2313) is a precision policy, not a bitwise one. The contraction order inside a step is
deliberately left free (design §3.3).
