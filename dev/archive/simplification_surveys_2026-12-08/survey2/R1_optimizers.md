# R1: can a mathematician find the algorithms in the optimizers?

Surveyor's report, round 2, 2026-12-08, branch `graded-messages`. Read-only. Files:
`t3toolbox/backend/optimization/optimizers.py` (below `opt:`) and
`t3toolbox/backend/optimization/optimizer_display.py` (below `disp:`), paths relative to
`/home/nick/repos/T3Toolbox/`. Geometry members are in `backend/optimization/geometry.py` (`geo:`). The rows
of `helpers.csv` whose module is `optimizers` without the `backend.` prefix are the frontend
`t3toolbox/optimizers.py`, outside this lane, and are left out.

Openings (test 2) count the library function definitions a reader must open, beyond the entry point, to see
what is computed. The sampling engine behind `oracle.query` is counted as one opening (it is another lane), and
so is each geometry member. Depths run to the first algebra function.

---

## 1. Operations

| Operation | The mathematics | Entry | Openings / depth | Verdict |
|---|---|---|---|---|
| Local model at x | frame F(x); f(x) = ½⟨r, M r⟩, r = z(x) − y; keep the oracle's held sweep for later queries | `opt:454 local_model` | 9 (`_local_model_phases`, `_check_hessian`, `_require_exact_capable`→`_require_output`, `_mark`, `_lap`, `geo.frame`, `oracle.query`, `geo.precompute`) / 3 | followable with effort: the whole body is one forward to `_local_model_phases`, which exists to carry a timing clock |
| Riemannian gradient | g = Π Jᵀ M r (+ ∇ρ) | `opt:374 LocalModel.gradient` | 3 (`oracle.query`, `geo.project`→`tv_orthogonal_gauge_projection`) / 3. From the optimizers one more, the forwarder `_model_gradient` (`opt:778`) | reads as the mathematics |
| Gauss-Newton Hessian-vector product | H p = Π Jᵀ M J Π p (+ H_ρ p) | `opt:398 LocalModel.hvp` | 4 (`_has_curvature_term`, `geo.project`, `oracle.query`, the regularizer) / 3 | reads as the mathematics |
| Exact Hessian-vector product | H p = Π [Jᵀ M J + Lᵀ(K_{AᵀMr} − K_{grad f}) L] Π p | `opt:398` (else branch) | 8 (adds `geo.lift`, `_curvature_from`, `geo.tangential_curvature`, `geo.lift_transpose`) / 3 | followable with effort: the curvature term is spread over `hvp`, `_curvature_from` and `_curvature_block` |
| Quadratic model | m(p) = f + ⟨g, p⟩ + ½⟨p, H p⟩; the code offers ⟨p, H p⟩ | `opt:437 LocalModel.quadratic` | 6 (`gn_quadratic`, `_has_curvature_term`, `curvature_quadratic`→`_require_exact`, `_curvature_block`→`_curvature_from`) / 4 | followable with effort |
| Objective at a point with no model | f(x) + ρ(x) | `opt:579 point_objective` | 3 (`_point_objective_parts`, `geo.point_data`, `oracle.query`) / 2; newton_cg reaches it through `_scored` (one more) | reads as the mathematics, apart from the names |
| Riemannian gradient descent with Armijo | p = −g; α₀ = ‖g‖²/⟨g, H_GN g⟩; halve α until f(R(αp)) ≤ f − c α ‖g‖² | `opt:1155 gradient_descent` | ≈ 20 with the reference norm, ≈ 9 without it / 5 | followable with effort: the loop (`opt:1205-1237`) reads as the algorithm; the reference ‖g₀‖ is the detour |
| SGD (Cauchy step on a draw) | x ← R(−α g_B), α = ‖g_B‖²/⟨g_B, H_B g_B⟩ | `opt:1241 mc_sgd`, step `opt:785 _mc_sgd_step` | ≈ 12 / 5 | reads as the mathematics (the step is five lines) |
| Adam on a draw | m, v moments; x ← x − lr_t m̂/(√v̂ + ε) | `opt:1293 adam`, step `opt:806 _adam_step` | ≈ 12 / 5 | reads as the mathematics |
| Steihaug-Toint CG | solve H p = −g to ‖Hp + g‖ ≤ η‖g‖ inside ‖p‖ ≤ Δ; to the boundary on dᵀHd ≤ 0 or on leaving | `opt:1433 _cg_solve` | 5 (`_jitted`, `_cg_core`, `xwhile`, `_cg_cond`, `_cg_body`) + the hvp / 4 to the hvp | followable with effort: an 11-slot positional state tuple |
| Newton-CG | at x: model, g; stop if ‖g‖ ≤ gtol‖g₀‖; η = min(½, (‖g‖/‖g₀‖)^q); p by CG; Armijo or trust region; retract | `opt:2009 newton_cg` | 41 private helpers reachable (`entry_fragmentation.csv`), 4 modules / 7 (newton_cg → `_cg_solve` → `_cg_core` → `xwhile` → `_cg_body` → `hvp` → `geo.project` → algebra) | hard to follow: about 90 of the body's 282 lines are the algorithm, in about 16 separate stretches |
| Trust-region step control | ρ = Δf / (gᵀp + ½pᵀHp); accept iff ρ > 0.1; Δ ← ¼‖p‖ if ρ < ¼, Δ ← min(2Δ, Δ_max) if ρ > ¾ on the boundary | inline `opt:2450-2472` | 3 (`_initial_radius`, `_objective_resolution`→`_resolution_eps`→`_floating_dtypes`) / 3 | reads as the mathematics (Nocedal & Wright Alg. 4.1), with three timing lines in it |
| Armijo step control (Newton) | halve α from 1 until f(R(αp)) ≤ f + c α gᵀp | inline `opt:2426-2449` | 1 (`_scored`) / 2 | reads as the mathematics, with three timing lines and four history lines in it |
| The reference norm ‖g₀‖ | ‖g₀‖ = ‖Π Jᵀ M r(0)‖ at a frame of the zero tensor (fixed, or aligned with the data gradient), or ‖g(x₀)‖, or given | `opt:2343-2368` (newton_cg), `opt:1212-1219` (gradient_descent) | 11 (`_check_g0_reference`, `_check_positive_reference`, `_cone_options`→`_alignment_options`, `_resolve_g0_reference`→`_zero_reference_gnorm`, `_cone_reference`→`_alignment_projector`, `_aligned_padded_frame`, `_movement_record`, `geo.zero_point_frame`, `geo.aligned_padded_frame`) / 4 | hard to follow: one definition split over the caller and five helpers, written twice |
| Newton stopping tests | ‖g‖ ≤ gtol‖g₀‖; max_newton; Armijo exhausted; trust-region floors \|pred\| ≤ 10·res(f), Δ < 10⁻¹²Δ₀ | `opt:2374`, `opt:2446-2448`, `opt:2467-2472` | the reference norm above, plus 3 for res(f) | followable with effort: the tests are one line each; their inputs are not |
| Gauss-Newton-to-exact switch | switch for good after k consecutive full steps with \|Δf − m_N(s)\| < τ \|Δf − m_GN(s)\| | `opt:2473-2491` + threading | 4 (`_check_switch_options`, `_gauss_newton_view`, `_switch_sample`, `_objective_resolution`) / 3 | hard to follow: the mode is carried in five variables read at seven places |
| Padded start | the frame of x₀ (old point zero-padded) aligned with the misfit gradient | `opt:977 padded_start` | 5 in this module (`_alignment_member` twice, `_alignment_options`, `_padded_start`, `_aligned_padded_frame`, `_alignment_projector`) before the geometry member / 4 | followable with effort: four forwarding layers before the mathematics, which is in the geometry |

---

## 2. Helpers

Classes: **M** mathematical sub-step, **F** fragment, **P** plumbing, **V** validation, **I** instrumentation,
**D** duplicate, **X** dead. "Name": does it say what it is to a mathematician (yes / weak / no).

### 2a. `optimizers.py`

| Helper | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_check_hessian` | 242 | 12 | 3 | validates the `hessian` string | V | yes |
| `_require_output` | 256 | 9 | 3 | the oracle lists an optional output | V | yes |
| `_require_exact_capable` | 267 | 13 | 2 | exact mode: oracle gives `Kp`, geometry has four members | V | yes |
| `LocalModel._Vc` | 337 | 2 | 0 (property; read at 9 sites) | the centers' first half, or None | P | no |
| `LocalModel._has_curvature_term` | 345 | 2 | 0 (property; read at 2 sites) | exact and the term does not vanish here | P | yes |
| `LocalModel._require_exact` | 348 | 4 | 2 | raises on a Gauss-Newton model | V | yes |
| `LocalModel._curvature_from` | 414 | 9 | 2 | Lᵀ(K_{AᵀMr} θ̂ − K_{grad f} θ̂) from θ̂ and the oracle's Kp | M | weak |
| `LocalModel._curvature_block` | 424 | 5 | 2 | Lᵀ(K_{AᵀMr} − K_{grad f}) L pp: lift, query Kp, then `_curvature_from` | M | weak |
| `_local_model_phases` | 526 | 51 | 2 | the body of `local_model`, with a timing clock | P+I (the build itself is M) | no (`_phases`) |
| `_point_objective_parts` | 612 | 7 | 2 | (f, ρ(x)) at a point | M | weak (`_parts`) |
| `_scored` | 621 | 7 | 1 (3 call sites) | the same as host floats (misfit, reg, misfit+reg) | P | no |
| `flat_draw.<locals>.draw` | 644 | 2 | returned | a uniform random subset of the samples | M | yes |
| `_require_draw` | 649 | 19 | 2 | the batch can be drawn from, else a `draw` is needed | V | yes |
| `_require_unstacked` | 673 | 30 | 4 | refuses a stacked x₀ | V | yes |
| `_array_leaves` | 705 | 18 | 1 | array leaves of a pytree | P | yes |
| `_prepare_jit_inputs` | 725 | 24 | 4 | converts x₀ and the batch to jax under `use_jit` | P | yes |
| `_prepare_jit_inputs.<locals>.converted` | 743 | 5 | 1 | converts one tree unless already jax | P | yes |
| `_jit_engaged` | 751 | 7 | 2 | whether the jit path engages | P | yes |
| `_jitted` | 761 | 12 | 3 | memoized `jax.jit` | P | yes |
| `_model_gradient` | 778 | 5 | 2 | returns `lm.gradient` | F (a forwarder) | no |
| `_mc_sgd_step` | 785 | 19 | 0 (bound to `step`, `opt:1276`) | one Cauchy SGD step | M | yes |
| `_adam_step` | 806 | 24 | 0 (bound to `step`, `opt:1325`) | one Adam step | M | yes |
| `_check_g0_reference` | 838 | 12 | 2 | validates `g0_reference` | V | yes |
| `_check_positive_reference` | 852 | 9 | 1 (2 call sites) | an override is > 0 | V | yes |
| `_zero_reference_gnorm` | 863 | 15 | 1 | ‖Π Jᵀ M r(0)‖ at the zero-point frame | M | yes |
| `_resolve_g0_reference` | 880 | 51 | 2 | which reference, and the zero one's value; warnings and errors | M+V (policy) | weak |
| `_alignment_projector` | 942 | 18 | 2 | memoized factory of `project(frame, batch) = Π Jᵀ M r` at that frame | M+P | weak |
| `_alignment_projector.<locals>.project` | 955 | 4 | returned | Π Jᵀ M r at a frame | M | yes |
| `_alignment_options` | 962 | 13 | 3 | the set options; zero passes with an unread option raises | V | weak |
| `_alignment_member` | 1038 | 9 | 2 | the geometry's `aligned_padded_frame`, else raise | V | weak |
| `_padded_start` | 1049 | 18 | 2 | `padded_start` after its checks, with `timing` | P | no (underscore twin of a public name) |
| `_aligned_padded_frame` | 1069 | 30 | 2 | calls the member, checks it returned four things | V+P | weak (same as the member's name) |
| `_cone_options` | 1101 | 11 | 2 | `cone_*` set only when the cone is computed | V | weak |
| `_cone_reference` | 1114 | 28 | 2 | ‖Π Jᵀ M r(0)‖ at the aligned frame of the zero tensor | M | yes |
| `_movement_record` | 1144 | 9 | 2 | movements as floats, NaN tail dropped | P | weak |
| `_cg_cond` | 1354 | 7 | 0 (passed to `xwhile`) | CG continues | M | yes |
| `_cg_body` | 1363 | 37 | 0 (passed to `xwhile`) | one Steihaug-Toint CG iteration | M | yes |
| `_cg_core` | 1402 | 29 | 1 | Steihaug CG: the initial state, the loop | M | no (`_core`) |
| `_cg_solve` | 1433 | 12 | 1 (plus tests) | jit or eager dispatch of `_cg_core` | P | weak |
| `_CompileSeconds.__init__` | 1536 | 2 | 0 (constructor) | | I | — |
| `_CompileSeconds.__call__` | 1539 | 3 | 0 (called by jax) | adds compile events | I | — |
| `_CompileSeconds.register` | 1544 | 14 | 0 (called as `_CompileSeconds.register`, `opt:2291`) | registers a listener if jax can unregister it | I | yes |
| `_CompileSeconds.unregister` | 1559 | 3 | 0 (called at `opt:2528`) | | I | yes |
| `_PhaseClock.__init__` | 1572 | 9 | 0 (constructor) | | I | — |
| `_PhaseClock._compile` | 1582 | 2 | 4 | the listener's total | I | weak |
| `_PhaseClock.mark` | 1585 | 3 | 0 (through `_mark`) | starts a lap | I | yes |
| `_PhaseClock.lap` | 1589 | 13 | 0 (through `_lap`) | ends a lap after synchronizing | I | yes |
| `_PhaseClock.close` | 1603 | 19 | 1 (plus `opt:2325`, `opt:2525`) | closes a stretch | I | yes |
| `_PhaseClock.row` | 1623 | 13 | 0 (called as `clock.row`) | a row's `NewtonTiming` | I | yes |
| `_phase_seconds` | 1638 | 5 | 1 | dict to `PhaseSeconds` | I | yes |
| `_mark` | 1645 | 4 | 2 (5 call sites) | `clock.mark()` unless None | I+P | weak |
| `_lap` | 1651 | 7 | 2 (19 call sites) | `clock.lap()` unless None | I+P | weak |
| `_timing_stats` | 1660 | 25 | 1 | `stats['timing']` | I | yes |
| `_timing_stats` lambda `total_of` | 1671 | 1 | 2 | sum of a field over rows | I | yes |
| `_newton_scalar_record` | 1796 | 8 | 3 (one in the display) | a history row from a `NewtonInfo` | I | yes |
| `_check_step_control` | 1822 | 13 | 1 | validates; defaults by Hessian | V | yes |
| `_floating_dtypes` | 1837 | 11 | 1 | floating dtypes of a tree | P | yes |
| `_resolution_eps` | 1850 | 9 | 1 | the largest eps over those dtypes | P | weak |
| `_objective_resolution` | 1861 | 21 | 1 (2 call sites) | the floating-point resolution of f | M | yes |
| `_initial_radius` | 1887 | 11 | 1 | Δ₀ = ‖g‖³/⟨g, H_GN g⟩ | M | yes |
| `_lift_diagnostics` | 1900 | 12 | 1 | σ_min and ε of the lift, if any | I | yes |
| `_check_switch_options` | 1926 | 44 | 2 (frontend repeats it) | validates and resolves `switch_*` | V | yes |
| `_switch_sample` | 1972 | 22 | 1 | e_GN, e_N and whether the sample is a hit | M | weak |
| `_gauss_newton_view` | 1996 | 11 | 2 (one in frontend `fitting.py:940`) | the GN model of an exact build | M | yes |
| `_flatten_local_model` and three siblings | 2553-2565 | 13 | 0 (registered with jax) | pytree registration | P | yes |

### 2b. `optimizer_display.py`

| Helper | Line | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_cell` | 75 | 5 | 3 | fixed-width number or `—` | I | yes |
| `_grid` | 82 | 13 | 3 | aligned text grid | I | yes |
| `_format_matrix` | 97 | 34 | 1 | the table at ≤ 1 jet variable (the 2026.5.0 layout) | I | weak |
| `_format_matrix` lambda `at` | 123 | 1 | 1 | picks row or column | I | no |
| `_format_columns` | 133 | 27 | 1 | the table at ≥ 2 jet variables, or no `order` | I | weak |
| `_format_table` | 162 | 35 | 1 | chooses between the two above | I | weak |
| `_num` | 203 | 3 | 4 | `_cell` unpadded | I | weak |
| `_cg_symbol` | 208 | 8 | 1 | how CG stopped | I | yes |
| `_step_segment` | 218 | 8 | 1 | line-search or trust-region text | I | yes |
| `_curvature_segment` | 228 | 13 | 1 | κ, σ, ε text | I | yes |
| `_switch_segment` | 243 | 14 | 1 | the `sw` text | I | yes |
| `_format_header` | 259 | 28 | 1 | the row's header line | I | yes |
| `_seconds` | 300 | 3 | 2 | `%.1e` | I | yes |
| `_passes` | 305 | 3 | 1 | ` ×n` | I | weak |
| `_format_timing` | 310 | 56 | 1 | the `time` line | I | yes |
| `_format_timing_table` | 368 | 41 | 2 | the closing timing table | I+D (recomputes `cg_per_iteration`, cf. `opt:1677-1683`) | yes |
| `_host` | 545 | 3 | 2 | float64 numpy | P | yes |
| `make_newton_display.<locals>.errors` | 640 | 20 | 1 | per-block relative errors, train and validation | I | yes |
| `make_newton_display.<locals>.callback` | 661 | 25 | returned | prints, records, reuses errors after a rejection | I | yes |

### 2c. Counts

`optimizers.py` (66 entries above, the four jax registration functions counted once): **M 16, P 14, V 14,
I 19, F 1, mixed (M+V, M+P, V+P, P+I) 5**; one D (in the display), **no X**. Names: about half pass test 4; the
failures are `_phases`, `_parts`, `_scored`, `_core`, `_Vc`, `_padded_start` (an underscore twin), and
`_model_gradient`.

`optimizer_display.py` (19): **I 17, P 1, I+D 1**. Names are fine for display code.

**The 14 helpers with no static caller are all live**: two are properties (`_Vc`, `_has_curvature_term`), two are
step functions bound to a variable (`_mc_sgd_step`, `_adam_step`), two are `xwhile`'s arguments (`_cg_cond`,
`_cg_body`), and eight are methods of the two timing classes, called through `_mark`/`_lap`, through jax's
listener protocol, or on the instance (`clock.row`, `clock.listener.unregister()`). None is dead.

**The 19 with one caller** (from `helpers.csv`): M: `_zero_reference_gnorm`, `_objective_resolution`,
`_initial_radius`, `_switch_sample`, `_cg_core`, `flat_draw.draw`, `_alignment_projector.project`. P: `_scored`,
`_array_leaves`, `converted`, `_cg_solve`, `_floating_dtypes`, `_resolution_eps`. V: `_check_positive_reference`,
`_check_step_control`. I: `_PhaseClock.close`, `_phase_seconds`, `_timing_stats`, `_lift_diagnostics`. Of the
M ones, each is a unit a mathematician would name (the Cauchy radius, the zero reference, one sample of the
switch). The P chain `_resolution_eps` → `_floating_dtypes` (20 lines, two openings) computes "machine epsilon of
f's dtype" for a single array, `lm.f` (`opt:1876`).

**What is dead or stale.** Nothing is dead. Stale: the comment at `opt:775-777` says the build, gradient, CG and
trial phases are "module-level functions ... so a phase can be compiled as one program"; only CG and the two
stochastic steps are ever compiled, so `_model_gradient` is a forwarder kept for a compilation that never happens.
`disp:316` refers to "an overriding `Problem.local_model`"; no `Problem` class exists in the library.

---

## 3. The hardest cases

### 3.1 `newton_cg`: where is the Newton iteration?

**The mathematics.**

    at x_k: build the model (F_k, f_k, g_k = Π Jᵀ M r);  stop if ‖g_k‖ ≤ gtol ‖g₀‖
    η_k = min(½, (‖g_k‖/‖g₀‖)^q);  p_k ≈ argmin m_k(p) by (Steihaug) CG to ‖H p + g‖ ≤ η_k ‖g_k‖  [‖p‖ ≤ Δ_k]
    line search: α = 2^{-j}, first j with f(R(α p)) ≤ f + c α gᵀp;   trust region: ρ = Δf / m_k(p), accept iff ρ > 0.1, update Δ
    x_{k+1} = R_{x_k}(α p_k)

**The body by line range** (`opt:2249-2530`, 282 lines):

| Lines | n | Concern | What |
|---|---|---|---|
| 2249 | 1 | timing | `t_entry` |
| 2250-2286 | 37 | option validation | one contiguous block |
| 2287 | 1 | jit plumbing | `_prepare_jit_inputs` |
| 2288-2292 | 5 | timing | clock, compile listener, `try` |
| 2293-2294 | 2 | history / timing | `extra`, `one_offs` |
| 2295-2303 | 9 | start (rank continuation) | padded start or given frame (two timing laps inside) |
| 2304-2308 | 5 | switching rule | `tau, k, switch_power, track`, `switched`, `switched_at`, `count` |
| 2309-2310 | 2 | **algorithm** | `x = x0`, `lm = None` |
| 2311-2316 | 6 | **algorithm** (and a comment) | `scored = None`: the objective at x, carried |
| 2317 | 1 | switching rule | `lm_track` |
| 2318-2319 | 2 | reference norm | state |
| 2320 | 1 | **algorithm** | trust-region state |
| 2321-2322 | 2 | history | lists, `stop_reason` |
| 2323-2328 | 6 | timing | setup stretch |
| 2329 | 1 | **algorithm** | the loop |
| 2330-2331 | 2 | timing | previous callback |
| 2332-2334 | 3 | **algorithm** | build the model (with the start frame) |
| 2335-2336 | 2 | switching rule | the GN view |
| 2337 | 1 | start | start frame used once |
| 2338 | 1 | timing | |
| 2339-2340 | 2 | **algorithm** | g, ‖g‖ (from the tracked build in switch mode) |
| 2341 | 1 | history | lift diagnostics |
| 2342 | 1 | timing | |
| 2343-2368 | 26 | reference norm | resolve ‖g₀‖ (Newton and CG); line 2345 is the algorithm's f(x₀); 2 timing lines |
| 2369-2370 | 2 | **algorithm** / history | f; `losses` |
| 2371-2373 | 3 | history (switching rule) | the row's Hessian, run fields |
| 2374 | 1 | **algorithm** | the stopping test |
| 2375-2388 | 14 | history / display / timing | the converged row |
| 2389 | 1 | history | `newton_steps` |
| 2390-2393 | 4 | **algorithm** (switching rule in 2390) | forcing term, CG tolerance, −g |
| 2394-2398 | 5 | **algorithm** (2 timing) | the first radius |
| 2399 | 1 | history | `tr_radius` |
| 2400-2403 | 4 | **algorithm** (2 timing) | CG |
| 2404-2407 | 4 | history (2407 algorithm) | CG outcome flags |
| 2408 | 1 | timing | |
| 2409-2423 | 15 | **algorithm** (exact/switch flag at 2417) | descent safeguard, pᵀHp, ‖p‖ |
| 2424 | 1 | timing | |
| 2425-2449 | 25 | **algorithm**: Armijo (3 timing lines, 5 history lines) | |
| 2450-2472 | 23 | **algorithm**: trust region (3 timing lines, 1 history) | |
| 2473-2491 | 19 | switching rule | track, count, maybe switch (2 timing) |
| 2492-2493 | 2 | history | `step_rel` |
| 2494-2514 | 21 | history / display / timing | the step row |
| 2515-2520 | 6 | **algorithm** | stop, or accept and move |
| 2521-2522 | 2 | switching rule | stats keys |
| 2523-2528 | 6 | timing | `stats['timing']`, `finally` |
| 2529-2530 | 2 | **algorithm** | return |

**By concern**, counting the embedded lines: algorithm ≈ 90; timing ≈ 50 (24 lines of its own, the rest
inside the algorithm's stretches); history and display ≈ 50; option validation 37; reference norm ≈ 28;
switching rule ≈ 30 (including its reads at 2339, 2371, 2390, 2417); start ≈ 10; jit 1. The algorithm is in about
16 stretches; the longest without an interruption is 15 lines (`2409-2423`). The Newton step's own lines (forcing
term to acceptance, `2390-2472` and `2515-2520`) are 89 lines of which 13 are timing and 10 history.

**What makes it hard.**

- *Interleaving (test 5).* `_mark(clock)` / `_lap(clock, ...)` appear 19 times inside the loop; each is a
  no-op when `timing=False`, but the reader must recognize it as such every time. Inside the Armijo loop
  (`2430-2441`), three of the eleven lines are laps.
- *Iteration 0 handled inside the loop.* The reference norm and the start's objective are computed under
  `if newton_ref is None:` (`2343`), so 26 lines of policy sit between "compute g" and "test ‖g‖".
- *Two places emit a row.* The converged row (`2375-2388`) is built before the step, the step row
  (`2494-2514`) after it, each with its own `NewtonInfo(...)`, timing record and callback.
- *The Hessian mode is held in five variables (test 6):* `hessian` (three values), `exact` (`2258`, read once at
  `2417`), `model_hessian` (`2259`), `switched`, and `row_hessian` (`2371`); plus `lm` versus `lm_track`. The same
  question ("is this row's model exact?") is answered by `exact or switched` at `2417` and by
  `'exact' if switched else ...` at `2371`, while the model itself knows: `LocalModel.is_exact`.
- *The reference norm is resolved by a caller-side dispatch over a helper's dispatch:* see 3.2.

**Rewrite sketch.** Every option, record and instrument stays. Where each concern goes:

| Concern | Where it goes |
|---|---|
| Option validation | where it is: lines 2250-2286 are already one prelude block. (Optionally one function `_check_newton_options` returning the resolved values; not needed for reading.) |
| jit plumbing | where it is: `_prepare_jit_inputs` at the top, `_cg_solve`'s dispatch |
| Start and rank continuation | before the loop, as today (`2295-2303`) |
| Reference norm | one call at iteration 0, `_reference_norms` (sketch in 3.2), shared with `gradient_descent` |
| Timing | one wrapper `timed(phase, fn, *args)`: `fn(*args)`, plus a synchronized lap when there is a clock. The clock's setup and `finally` stay at the two ends |
| History and display | one row block at the end of the loop body, for the converged row and the step row alike |
| Switching rule | one block after step control; the row's Hessian read off the model (`lm.is_exact`) |

```python
    # ---- options: lines 2250-2286 unchanged ----
    x0, batch = _prepare_jit_inputs(use_jit, x0, batch)
    clock = _PhaseClock.start(x0, batch, t_entry) if timing else None      # today's 2288-2291
    timed = _timed(clock)          # timed(phase, fn, *args) == fn(*args); with a clock, a synchronized lap too
    try:
        start_frame, start_centers, extra = ...                            # today's 2295-2303
        x, lm, lm_exact, scored, refs, radius = x0, None, None, None, None, None
        switched, count = (switch is not None and k == 0), 0               # switch mode only
        losses, history, timings, newton_steps, newton_accepted = [], [], [], 0, 0
        stop_reason, t_prev = 'max_newton', time.perf_counter()            # + clock.close: the setup stretch
        for it in range(max_newton):
            # -- the model at x (built once per point; a rejected trust-region trial keeps it) --
            if lm is None:
                lm_built = _local_model_phases(geom, oracle, batch, x, regularizer, model_hessian,
                                               curvature_damping, start_frame, start_centers, clock)
                lm_exact = lm_built if lm_built.is_exact else None         # the switch tracks with it
                lm = _gauss_newton_view(lm_built) if (switch is not None and not switched) else lm_built
                start_frame = start_centers = None
                g = timed('gradient', lambda: lm_built.gradient)           # the exact build's g: no second transpose
                gnorm = float(geom.inner(g, g)) ** 0.5
            if refs is None:                                               # iteration 0
                scored = timed('reference', _scored, geom, oracle, batch, x, regularizer)
                refs = timed('reference', _reference_norms, geom, oracle, batch, x0, lm, gnorm, g0_reference,
                             g0norm_newton, g0norm_cg, cone_options, use_jit, timing, 'newton_cg', hint)
            misfit, reg, f = scored
            converged = gnorm <= gtol_rel * refs.newton
            step = {}                                                      # the row's step fields; none if converged
            if not converged:
                # -- the Newton step: (Steihaug) CG on H p = -g to the forcing tolerance --
                power = switch_power if switched else cg_forcing_power
                eta = min(0.5, (gnorm / refs.cg) ** power)
                if trust_region and radius is None:
                    radius0 = float(tr_radius0) if tr_radius0 is not None else timed('forms', _initial_radius, lm, g, gnorm)
                    radius, radius_max = radius0, _TR_RADIUS_MAX_REL * radius0
                bound = radius if trust_region else math.inf
                p, cg_i, cg_rs, cg_ok, cg_hit = timed('cg', _cg_solve, lm, cw.corewise_scale(g, -1.0),
                                                      eta * gnorm, cg_maxiter, use_jit, bound)
                on_boundary = bool(cg_hit)
                slope = float(geom.inner(g, p))
                fallback = not math.isfinite(slope) or slope >= 0.0        # not a descent direction: -g instead
                if fallback:
                    scale = min(1.0, radius / gnorm) if trust_region else 1.0
                    p, slope, on_boundary = cw.corewise_scale(g, -scale), -scale * gnorm * gnorm, scale < 1.0
                pKp = float(lm.curvature_quadratic(p)) if lm.is_exact else None
                pHp = float(lm.gn_quadratic(p)) + (pKp or 0.0)              # == lm.quadratic(p)
                p_norm = float(geom.inner(p, p)) ** 0.5
                # -- step control --
                if not trust_region:                                       # Armijo along R(alpha p)
                    alpha = 1.0
                    for bt in range(40):
                        x_trial = timed('trial_retraction', lm.retract, cw.corewise_scale(p, alpha))
                        trial = timed('trial_objective', _scored, geom, oracle, batch, x_trial, regularizer)
                        if trial[2] <= f + c_armijo * alpha * slope:
                            break
                        if bt < 39:
                            alpha *= 0.5
                    ls_failed = not trial[2] <= f + c_armijo * alpha * slope
                    predicted = alpha * slope + 0.5 * alpha * alpha * pHp
                    accepted = not (ls_failed and olsf == 'stop')
                    stop_now = not accepted
                else:                                                      # one trial at alpha = 1, judged by rho
                    alpha = 1.0
                    x_trial = timed('trial_retraction', lm.retract, p)
                    trial = timed('trial_objective', _scored, geom, oracle, batch, x_trial, regularizer)
                    predicted = slope + 0.5 * pHp
                    rho = (trial[2] - f) / predicted if predicted < 0.0 else float('nan')
                    accepted = math.isfinite(rho) and rho > _TR_ACCEPT
                    tr_radius, radius = radius, (_TR_SHRINK * p_norm if not (math.isfinite(rho) and rho >= _TR_SHRINK_BELOW)
                                                 else min(_TR_EXPAND * radius, radius_max) if (rho > _TR_EXPAND_ABOVE and on_boundary)
                                                 else radius)
                    stop_now = not accepted and (abs(predicted) <= _TR_RESOLUTION_FACTOR * _objective_resolution(lm, reg)
                                                 or radius < _TR_RADIUS_FLOOR_REL * radius0)
                delta_f = trial[2] - f
                # -- the switching rule (hessian='switch', Gauss-Newton phase): today's 2478-2491 --
                if switch is not None and not switched:
                    ...                                                    # count, maybe switched = True
                step = dict(...)                                           # forcing_eta .. pKp, as today's 2503-2509
            # -- the row: one NewtonInfo for both kinds, the callback, the history (today's 2375-2388, 2492-2514) --
            ...
            if converged or stop_now:
                break
            if accepted:
                newton_accepted += 1
                x, lm, scored = x_trial, None, trial
        ...                                                                # stats keys; clock.close; finally as today
```

In the sketch the algorithm lines run from "the model at x" to the acceptance with one block of record-keeping
at the end and the switch's block between step control and the row. The timing is a phase name at the start of
the lines it times, not a statement between them. The row's Hessian is `'exact' if lm.is_exact else
'gauss_newton'`, so `exact`, `row_hessian` and the `exact or switched` test go away (`model_hessian` stays: it
chooses the build).

**The honest cost.**

- `timed` is a new function, and the accepted trial's retraction seconds (`NewtonTiming.accepted_retraction`,
  read today from `_lap`'s return at `2433`, `2454`) must then be read off the clock (a "last lap of phase"
  reading). Same records, same synchronization points.
- `timed('gradient', lambda: lm_built.gradient)` is a lambda for a property. A two-line `_mark` / `_lap` pair is the
  alternative there.
- The trust-region radius update written as a conditional expression is denser than today's `if/elif`; keep the
  `if/elif` (four lines) if preferred.
- Iteration 0 is still handled inside the loop (`if refs is None`), because the timing records charge the build
  and the reference to row 0's window; moving them before the loop would move them into `setup`. That is a
  change to what the timing reports, so the sketch keeps them in the loop.
- Ls bookkeeping: today's `ls_steps` (`2427`, `2438`), `trials` and `tr_accepted` must be set in the
  sketch's branches; I omitted them, they are one line each.
- Nothing in the compiled program changes: only `_cg_solve` is compiled.

### 3.2 The reference norm ‖g₀‖

**The mathematics.** Both relative tests divide by a reference ‖g₀‖.

    ‖g₀‖_Newton = g0norm_newton if given, else by g0_reference:
        'zero'       ‖Π_{F₀} Jᵀ M r(0)‖, F₀ the canonical frame of the zero tensor at x₀'s ranks
        'cone'       the same at the frame F₀* aligned with Jᵀ M r(0)
        'warm_start' ‖g(x₀)‖ (1 if it is 0)
        None         'zero' when the geometry has a zero-point frame, else 'warm_start'
    ‖g₀‖_CG = g0norm_cg if given, else ‖g₀‖_Newton

**The code.** The caller dispatches, then a helper dispatches again (`opt:2343-2367`):

```python
            if newton_ref is None:
                _mark(clock)
                scored = _scored(geom, oracle, batch, x, regularizer)
                if ref_selector == 'cone':
                    ref, zero_ref = 'cone', None
                else:
                    ref, zero_ref = _resolve_g0_reference(geom, oracle, batch, lm.frame, ref_selector,
                                                          g0norm_newton is None, 'newton_cg',
                                                          "g0_reference='warm_start' or g0norm_newton")
                if g0norm_newton is not None:
                    newton_ref, g0_ref_kind = g0norm_newton, 'override'
                elif ref == 'zero':
                    newton_ref, g0_ref_kind = zero_ref, 'zero'
                elif ref == 'cone':
                    newton_ref, extra['cone_movements'], one_offs['reference_passes'] = _cone_reference(
                        geom, oracle, batch, x0, cone_options, use_jit, 'newton_cg', ..., timing)
                    g0_ref_kind = 'cone'
                else:
                    newton_ref, g0_ref_kind = (gnorm if gnorm > 0 else 1.0), 'warm_start'
                if g0norm_cg is not None:
                    cg_ref, cg_ref_kind = g0norm_cg, 'override'
                else:
                    cg_ref, cg_ref_kind = newton_ref, g0_ref_kind
```

and `_resolve_g0_reference` (`opt:880-930`), whose `compute` flag (`opt:886`) is `g0norm_newton is None`: it
returns `'warm_start'` early, `(None, None)` when an override makes it moot, checks the zero-point frame, computes,
warns or raises. Its `'warm_start'` answer carries no value; the caller supplies ‖g(x₀)‖. `gradient_descent`
repeats the dispatch in its own form (`opt:1212-1219`). The `'cone'` path goes `_cone_reference` →
`_alignment_projector`, `_aligned_padded_frame` → the geometry member → `_movement_record`, and `_cone_reference`
looks the member up itself (`opt:1130-1133`) instead of calling `_alignment_member` (`opt:1038`), with a different
message: two checks of one thing.

**What makes it hard.** One definition (five lines of mathematics) is assembled from the caller's branches and a
helper's branches, with a flag (`compute`) that tells the helper whether the caller will throw its answer away
(test 6). Three of the four kinds are valued in the caller and one in the helper. Written twice (test 7).

**Rewrite sketch**: one function, the definition in order.

```python
def _reference_norms(
        geom, oracle, batch,
        x0:             Cores,                  # the start point (the cone's structure)
        lm0:            LocalModel,             # iteration 0's model (the zero-point frame copies its frame's structure)
        gnorm0:         float,                  # ‖g(x0)‖
        g0_reference:   typ.Optional[str],      # validated: None | 'zero' | 'warm_start' | 'cone'
        g0norm_newton:  typ.Optional[float],    # validated > 0, or None
        g0norm_cg:      typ.Optional[float],    # validated > 0, or None
        cone_options:   dict,
        use_jit:        bool,
        timing:         bool,
        who:            str,
        hint:           str,
):
    """‖g0‖ of the Newton stop and of the CG forcing term, their kinds, the cone's movements and pass seconds."""
    zero_frame = getattr(geom, 'zero_point_frame', None)
    frame0 = None if zero_frame is None else zero_frame(lm0.frame)
    if g0_reference == 'zero' and frame0 is None:                    # structural, raised even under an override (as today)
        raise ValueError(...)
    movements = passes = None
    if g0norm_newton is not None:
        newton, kind = g0norm_newton, 'override'
    else:
        kind = g0_reference or ('zero' if frame0 is not None else 'warm_start')
        if kind == 'zero':
            newton = _zero_reference_gnorm(geom, oracle, batch, frame0)   # ‖Π Jᵀ M r(0)‖ at F0
            if not newton > 0.0:
                if g0_reference == 'zero':
                    raise ValueError(...)
                warnings.warn(..., RuntimeWarning, stacklevel=3)
                kind = 'warm_start'
        if kind == 'cone':
            newton, movements, passes = _cone_reference(geom, oracle, batch, x0, cone_options, use_jit, who, hint, timing)
        if kind == 'warm_start':
            newton = gnorm0 if gnorm0 > 0 else 1.0
    cg, cg_kind = (g0norm_cg, 'override') if g0norm_cg is not None else (newton, kind)
    return newton, cg, kind, cg_kind, movements, passes
```

`gradient_descent` calls it with `g0norm_newton=g0norm_cg=None, use_jit=False, timing=False` and reads `newton`.

**Cost.** One function of about 30 lines replaces `_resolve_g0_reference` (51) and the two call-site dispatches
(26 + 8). Its return is a 6-tuple; a small record would read better but is a new name. To check: today an explicit
`'zero'` with an override on a geometry whose `zero_point_frame` returns `None` raises (`opt:913-918`, reached with
`compute=False`); the sketch keeps that. With `g0_reference=None` and an override, today's code calls no member;
the sketch calls `zero_point_frame` (cheap, no query; on the manifold geometry it builds the zero frame,
`fv_zero_point_frame`). If that cost matters, guard the lookup with `g0norm_newton is None or g0_reference == 'zero'`.

### 3.3 The CG solver: `_cg_solve` → `_cg_core` → `xwhile` → `_cg_cond` / `_cg_body`

**The mathematics** (Steihaug-Toint; Nocedal & Wright Alg. 7.2):

    p = 0, r = d = b, loop while ‖r‖ > tol, i < maxiter, dᵀHd > 0, not on the boundary:
        α = ‖r‖²/dᵀHd;  if dᵀHd ≤ 0 (finite Δ) or ‖p + αd‖ > Δ: p ← p + τd with ‖p + τd‖ = Δ, stop
        p ← p + αd;  r ← r − αHd;  d ← r + (‖r_new‖²/‖r‖²) d

**The code.** The state is an 11-slot positional tuple, unpacked in three places (`opt:1359`, `1380`, `1429`):

```python
def _cg_cond(state):
    _p, _r, _d, rs, i, ok, _lm, tol2, maxiter, _radius, boundary = state
    return (rs > tol2) & (i < maxiter) & ok & ~boundary

def _cg_body(state):
    p, r, d, rs, i, ok, lm, tol2, maxiter, radius, boundary = state
    ...                                                  # opt:1381-1398: the iteration, branch-free (xnp.where)
    return (p, r, d, rs_new, i + 1, pos, lm, tol2, maxiter, radius, boundary | to_boundary)

def _cg_core(local_model, rhs, tol, maxiter, use_jit, radius):
    ...
    state0 = (cw.corewise_zeros_like(rhs), rhs, rhs, rs0, 0, rs0 > tol2, local_model, tol2, maxiter,
              radius, xnp.asarray(rs0 < 0.0))            # boundary0: False, as a 0-d bool array
    p, _r, _d, rs, i, ok, _lm, _tol2, _maxiter, _radius, boundary = xwhile(_cg_cond, _cg_body, state0, use_jit)
    return p, i, rs, ok, boundary

def _cg_solve(local_model, rhs, tol, maxiter, use_jit, radius=math.inf):
    if use_jit and jax_available and tree_contains_jax(rhs):
        return _jitted(_cg_core, (4,))(local_model, rhs, tol, maxiter, True, radius)
    return _cg_core(local_model, rhs, tol, maxiter, False, radius)
```

**Is the layering mathematical?** Mostly forced by jit, and each layer maps to something:

| Layer | Why it exists | Class |
|---|---|---|
| `_cg_body` | `lax.while_loop` needs the iteration as a function of the state; it is one CG iteration | M |
| `_cg_cond` | the same for the stop test | M |
| `_cg_core` | the initial state and the loop: this is "Steihaug CG" | M (name: no) |
| `_cg_solve` | choose the compiled or eager path; `_jitted` needs a stable module-level function and `use_jit` static | P |
| `xwhile` | the numpy / eager / `lax.while_loop` dispatch, shared | P (shared vocabulary) |

Carrying `lm`, `tol2`, `maxiter`, `radius` in the state is deliberate (`opt:1341-1352`: a body closing over the
tolerance would reuse a stale traced value). So the cost a reader pays is not the layers, it is the 11-slot
positional state: which of the slots is the iteration (p, r, d, ‖r‖², i), which is a flag (ok, boundary) and which
is a constant passed through (lm, tol², maxiter, Δ). Two smaller things: `ok` is initialized to `rs0 > tol2`
(`opt:1427`), not to its meaning "the last curvature was positive"; and `boundary0` is spelled
`xnp.asarray(rs0 < 0.0)` to get a 0-d `False` of the right kind.

**Rewrite sketch.** Keep the four functions; give the state names (a `NamedTuple` is a jax pytree, so the
compiled program is the same):

```python
class _CGState(typ.NamedTuple):         # the state of Steihaug CG; lm .. radius are constants carried (opt:1341-1352)
    p: Tangent; r: Tangent; d: Tangent; rs: NDArray; i: NDArray; positive: NDArray; boundary: NDArray
    lm: LocalModel; tol2: NDArray; maxiter: NDArray; radius: NDArray

def _cg_cond(s: _CGState) -> NDArray:
    return (s.rs > s.tol2) & (s.i < s.maxiter) & s.positive & ~s.boundary

def _cg_body(s: _CGState) -> _CGState:
    xnp, _, _ = get_backend(False, tree_contains_jax(s.r))
    inner = s.lm.geom.inner
    Hd = s.lm.hvp(s.d)
    dHd = inner(s.d, Hd)
    positive = dHd > 0.0
    alpha = xnp.where(positive, s.rs / xnp.where(positive, dHd, 1.0), 0.0)
    pp, pd, dd = inner(s.p, s.p), inner(s.p, s.d), inner(s.d, s.d)
    leaves = xnp.sqrt(xnp.maximum(pp + 2.0 * alpha * pd + alpha * alpha * dd, 0.0)) > s.radius   # ‖p + αd‖ > Δ
    to_boundary = (positive & leaves) | (~positive & xnp.isfinite(s.radius))
    rad = xnp.where(to_boundary, s.radius, 0.0)
    tau = (-pd + xnp.sqrt(xnp.maximum(pd * pd + dd * (rad * rad - pp), 0.0))) / xnp.where(dd > 0.0, dd, 1.0)
    step = xnp.where(to_boundary, tau, alpha)
    p = cw.corewise_add(s.p, cw.corewise_scale(s.d, step))
    r = cw.corewise_sub(s.r, cw.corewise_scale(Hd, step))
    rs = inner(r, r)
    d = cw.corewise_add(r, cw.corewise_scale(s.d, xnp.where(positive, rs / s.rs, 0.0)))
    return s._replace(p=p, r=r, d=d, rs=rs, i=s.i + 1, positive=positive, boundary=s.boundary | to_boundary)

def _steihaug_cg(lm, rhs, tol, maxiter, use_jit, radius):    # today's _cg_core
    xnp, _, _ = get_backend(False, tree_contains_jax(rhs))
    rs0 = lm.geom.inner(rhs, rhs)
    s0 = _CGState(p=cw.corewise_zeros_like(rhs), r=rhs, d=rhs, rs=rs0, i=0, positive=xnp.asarray(True),
                  boundary=xnp.asarray(False), lm=lm, tol2=tol * tol, maxiter=maxiter,
                  radius=xnp.asarray(radius, dtype=xnp.result_type(rs0)))
    s = xwhile(_cg_cond, _cg_body, s0, use_jit)
    return s.p, s.i, s.rs, s.positive, s.boundary
```

**Cost.** A new class name. `positive=True` at the start changes the returned `ok` when CG does not run
(`rs0 ≤ tol²`): today `False`, in the sketch `True`; `newton_cg` reads `ok` only when CG did not converge
(`opt:2406`), so no reported field changes, but `tests/backend/test_optimizers.py` asserts on `_cg_solve`'s tuple
and would need checking. Under eager numpy `xnp.asarray(True)` versus a Python bool: `xwhile` calls
`bool(cond(state))`, fine. Not determined: whether jax's `while_loop` accepts the `int` `i=0` and Python `maxiter`
in a NamedTuple exactly as in today's tuple (it does for tuples; it should for NamedTuples, unverified).

### 3.4 The local model and objective chains

**The mathematics.** The model at x is (F, f, held), and in exact mode also Π g and the curvature data. The
objective at a point is f(x) + ρ(x).

**The code.** `local_model` (`opt:454`, a 70-line docstring) is one statement:

```python
    return _local_model_phases(geom, oracle, batch, x_cores, regularizer, hessian, curvature_damping, frame, centers,
                               None)
```

`_local_model_phases` (`opt:526-576`) is the build: 9 lines of checks, then frame, query, companion, curvature,
with five `_mark`/`_lap` calls between them. It exists so `newton_cg(timing=True)` can split the build into four
phases (`opt:2333`). `_model_gradient` (`opt:778-782`) is `return lm.gradient`. For the objective:
`point_objective` → `_point_objective_parts` (f and ρ as arrays) and `_scored` → `_point_objective_parts`
(the same as host floats with their sum).

**Who needs each layer.**

| Layer | Needed by | Verdict |
|---|---|---|
| `local_model` | users; `_mc_sgd_step`, `_adam_step`, `gradient_descent` | the public name |
| `_local_model_phases` | `newton_cg` only, for four timing phases | an extra opening for an instrument |
| `_model_gradient` | `gradient_descent`, `newton_cg` | a forwarder; the comment that motivates it (`opt:775-777`) is stale |
| `point_objective` | users, every optimizer | public |
| `_point_objective_parts` | `point_objective`, `_scored`: the two terms separately for the record | a unit (f, ρ); name weak |
| `_scored` | `newton_cg` (3 sites): host floats | plumbing; name says nothing |

**Rewrite sketch.** Put the build in `local_model` with a keyword-only clock, and drop the forwarder:

```python
def local_model(geom, oracle, batch, x_cores, regularizer=None, hessian='gauss_newton', curvature_damping=None,
                frame=None, centers=None, *, clock: typ.Optional[_PhaseClock] = None) -> LocalModel:
    """...  ``clock``: newton_cg(timing=True)'s phase clock; None reads no clock and synchronizes nothing."""
    <today's opt:542-576, unchanged>
```

`_model_gradient(lm)` becomes `lm.gradient` at its two sites. `_point_objective_parts` keeps its body under a
name that says what it is (the objective's two terms); `_scored` can stay, renamed for what it returns.

**Cost.** A public signature gains an instrument keyword, which a user would see in the docs. If that is
unwelcome, today's split is the price of the timing feature and is cheap (one opening). Removing
`_model_gradient` changes nothing compiled.

### 3.5 The switch (`hessian='switch'`)

**The mathematics.** In the Gauss-Newton phase each point is built once in exact mode; the step uses the
Gauss-Newton view. After a full step s: e_GN = |Δf − m_GN(s)|, e_N = |Δf − m_GN(s) − ½α²⟨s, Π Lᵀ K_N L Π s⟩|. A
countable row with e_N < τ e_GN (above the rounding floor) is a hit; k consecutive hits switch for good.

**The code.** The rule itself is one contiguous block (`opt:2477-2491`) and reads as the mathematics. The
difficulty is its reach into the rest of the loop: `lm_track` (`2317`, `2336`, `2339`, `2483`, `2519`), the
forcing power (`2390`), `exact or switched` (`2417`), the row's Hessian (`2371`), the converged row's
`switch_fields` (`2380`), the stats keys (`2521-2522`). Seven places read the mode, through five variables
(`hessian`, `exact`, `model_hessian`, `switched`, `row_hessian`).

**Rewrite sketch.** Already in 3.1: the step model's own `is_exact` answers "is this row exact?", so `exact`
and `row_hessian` go, and `2417` becomes `if lm.is_exact`. `lm_track` becomes `lm_exact`, the exact build (set at
every build, `None` in a Gauss-Newton run), which is what it is. The block at `2477-2491` stays as it is.

**Cost.** None to the numbers: `lm.is_exact` is `curvature is not None` (`opt:341`), true for an exact build and
false for `_gauss_newton_view` (`opt:2006`). One fewer concept in the loop.

---

## 4. Habits

1. **An instrument is threaded through the algorithm as statements.** Timing appears as `_mark(clock)` /
   `_lap(clock, ...)` pairs between the mathematical lines (19 calls in `newton_cg`'s loop, 5 in
   `_local_model_phases`), and the history as two separate `NewtonInfo(...)` constructions
   (`opt:2382`, `2501`). *Guide:* an instrument wraps a call (`timed('cg', _cg_solve, ...)`) or sits in one
   block at the end of the step; it does not interleave with the formula.
2. **One definition split between a caller's dispatch and a helper's dispatch, with a flag between them.**
   The reference norm (`opt:2343-2367` with `_resolve_g0_reference(compute=...)`); the padded start's checks
   (`padded_start` calls `_alignment_member` at `opt:1031` for an early error, `_padded_start` calls it again at
   `opt:1065`; `_cone_reference` repeats the lookup with its own message at `opt:1130`). *Guide:* a definition
   with cases is one function whose branches are the cases, in the order the definition states them.
3. **Forwarding layers kept for a reason that left.** `_model_gradient` (`opt:778`, motivated by a compilation
   that never happens), `local_model` → `_local_model_phases` (`opt:522`), `padded_start` → `_padded_start` →
   `_aligned_padded_frame` (`opt:1035`, `1065`). *Guide:* a layer that only forwards must say in its name what it
   adds; if it adds nothing, the caller calls the next layer.
4. **The same mathematics written again with different constants.** The Gauss-Newton Cauchy length ‖g‖²/⟨g, H_GN
   g⟩ three times, with three guards: `gg / max(q, 1e-30 * gg)` (`opt:1222`), `gg / xnp.maximum(q, 1e-30)`
   (`opt:802`), `‖g‖³ / max(q, _TINY)` (`opt:1896`, the radius). Armijo backtracking twice: 50 halvings with
   `f − c α ‖g‖²` (`opt:1225-1232`), 40 with `f + c α gᵀp` (`opt:2430-2441`). The CG cost per iteration twice
   (`opt:1677-1679`, `disp:401-405`). *Guide:* one formula, one function; a different constant is an argument.
5. **The same question answered by several variables.** The Hessian mode (3.5); `stop_now` with `stop_reason`;
   `cg_hit`, `cg_boundary`, `on_boundary` (`opt:2401-2407`, the last one changed by the fallback at `2414`).
   *Guide:* derive a fact from the object that holds it (`lm.is_exact`) rather than carrying a copy.

## 5. Models

- **`_mc_sgd_step`, `_adam_step`** (`opt:785-829`): build the model on the draw, gradient, the update, retract.
  Each is its formula in 5-8 lines, module-level for jit, no instrument.
- **`LocalModel.gradient`, `hvp`, `gn_quadratic`** (`opt:373-412`): each method is the formula in its trailing
  comment (`g = Π Jᵀ(M r) (+ g_R)`, `H p = Π Jᵀ M J Π p (+ H_R p)`), one query, one projection.
- **`_cg_body`** (`opt:1363-1399`): Steihaug's iteration, branch-free so one body serves eager and jit; its
  docstring states the three cases. Only the state tuple is in the way.
- **`gradient_descent`'s loop** (`opt:1205-1237`): reads as the algorithm (model, g, stop test, Cauchy
  α, Armijo, accept), apart from the eight lines of the reference.
- **The trust-region update** (`opt:2460-2472`): ρ, accept, shrink or expand, the two floors, with the
  constants named at `opt:1812-1819` with their meanings.
- **`_initial_radius`, `_switch_sample`, `_zero_reference_gnorm`**: one-caller helpers that are mathematical
  units, named and documented as such.
- **`optimizer_display.py`** is out of the algorithm's way: `newton_cg` only builds a `NewtonInfo` and calls
  `callback(info)`; all formatting is in the other module, as pure functions (`format_newton_iter`) and one
  callback builder. Within it, `_format_header` reads as a list of segments, each its own small function.

## 6. Deviations from a clean specification

- **The objective at x is held in two forms.** `lm.f` (the frame route, `opt:563-565`) and `scored` (the point
  route, `opt:2345`, carried at `2520`). The step control compares `scored`; the floor's dtype and the display
  read `lm.f` (`opt:2311-2315` explains it). Two values of one mathematical quantity, equal to rounding.
- **`adam` and `mc_sgd` build a full local model to read the gradient.** `local_model` queries `f`
  (`opt:565`) to fill `held`; `_adam_step` never reads `f` (`opt:822-829`).
- **Armijo has 50 halvings in `gradient_descent` and 40 in `newton_cg`** (`opt:1225`, `2430`); the docstring of
  `gradient_descent` says "as in newton_cg" (`opt:1182`).
- **`ok` in CG means two things**: initialized to "not yet converged" (`opt:1427`), updated to "the last
  curvature was positive" (`opt:1399`).
- **The jit-engaged test is written twice**: `_jit_engaged` (`opt:751`: x₀ and every batch leaf are jax) and
  `_cg_solve`'s own `use_jit and jax_available and tree_contains_jax(rhs)` (`opt:1442`).
- **The display keeps two table layouts for compatibility.** `_format_matrix` is "the 2026.5.0 table"
  (`disp:97`) for ≤ 1 jet variable and `_format_columns` (`disp:133`) the general one; `_step_segment` keeps
  "the 2026.2.0 text, byte for byte" (`disp:219`). Compatibility with earlier versions is don't-care, so the
  general layout could serve every case; whether the old layout is also the better one to read at ≤ 1 jet
  variable is the maintainer's call (it puts modes in rows and orders in columns, which `_format_columns`
  does too with `lead = 1`).
- **The display defends against its own record type**: `getattr(info, 'cg_boundary', None)` and similar
  (`disp:213`, `221-222`, `232`, `249-252`, `269`, `283`, `535`, `668`, `682-684`) on fields that `NewtonInfo`
  always has (`opt:1746-1788`).
- **Private names used across modules**: `bopt._newton_scalar_record` in the display (`disp:674`),
  `bopt._gauss_newton_view` in the frontend (`fitting.py:940`), `_cg_solve` in tests.
- **The display's rejected-trial reuse** (`disp:637`, `662-669`) is a mutable cache to save one query per
  rejected row.
- **Stale text**: `opt:775-777` (phases "compiled as one program"); `disp:316` (`Problem.local_model`).

## 7. Not determined

- Whether `_jitted(_cg_core)` around a `lax.while_loop` buys anything over `xwhile`'s own `while_loop` alone
  (it compiles the setup too, and fixes the cache key to the model's treedef). If not, `_cg_solve` and `_cg_core`
  could be one function; I did not measure.
- Whether a jax `while_loop` takes a `NamedTuple` state with `i=0` as an `int` exactly as the tuple (3.3).
- Whether the `timed` wrapper keeps `PhaseSeconds.remainder` identical: today time between a `_lap` and the next
  `_mark` goes to the remainder; with `timed` the same holds, but I did not trace every gap (for example `-g` at
  `opt:2393`, which today is charged to the next phase that waits, per the docstring at `opt:2211`).
- Whether a reader would rather keep iteration 0 (the reference norm and the start's objective) inside the loop,
  as the timing records require today, or move it before the loop and accept that its seconds move from row 0
  to `setup`.
