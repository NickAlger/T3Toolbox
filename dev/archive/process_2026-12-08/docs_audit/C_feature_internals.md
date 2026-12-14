# Docs audit C: feature internals (docs/contributor/)

Audited 2026-12-06 on `graded-messages` at f684a052, against `CLAUDE.md` (the aims rewrite of 2026-12-05) and the
code under `t3toolbox/`. Kinds: **[1]** internal contradiction, **[2]** doc against code (marked *stale name* when
the statement still holds, *false* when it does not), **[3]** against an aim in `CLAUDE.md`, **[4]** tone. Also
noted: **[H]** history, dates, slice/decision labels, reviewer-facing argument; **[D]** references a reader cannot
follow (`dev/`). Line numbers are the page's as of this commit.

---

## batching_internals.md (161 lines) — substantial rewrite, or fold into contractions_internals and delete

Overall: about 80% of the page is the history of the named-contraction toolkit that the interpreter replaced in
2026-07 (the two "failure eras", the fusion/sharding measurements, the un-rejection). What still describes the
library today: the duty to record a new string in `HISTORICAL` (already stated, better, in
`contractions_internals.md` §9), the any-axis sharding invariant and its compiled test (already in
`contractions_internals.md` §8 and `batching_and_stacking.md` l.248-253), the W/K/C letter rationale (already in
`batching_and_stacking.md` l.89), and the frame-as-leaf rationale (in `batching_and_stacking.md` §7 and
`numerical_contract_catalog.md`). Inbound links to keep working or redirect: `batching_and_stacking.md` l.7 and
l.253, `grouped_contractions.md` l.223, `glossary.md` l.688 (anchor `#decision-history`),
`contractions_internals.md` l.7 and l.178, `backend/base/contractions.py` l.38.

- **l.71-72** "Tests are RNG-order sensitive (one global seed at import) — a bug class we hit." [1][2 false]
  Contradicts `CLAUDE.md` ("seeded per test and independent of order"); tests seed in `setUp`. Delete the bullet.
- **l.63-67** "`_apply_transpose_adjoint` in `backend/sampling/apply.py`, reused by
  `tv_entries_transpose_from_sweep`" [2 stale name] Neither exists; the K-stacked residual is now taken by
  `apply.tv_apply_transpose` / `entries.tv_entries_transpose` (shape `F+W+[K]+C`). Replace the names, drop
  "Build history: `dev/archive/apply_entries_handoff.md`" [D], or delete the bullet with the rest of the history.
- **l.7-44** "The interpreter era (2026-07-17)…", "The two failure eras this design closes (recorded, because the
  instincts recur)", "*A type error, morally speaking* (Nick, 2026-07-15)" [H][3] History of removed code; per
  `CLAUDE.md` it belongs in release notes. Delete; the obligation in l.19-28 is `contractions_internals.md` §9.
- **l.46-56** "Why the letters W/K/C… Before the rename they were F/V/G…"; "The map-over-K plan was reversed" [H]
  The first is already in `batching_and_stacking.md` l.89 (one home); the second is history. Delete both.
- **l.57-62** frame-as-aux → frame-as-leaf, "Full story: `dev/archive/safe_unsafe_mode_plan.md`" [H][D] If kept,
  state it as a present fact ("the frame is a pytree leaf, so a frame change does not recompile; the same-frame
  guard is numerical") and drop the `dev/` link; `glossary.md` l.688 links here for it.
- **l.74-76** "Everything follows the modern conventions now… The old `wt3_*` weighted layer… was deleted" [H] Delete.
- **l.78-155** the sharding section: "Current state" (l.80-86) is the only present-tense part and repeats
  `contractions_internals.md` §8. The rest (the flatten arithmetic, the four-level table, "built 2026-07-16 for the
  named toolkit; superseded", "Four hand-maintained inventories… were found wrong", the residue and its
  "un-rejection", the Nick quotes, the `dev/archive/OPEN_QUESTION_…` link [D]) is history. If the maintainer wants
  the measurements kept as evidence for "keep the sharding test compiled", move a three-line summary under
  `contractions_internals.md` §8 and delete the rest.
- **l.159-161** "update all of them… if you find yourself wanting to break frame-inner, re-read the user doc's §3
  first" [4] `CLAUDE.md` ("A change to a convention reaches far") now carries the advice. Delete, or one sentence:
  "A change to a stacking convention also changes `batching_and_stacking.md`; §3 there gives the reason for
  frame-inner."

## contractions_internals.md (205 lines) — light edit (about 15 lines), plus one decision (jet_contract)

Accurate on the mechanism: every function it names exists in `backend/base/contractions.py` and behaves as
described (cache key, exact `Fraction` solve, co-travel runs, letter pool, pairwise path on the grouped string).

- **l.189-192** "the table holds **123** strings today, the rest lean-jet scan steps" [2 false] `HISTORICAL` in
  `tests/test_contractions_interpreter.py` has 292 entries. Drop the count ("…the rest were added as call sites
  appeared") so it cannot drift again.
- **l.180-196** "The five lines of evidence" [2 false] The test module now lists six: the sixth is
  `TestJetContractDerivedStrings` (every string `jet_contract` hands `contract` is valid, carries every group
  length, and matches the definition). Add it as item 6.
- **whole page** no mention of `jet_contract` [3] `CLAUDE.md` names it as one of the three interpreters, and no
  docs page describes its internals (`grouped_contractions.md` does not mention it; only `glossary.md` and
  `naming_conventions.md` do). Decision for the maintainer: add a short section here (the jet group `P`, how it
  calls `contract` one coefficient at a time, its test file `tests/test_jet_contract.py`), or a sibling page.
- **l.135-136** "see the comment block above `_grouped_einsum`" [2 stale name] `_grouped_einsum` is dead code (no
  caller; `contract` calls `xnp.einsum` itself), and its comment block says "Every grouped contraction below routes
  its einsum through `_grouped_einsum`", which is false. Say "the dispatcher comment block in `contractions.py`".
  (Code side, not this audit's edit: delete `_grouped_einsum` and fix the comment.)
- **l.5-7, l.178** "the design history… is [`batching_internals`]"; "The history and the measurements are in
  [`batching_internals`]" [H] Adjust when batching_internals is cut; link to release notes or drop.
- **l.92** "(the old named-toolkit rule… now mechanical)"; **l.126-128** "(This is why the interpreter measured
  slightly *faster* than the old flatten-based bodies…)"; **l.147-148** "it reproduces exactly the paths the named
  functions used, so the migration changed no numpy contraction orders"; **l.159-162** "the old bodies raised
  there, so this is a strict widening"; **l.190-192** "the 104 seeded entries came from the deleted named
  functions'…" [H] Each is a comparison with removed code. Delete the parentheticals; in l.159-162 keep "a size-1
  group axis broadcasts, as in einsum (documented in `contract`)".
- **l.137-139** "(measured up to ~55× slower on the jet combines)" [H] The `trs` jet combines it measured are gone
  (no binomial tensor remains in the library). Say "much slower on multi-operand contractions" or drop the figure.
- **l.199-200** "(four hand-maintained inventories of the old module were found wrong; that lesson is
  load-bearing)" [H][4] Keep "so there is no inventory to maintain"; drop the rest.

## curvature_internals.md (351 lines) — substantial rewrite (about 120 lines)

The mathematics (formula, lift, damping, zero-point frame, tied lift, gauge check, trust region) still describes the
code, with renames. What is gone is the plumbing it was written against: `SamplingKind` (now the oracle's `Kp`
output, `LeastSquaresOracle.query(..., want=('Kp',))`), `Problem.local_model` (now the function
`optimizers.local_model(geom, oracle, batch, x_cores, hessian='exact')`), the hand-written two-hole kernels (now
rows of the sampling engine's declared graph: `xi_dot`, `mu_tilde_dot`, … `Kp` in `sampling_variables.py`, steps in
`sampling_steps.py`), the `_derivatives` / `_from_sweep` variants (jets via `order=`; `held=`), and W-chunking
(removed: `chunk_size` is accepted and dropped). Roughly: §§ "The formula", "The lift", "The canonical zero-point
frame", "The operand-scaled gauge check", "The trust region" survive with renames (~150 lines); "The two-hole
sweep" survives only in its oracle paragraph and the product-rule principle (~20 of ~55 lines); the facts table
and the memory paragraph are partly stale and partly process history.

- **l.31** "`t3_<kind>_corewise[_derivatives]_hessian[_from_sweep]`; `SamplingKind.corewise_hessian`" [2 stale
  name] Now `t3_{probe,apply,entries}_corewise_hessian` and `ut3_*` twins (`backend/sampling/`), each one engine call
  wanting `Kp`; in a fit, the oracle's `Kp`. Replace the row's code cell.
- **l.33** "`Problem.local_model(hessian='exact')`" [2 stale name] → `optimizers.local_model(..., hessian='exact')`.
- **l.37-41** "is four calls, each a geometry or kind member: … `k = kind.corewise_hessian(θ̂, residual, sample,
  frame, sweep, base_point)`" [2 stale name] Now `geom.lift`, one `oracle.query(..., ('JtJp','Kp'), core_directions=θ̂)`
  (shared with the Gauss-Newton product), `geom.tangential_curvature`, `geom.lift_transpose`
  (`LocalModel.hvp` / `_curvature_from`). Rewrite the sentence with these names; "imports no T3 module" still holds.
- **l.18, l.35** `ω²` [2 stale name] The code's weight is the data metric `M = γ·block_weight²·full_weight²`
  (`LocalModel` docstring). Write `M` (or say ω is the product of the two weights).
- **l.85-87** "Each kernel is hand-written as the product rule of the Gauss-Newton scan bodies it differentiates,
  never as autodiff and never through the T3-SVD" [2 partly stale][4] The principle survives as the engine's dot
  steps. Restate: "The curvature variables are the product rule of the Gauss-Newton recurrences, written as rows of
  the engine's graph (the `*_dot` rows); autodiff and the T3-SVD are used only as test oracles."
- **l.98-105** "The two-index-jet rule (the derivative kinds)… jet axis `t` (length `order + 1`)… `build_input_jets(
  compute_xi(Ḃ, ww), compute_xi(Ḃ, pp))`… Layout: companion arrays" [2 stale name] No derivative kinds; jets are
  multi-variable (`order` a tuple, `F = tuple(n+1…)`); `build_input_jets`, `compute_xi` gone. The layout point
  survives as the engine's `carries_K` column (dotted rows carry `K`, plain rows do not). Reduce to two sentences in
  those terms.
- **l.107-116** "The dotted kernels are recurrences (Nick 2026-10-27, superseding…). The hard rule for every
  production kernel… never a dense binomial (`trs`) tensor… `_adj_tilde_step`… `_adj_prop_tangent`…
  `tests/_jet_trs_twins.py`" [2 false: names and file gone][H][4] No `trs` tensor or these functions remain;
  jets multiply through `jet_contract`. Delete the paragraph; if the advice is still wanted, one line: "jet products
  go through `jet_contract`, which never forms a binomial tensor".
- **l.118-123** "The factored assembly… 6 instead of 9… The assemblies are `W`-chunked through `_wchunked_sum`" [2
  false] `_wchunked_sum` and all W-chunking are gone. Delete the paragraph (the measurement belongs to removed
  code).
- **l.125-131** "The T/S transforms… The shipped kernels do not use them: the default is recompute… `xi`/`mu` are
  reused from the model sweep, `ν` is re-swept through `G`" [2 partly stale] The transforms are mathematics
  (keep one sentence and the deferred link); "reused from the model sweep" is now "held variables" (`held=`). Trim to
  three lines.
- **l.133-137** T3-to-T3 term: names exist (`t3_inner_product_corewise_transpose`, `tt_zipper_tangent_*`).
  "(moved from `tv_operations` to `t3_linalg`; `tv_project_t3_onto_tangent_space` gauges it, bit-identical)" [H]
  Drop the parenthesis's "moved from".
- **l.141-145** "Misfit gradient once (M2)… `Problem.local_model` computes…" [2 stale name][H] → `local_model`;
  drop "(M2)". The statement holds (`CurvatureState.misfit_gradient`).
- **l.147-153** "The companion pytree rule (M3)" [H] Drop "(M3)"; the facts hold (`partition_static`,
  `StaticSkeleton`, registrations in `geometry.py`, `fv_operations.py`, `optimizers.py`).
- **l.155-167** Gauss-Newton view: "frame, sweep, residual, companion and regularizer shared"; "(a test counts the
  `kind.transpose` calls)"; "M2", "M3" [2 stale name][H] Fields are now `frame, centers, held, f, curvature,
  regularizer`; the count is of oracle queries. Replace the field list, drop the labels; the "(measured: two on a
  cold firing run…)" parenthesis is evidence, keep or move to `verification_records.md`.
- **l.169-176** θ̂ masking: "The uniform kinds' `corewise_hessian` masks θ and θ̂ with the masks of the frame it is
  handed (`frame_data[5]`…) — not `self.masks`… and re-masks the output (the rule: every uniform transpose returns
  clean padding). Garbage here means **finite** garbage: NaN leaks library-wide because masks multiply" [2 stale
  name][3] The fact survives (the geometry's `_uniform_point` hands the engine the base point with the frame's
  `(down, left)` masks; the point's own masks are a superset at TT slack). "The rule: every uniform transpose returns
  clean padding" is one of the padding rules withdrawn on 2026-12-06; the NaN sentence restates a padding promise
  `CLAUDE.md` now lists as a known rough edge. Rewrite: "Masking the direction is load-bearing… (2.6e3). The
  uniform base point carries the frame's (down, left) masks, not the point's own, which are a superset at TT slack
  (`geometry._uniform_point`)." Delete the output-padding clause and the NaN sentence.
- **l.183** "The manifold `d = 1` geometry's `curvature_precompute` returns `None` purely as a cost shortcut" — fine.
- **l.257-263** the uniform padded `s_g` mask [3] Same fact, with the same survey numbers, as
  `sharing_internals.md` l.155-165. One home: keep it in sharing_internals (it is the shared companion's) and link
  from here in one line. Note also `eps·max(Σ nU_i, nD)` here vs `eps·max(Σ_i nU_i, n_g)` there for the same clip
  [1, naming]: use one symbol (the code uses both: `ufv_operations.py` l.639 `nD`, `sharing.py` l.653 `n_g`).
- **l.264-265** "its exact Hessian is the per-group mean of the plain one (`project_mean(K θ̂)`)" [2 stale name]
  No `project_mean`; it is the shared corewise geometry's `project` (per-group mean). Say so.
- **l.308-311** "Numbers from the writer/critic verification scripts and the slice measurements" [H] Process
  language. Say "Measurements behind the design (evidence: `verification_records.md`)".
- **Facts table l.313-344** [H][2] Rows about removed code or process: l.316 "**one unseeded draw** (the legacy
  stream was never seeded)… irreproducible"; l.320 "the old uniform corewise GN Hessian left 2.7e5 in padded
  boundary slots | fixed (clean padding)" and l.343 "uniform transposes' padded output reached 3e12; re-masked it is
  0" (padding hygiene, withdrawn [3]); l.324 "(the first build: 4.4e-16…)"; l.330 "the plan's restart template";
  l.337 "the critic harness row for row"; l.342 the factored-assembly and "after the recurrence conversion" ratios
  (old kernels); l.344 the grouped-string / `AXIS_SIZE` / import-graph row (not about curvature). Delete these rows;
  keep the mathematical and convergence rows (l.315, 318, 322-323, 325-329, 331-336, 338-341), re-measured if the
  engine changed them.
- **l.346-351** "with `estimate_chunk_size(hessian='exact')`… the running chunked program… unchunked, the exact
  two-holes peak at…" [2 false] No chunking or `estimate_chunk_size` exists. Delete the paragraph, or re-measure the
  engine's memory and compile time and state that.

## fitting_internals.md (148 lines) — substantial rewrite (about 70 lines)

The page describes the fitting layer before the oracle: it names `Problem` and kinds throughout and never mentions
the `Oracle` protocol / `LeastSquaresOracle` / `LeastSquaresBatch`, which `CLAUDE.md` names as the layer's
abstraction ("an optimizer… speaks to a geometry… and an oracle"). Survives: Backend-first (l.8-14; linked from
`t3toolbox/optimizers.py`), the regularizer design (l.51-78, with fixes; anchor "The base point as a tangent" is
linked from `regularization.py`), the deferred list (with fixes; `deferred_and_rejected.md` l.156 points here for it).

- **whole page** no section on the oracle [3] Decision for the maintainer: give the oracle's design reasons a home
  here (what `query` / `want` / `held` are for and why the optimizer never reads the batch), or declare the
  `Oracle` docstring in `backend/optimization/optimizers.py` the home and link it from the top of this page.
- **l.96-99** "`mc_sgd`/`adam` scale the reg by `min(batch,n)/n` per step (the generic `_ScaledRegularizer`
  wrapper)" [2 false] `_ScaledRegularizer` is gone. The drawn batch's misfit is scaled up by
  `minibatch_scale = n/b` (an estimate of the full batch), and "the optimizers add the regularizer unscaled"
  (`Oracle` docstring, `optimizers.py` l.201-203). Rewrite the paragraph to that. (Outside this set:
  `fitting_and_optimization.md` l.493 states the old `batch/n` scaling too.)
- **l.80-86** "`value(x)` rides the retraction's orthogonality… `‖x‖_HS = ‖x.tt_cores[-1]‖` — one core norm, no
  re-orthogonalization… 'Read the last core' is correct *only* for a left-orthogonal input — a numerical
  precondition… the backend `value` is check-free" [2 false] `ManifoldGeometryOps.point_norm_sq` now
  left-orthogonalizes first and is "exact for ANY point" (`geometry.py` l.378-386); the fast path for a known
  left-orthogonal point is `t3_left_orthogonal_norm_sq`. Replace the paragraph with that one fact.
- **l.129-133** "`already_left_orthogonal` retraction amortization… Surfaced by the reg `value(x)` design, which
  relies on the same left-orthogonality" [2 false (the reason)] Keep the deferred idea; drop the last sentence.
- **l.16-28** adjoint-state vs scatter: "stores only `(xi,mu)`… This is why probe's precompute is full and
  apply/entries' is lean" [2 partly stale] The choice survives in the engine (the apply kind's adjoint is seeded on
  the ones closing bond `d`, `sampling_variables.py` l.151-160), but "precompute full/lean" describes the removed
  precompute. Keep the reason (memory on `W`), restate the mechanism in engine terms or link to the engine's module
  docstring; delete "This is why probe's precompute…".
- **l.30-37** numpy/jax einsum dispatch via `_grouped_einsum` [2 stale name][3] Dead function; and the section
  repeats `contractions_internals.md` §6 (one home). Delete the section; one line linking §6 if wanted.
- **l.41-43** "Geometry as a bundle… `Problem` (today `fitting.LocalModel` /
  `backend.optimization.optimizers.Problem`)… (six classes collapsed to one model + two geometries)" [2 stale
  name][H] No `Problem`. State today's fact: "optimizers are written once against a geometry and an oracle", drop
  the collapse history.
- **l.44-46** "The `precompute` / `*_from_sweep` split is deliberately named and public" [2 false] The sampling
  functions have no `_from_sweep` variants now; reuse at a frame is `sampling_variables(..., held=...)`. Only
  `t3_inner_product_corewise_hessian_from_sweep` remains. Rewrite to `held=` or delete.
- **l.47-49** and **l.112-113** order-slicing is said twice [3] Keep it once, in the deferred list.
- **l.53-54** "folded into the backend `optimizers.LocalModel`… and `Problem.objective`" [2 stale name] →
  `point_objective`.
- **l.88-94** "Design rule: the regularizer routes **only** through mask-aware primitives… never indexes raw
  supercores… Tested with large-finite garbage padding" [4] The underlying fact is a real invariant (a reduction must
  not read padding, or the real value changes). Phrase as fact and reason: "The regularizer reads the point only
  through `geom.inner` / `geom.project`, which mask, so its value does not depend on the padding."
- **l.106-109** "see `dev/archive/optimizers_plan.md` §7"; **l.115** "`dev/archive/optimizers_plan.md` §10" [D]
  State the defaults inline (already done in l.108-109) and drop the references.
- **l.114-115** "The example pass… the hidden hooks (`gn_hessian`, `gn_quadratic`, `corewise_map`)" [H] An
  internal to-do, not a deferred feature. Move to `dev/HANDOFF.md` or delete.
- **l.116-117** "reachable at the backend level (`sum_over_probes=False`; sum two local models)" [2 stale name]
  `sum_over_samples`; and with the oracle a multi-source fit is a user `Oracle`. Rewrite the reachability clause.
- **l.120-121** "Drops in with **no** change to `Problem`/`backend.optimization.optimizers.LocalModel`/optimizers/kinds
  — the payoff of designing the protocol now" [2 stale name][H] → "no change to `local_model`, `LocalModel`, the
  optimizers or the oracle"; drop "the payoff…".
- **l.135-148** "Plans and research pointers": six `dev/archive/` files [D][H] Delete the section; keep the
  research-repo sentence (l.146-148) as one line if wanted.

## sharing_internals.md (195 lines) — light-to-moderate edit (about 40 lines)

Accurate on the mathematics and mostly on the code (`SharedFrameData`, `tt_zipper_right_to_left`, the `Cxi` local,
drift-form means, `compute_raw_sweep_ranks(sharing=)`, `ufv_tied_lift_factors`, the end-to-end test all exist).

- **l.130-133** "`Problem.local_model` computes the aux **once per Newton step** (the `sweep` pattern)… the frontend
  models mirror it as a `geometry_aux` **leaf**" [2 stale name] → `optimizers.local_model` computes
  `geom_aux = geom.precompute(frame)` (a leaf of the backend `LocalModel`, which the frontend model wraps); "the
  `sweep` pattern" → "like the oracle's `held`". Also "The sanctioned (breaking) protocol extension" [H]: drop
  "sanctioned (breaking)".
- **l.155-160** "So the consumers do not trust the padding: the tied projection re-masks its output" [3] Output
  re-masking is one of the withdrawn padding promises. Keep the input-side facts (the uniform tied lift zeroes its
  filter on padded levels by the masks, clips at real dimensions, `lift_sigma_min` reads real levels); drop "the
  tied projection re-masks its output".
- **l.155-165** vs `curvature_internals.md` l.257-263 [3] Same fact twice; make this the home (see curvature).
- **l.29-35** "**History (2026-08-22 review):** the first design re-ran `tt_right_orthogonalize(…)`… silently 30%
  off" [H] The present-tense reason is already in l.24-29 ("gauge-consistent… whatever built the frame"; "a re-SVD
  would face sign hazards"). Delete the History paragraph; also the table row l.47 ("the former design").
- **l.53-56** "One principle, two formulas (the revised decision)… The original plan had one post-pass for both
  geometries. Wrong — the review revised it" [H][4] Start at "Each geometry projects onto its tied subspace in its
  metric on its coordinates."; retitle "One principle, two formulas".
- **l.84-86** "An earlier pre-truncation… caused a double-truncation… and was removed" [H] Delete the sentence.
- **l.117-124** "with the warm start as the reference the fit stalled… (observed during the 2026-08 build). Through
  2026.2.0 the fix was to pin `g0norm_newton`…; since 2026.3.0 the default… now runs on the default" [H] Keep: "The
  continuation loop needs a Newton reference that is not the warm start's deflated gradient; the default
  `g0_reference` is the zero tensor at the canonical zero-point frame (one Haar factor per group), so it is exactly
  tied (`test_end_to_end_continuation_reaches_true_shared_ranks`)." Delete the rest.
- **l.148** "(since 2026-08-22; the opposite of the original rule)"; **l.150-154** "The original re-sweep design had
  to see the arrays *as stored*…"; **l.155** "(2026.3.0)" [H] Delete these clauses; the present design stands alone.
- **l.190-195** "The regularizer used to recompute the companion… mis-scoped… it is **fixed**" [H] Keep the present
  fact ("`Regularizer.gradient`/`hessian`/`quadratic` take `aux=`; the models pass the stored companion"); delete the
  story.
- **l.6-7** "the math derivations live in the maintainers' working notes ([`../shared_t3_math.tex`]…)" [1] The note
  is a published file in `docs/` (and the user doc links it); call it "the derivation note".
- **l.15, l.22, l.36** headings "recompute by zipper, never retain, never re-SVD", "never stored", "never a
  Cholesky/Gram" [4] Each has its reason beside it, so they read as decisions, not laws; optional: "computed by
  zipper on demand (not stored, not re-SVD'd)".
- **l.3-5** "the choices that were revised during design review… the uniform-mirror lessons"; **l.146** "Two lessons
  that cost real debugging" [H][4] Reword to the page's present subject ("design reasons for…").

## weighted_internals.md (244 lines) — light-to-moderate edit (about 50 lines)

The design reasons (two classes, metric on the variations, batch with the frame, garbage-transparent absorb, gappy
masks, the one uniform precondition, placements) match the code (`fv_absorb_weights`, `fv_weights_consistent`,
`check_fw_pair`, `prefix_mask`, `require_concrete_masks`, `ufv_weighted_norm` in `utv_operations`, no `ut3_mult`).

- **l.238** "**Backend `ut3_norm` / `ut3_inner` twins** — see deferred" (under "What's deferred") [2 false] Both
  exist in `backend/algebra/ut3_linalg.py` (l.251, l.269); `deferred_and_rejected.md` l.178 marks them built
  2026-08-22. Delete the bullet.
- **l.112-113** "`backend/algebra/ut3_operations.py` does not import the masking layer at all" [2 false] It imports
  `ut3_masking` for `ut3_squash_tails` (l.22, l.84). Say "the weighting functions call no masking function".
- **l.109-110** blockquote "**Weighting code never calls a `*_apply_masks` / `*_make_masks` function.**" [4] An
  instruction that became a law. The reason is given right above (masks are structure, weights are parameters).
  Reword as a description: "The weighting functions call no masking function; where the mechanics coincide they
  share a neutral helper (`prefix_mask`)." and drop the quote-box.
- **l.3-5** "most of what is worth preserving is *why a tempting alternative is wrong*, plus three corrections the
  builds made to their own plans" [H][4] Replace with one sentence of what the page answers.
- **l.25-39** "The tangent weight is a METRIC (the design change that caught us out)… The first design absorbed…
  It shipped as the opposite… If you find a note describing that path, it is pre-change." [H][4] Keep the reason
  (l.31-33 and "the frame stays orthonormal, so the weighted norm is the corewise norm of the scaled variations — no
  doubled tensor"); delete the first-design narrative and the last sentence. Retitle "The tangent weight is a metric".
- **l.43, l.50-60** "This is the subtlety, and it is the one that actually bit… At the design change… It survived
  because the tests only ever built K+C weights… Fixed 2026-07-15" [H] Keep the table (l.45-48) and one line of
  consequence ("so `fv_weights_consistent` accepts a `C`-stacked weight with a `K + C` stack of variations"); delete
  the story. (`CLAUDE.md`'s table row points here for exactly this fact, so keep it prominent.)
- **l.89-91** "The pre-build plan asserted… True of norm/inner; **false of absorb**, and the claim is load-bearing
  enough that a reader would implement a pointless entry-mask against it" [H][4] Start the section at l.93
  ("`absorb` is a pointwise scale…").
- **l.124-129** the parenthetical "(That move also surfaced a real gap, since fixed…)" [H] Keep one fact if wanted
  ("every uniform conversion and mask application calls `require_concrete_masks`; `TestTracedMaskGuard` covers
  them"); delete the story.
- **l.131-150** "`reciprocal` must guard the padding" [4][3-adjacent] The behaviour is real and the reason is about
  real values (masking multiplies, so `inf` padding becomes `nan` in real reductions; consistent with the "fill
  must be finite" line of `uniform_equivalence_contract.md`). But `CLAUDE.md` now says nothing is promised about
  padding and lists nan/inf failures as a known rough edge. State it as what the code does and why, not as a rule:
  title "`reciprocal` keeps the padding finite"; "must" → "does", and "a uniform weight **must** carry masks" →
  "this is why a uniform weight carries masks".
- **l.145** "**Real-slot zeros are deliberately NOT guarded.**" [4] Plain case suffices: "Real-slot zeros are not
  guarded…".
- **l.154-155** "The pre-build plan billed these as 'the hard ones'… **Wrong** — and worth correcting" [H][4]
  Delete; start at "Treat the mask as another weight".
- **l.171-172** "The ragged build hit exactly this." [H] Delete.
- **l.240-244** "Build records: `dev/archive/weighted_layer_design.md`… `uniform_weighting_design.md`" [D][H] Delete
  the section.

## t3svd_design_rationale.md (98 lines) — light edit (about 10 lines), plus one decision

Correct against the code (`t3svd` left-orthogonal, raw sweep ranks; `rank_adjustment_sweep(direction)`; uniform has
no `rtol`/`atol`; `assume_orthogonal`).

- **l.64-65, l.76-80** "The opposite-orthogonality **precondition is not enforced**… We keep the precondition
  required and not-enforced" [3] On the uniform layer the wrong direction is **lossy** (l.73-74: "it discards real
  content"), i.e. the result is wrong without the property. `CLAUDE.md` § Errors and checks: such a precondition is
  checked in safe mode in the frontend. The frontend `UniformTuckerTensorTrain.rank_adjustment_sweep` checks only
  the sharing tie, and `numerical_contract_catalog.md` does not list this op. Decision for the maintainer (see
  summary); the page must then either state the exception and its reason (the check costs as much as
  orthogonalizing) or describe the new check. Same question, weaker, for `assume_orthogonal=True` (l.84-86).
- **l.5** "read it before 'fixing' `t3svd` to return minimal ranks again" [4] → "Read it before changing what
  `t3svd` returns."
- **l.10-16** "The starting point: `t3svd` was doing too much. The first version of the fix… folded a rank
  re-tightening pass into `t3svd`…" [H] The reasoning needs one sentence of setup ("Re-tightening inside `t3svd`
  would make the output gauge depend on whether a cap orphaned a rank:"); the rest of the section and "We asked" /
  "We chose" (l.26, l.38, l.62) can stay as the argument of a design note, lightly reworded to present tense.
- **l.89-90** "It rounds via `t3svd`, so its output is now correct" [H] Drop "now".
- **l.97-98** "`backend/algebra/t3_svd.py` (`t3svd`, `rank_adjustment_sweep`)" [2 stale name] The backend function
  is `t3_rank_adjustment_sweep` (`rank_adjustment_sweep` is the frontend method).

## t3svd_verification.md (125 lines) — light edit (about 10 lines)

The structure (accuracy at the chosen ranks, rank bound at the original tensor's ranks, keep them decoupled) is
right and matches the tests. The rank rule it states is not the code's.

- **l.68-70, l.84, l.90, l.97-107** the Claim, the proof and Algorithm 2 count `#{ j : σ_j ≥ τ }` (a per-value
  threshold) [2 false] `linalg.truncated_svd` uses the tail-Frobenius rule: it keeps
  `#{ j : ‖σ_{j:}‖₂ ≥ τ }` with `τ = max(atol, rtol·‖σ‖₂)` (`linalg.py` l.215-220; its docstring was corrected to
  say so in 793248bb, this note was not), and the
  tests count the same tails (`test_tucker_tensor_train.py` l.2600-2601, l.2941-2942). Replace `σ_j` by the tail
  norm `‖σ_{j:}‖` in the Claim, in l.84 ("The routine chooses r̂_k = #{ j : ‖σ_{j:}(unfold_k(C_k))‖ ≥ τ_k }"), in
  the chain l.90, and in Algorithm 2's two `#{…}` lines; add one line to the Lemma: since each `σ_j` contracts under
  projection, each tail norm `‖σ_{j:}‖` does too. The proof is otherwise unchanged.
- **l.125** test references exist. Nothing else to change.

## ambient_derivative_transpose_note.md (128 lines) — largely stale in framing; decision needed

Its subject is still unbuilt: the ambient transposes (`t3_{probe,apply,entries}_ambient_transpose`) take plain
vectors, no jets. But the page is written for the removed derivative API, so only the mathematics of §2-§4
(~45 lines) survives, and only as a special case.

- **l.3-8** "Status: DEFERRED… The symmetric-derivative work (branch `probe-derivatives`) mirrors the probing surface
  with derivative versions…" [2 false][H] There are no `*_derivatives` functions or methods; derivatives are jets
  (`order=` tuple, input jets `F_in_i+W+(Ni,)`, `jets.affine_jet`). Rewrite the opening: "The ambient transpose of a
  jet-valued sampling (input jets of shape `F_in`) is not built; this note records its mathematics."
- **l.10-15** "`dev/archive/derivatives_mirror_plan.md`"; "Backend home if built: `backend/sampling_derivatives.py`"
  [D][2 false] Drop the `dev/` link; the home would be `backend/sampling/` beside the plain ambient transposes.
- **l.35-63** "`Mₜ := t!·[sᵗ] ⊗ⱼ(wⱼ + s pⱼ)`", "`Tᵀ = Σₜ c⁽ᵗ⁾ · t! · [sᵗ]…`" [2 false (normalization)] The library
  works in Taylor coefficients everywhere (`jets.py` docstring: "No fitting function… has a keyword for derivative
  data"); a jet slot is `[sᵗ]`, not `t!·[sᵗ]`. Drop the `t!` factors (or say the formulas are in derivative
  normalization and divide by `t!`). Also note the analysis is the one-variable affine case (`w + s p`); the
  library's jets have `m` variables and general input jets, where the per-term rank grows further.
- **l.30, l.82, l.115-128** `sum_over_probes`; `apply_ambient_derivatives_transpose(c, ww, pp, order, …)`;
  `TuckerTensorTrain.{probe,apply,entries}_ambient_derivatives_transpose` [2 stale name] → `sum_over_samples`;
  the sketch should take input jets `ww` (no `pp`, no `order`), e.g. a `jets=` form of
  `t3_apply_ambient_transpose`. Rewrite §6 in those terms or cut it to the verification line (l.126-127).
- **l.102-105** "Derivative-fitting uses the tangent transpose or corewise, both done" [2 stale name] True in
  substance (jet fits use the tangent / corewise transposes); reword without "derivative-fitting" as a separate
  feature.
- (Outside this set, same cause: `entries_apply_probe.md` l.332-341 still describes
  `{probe,apply,entries}_derivatives(ww | index, pp, order)` methods and `*_derivatives_transpose`, none of which
  exist; it links here.)
