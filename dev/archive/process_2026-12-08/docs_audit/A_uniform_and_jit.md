# Audit A: the uniform-layer and jit contributor pages

Audited 2026-12-06 on `graded-messages` (after `f684a052`), against `CLAUDE.md` as rewritten that day and the code
under `t3toolbox/`. Kinds: **[C]** contradiction (in the page, or with another page or `CLAUDE.md`); **[D]** doc
against code (**stale** = the thing moved or was renamed and the statement still holds; **false** = the statement no
longer holds); **[A]** cuts across an aim of `CLAUDE.md`; **[T]** tone (a rule where advice with a reason would
serve). **[H]** marks history, dates, slice labels, reviewer-facing argument, or a reference a reader cannot follow.

Some of these are already listed in `dev/refactor/07_REMAINING_PART1.md`: item 101 (precompute), 104 (scan exemplar),
105 (parameters), 106 (polymorphism), 107 (uniform_internals "kinds", padded_frame `Problem`). Each entry below
says so where it applies.

---

## `uniform_polymorphism.md` (77 lines): substantial rewrite, about 35 lines

The tone is right ("lenses, not hard rules", L6). What is wrong is the content. Lens 1 and the norm section describe
a design that the code no longer follows. Since the graded-messages refactor, shared code sits **below** the public
name: the `tt_*` chain ops, `t3_absorb_tucker_into_tt`, `fv_conversions.t3_orthogonal_representations`, and the
engine's step functions. Every public read-out has a typed `ut3_`/`utv_` twin.

- **L6-8 [H]** "(Promoted from the uniform-rebuild plan during the docs split; the executed placements all follow
  it.)" Remedy: delete the parenthetical.
- **L10-16 [D false]** Lens 1: "Returns a **read-out** ... → **polymorphic** ... Canonical case: `inner`/`norm` ... →
  polymorphic." In the code, norm and inner are twins: `ut3_linalg.ut3_norm`, `ut3_inner` and `ut3_inner_product`.
  The sampling read-outs are typed twins too (`t3_probe` / `ut3_probe`, ...). Each refuses the other layer with a
  `TypeError` that names its twin (`sampling_variables._require_layout`, sampling_variables.py:1889). The refactor
  recorded this as firm (one set of steps for both layouts, `dev/refactor/03_DESIGN_sampling.md` §2.5). Remedy:
  rewrite Lens 1 as the rule the code follows. A function that takes or returns a uniform *object* (it holds masks)
  gets a `ut3_`/`utv_` twin, which masks on entry. The mask-free kernel underneath is shared and keeps the ragged
  name (`tt_*`, the engine's steps). Keep "acts-on vs acts-to" only if it still predicts the placement. About 8
  lines. *(See "for the maintainer", item 1.)*
- **L33-35 [D false]** "the polymorphic sampling cores (`probing`/`apply`/`entries`) contain no mask logic at all:
  the `ut3_sampling`/`utv_sampling` wrappers mask once, pack, and delegate." In the code, each `ut3_*` function is a
  single engine call. It takes input that is already packed (it does not pack), and the **engine** masks every input
  on entry and every output on exit (sampling_variables.py:336-346, 1514). Remedy: "The sampling engine masks every
  input on entry and every output on exit; its step functions see no mask, so one set of steps serves both layouts."
- **L39-40 and L55 [A]** "zeroed padding is inert in contractions (`0 × garbage = 0`)" and "the padded-slot garbage
  **provably contracts to zero**". Both hold only for finite junk: masking is a product (`ut3_apply_masks`), so nan or
  inf in the padding survives it. `CLAUDE.md` calls this a known rough edge. Remedy: add "for finite junk" once, at
  L40.
- **L49-68 [D false]** The exactness section says the norm path is "a shape-preserving exact orthogonalization,
  **distinct from the mask-recomputing sweeps** (`left_orthogonalize_tt_cores` and friends ...) ... no mask is
  recomputed anywhere on the path." What the code does: the frontend `norm` calls `ut3_linalg.ut3_norm`, which calls
  `_ut3_left_orthogonalized` (that is, `ut3_down_orthogonalize_tucker_cores` followed by
  `ut3_left_orthogonalize_tt_cores`, which recomputes the TT masks, ut3_orthogonalization.py:235-245), then
  `ut3_norm_orthogonalized`. Also, `left_orthogonalize_tt_cores` is the frontend method's name; the backend function
  is `ut3_left_orthogonalize_tt_cores`. Remedy: replace the section (20 lines) with about 3: "`ut3_norm` and
  `ut3_inner` orthogonalize with the ordinary uniform sweeps, then read the norm off the last core. Their jax
  derivative is a custom rule (the comment block in `ut3_linalg.py`) because the SVD's derivative is nan at the
  padded zero singular values." Deleting the section also removes the capitalised "**The load-bearing caveat:
  exactness requires NO truncation**" at L59 [T].
- **L57 [C]** "preserving the library's SVD-only convention". `uniform_svd_prefix_orthogonalization.md` L81-92 says
  one QR is used (the pinned completion), and that `pad_safe_svd` uses a Householder QR inside. Remedy: if the
  sentence survives, write "orthogonalizations are SVD-based".
- **L44-47**: true after K5 (07 item 106: keep it). Optional: name the module, `backend.sampling.packing`.

## `uniform_internals.md` (90 lines): substantial rewrite, cut about 40 lines

- **L3-5 [H] [D false]** "(Started during the docs user/dev split; later extractions and the polymorphism-lenses
  section land here too.)" The lenses are on `uniform_polymorphism.md`, not here. Remedy: delete.
- **L7-20 [A one home] [C]** "The equivalence contract as test strategy" restates `testing_strategy.md` (its own
  L9-10 say so: "(Excised from ...; the fuller treatment is testing_strategy.md)" [H]). L17-19 "gets the same
  one-line test against its ragged twin: exhaustive and uniform across the layer" overclaims:
  `testing_strategy.md` says agreement with ragged is "necessary ... **not sufficient**" (the phantom-rank blind
  spot). L12 "The verified layers" is old jargon. Remedy: delete the section and put one link to
  `testing_strategy.md` at the top of the page.
- **L32-38 [A] [D false]** The third bullet: "re-mask the output of every transpose wrapper ... (2026.3.0) ... every
  consumer (the CG state included) sees clean padding by construction". This promises something about output
  padding, and every such promise was withdrawn (`CLAUDE.md`, Ragged and uniform). Its names are also gone: "the
  uniform kinds' `transpose`" (there are no kinds now; there is the oracle and the engine) and "`utv_*_transpose_from_sweep`
  seam halves" (deleted in K0; only `ut3_inner_product_corewise_hessian_from_sweep` remains). "measured up to ~3e12"
  is [H]. 07 item 107 lists "the kinds re-mask". Remedy: delete the bullet.
- **L25-27, L40-41, L48-49 [C]** "Any masking schedule whose real parts match ragged is correct, and the round-trip
  test certifies it", "decided by the round-trip test, not by hand", "verified by the round trip". Each contradicts
  `testing_strategy.md`, where a mask that is too permissive passes the round trip. Remedy: add "and the exact
  output masks (`testing_strategy.md`)" once, at L27, and drop the other two clauses.
- **L40 [C]** "Between those points the data stays put (no compaction — ...)". `ufv_compact_frame`
  (uniform_padded_frames.py:720) does compact: a static gather to prefix masks, used by the aligned frame. Remedy:
  "(arithmetic does no compaction; the aligned frame's `ufv_compact_frame` is the one compaction,
  `padded_frame_internals.md`)".
- **L43-49 [A today]** The not-minimal-ranks case is written as a method still to be worked out ("determined by
  reading/running the ragged path"). The code now has an answer: the uniform sweeps' rank recurrences
  (`_left_orthogonalized_tt_ranks` and friends) mirror the ragged ranks, and `pad_safe_svd` completes at the zero-σ
  slots. Remedy: two sentences stating that, linked to `uniform_svd_prefix_orthogonalization.md`.
- **L53 [H]** "(Excised from the user-facing ...)". Delete. The rest of L51-66 is good rationale; keep it.
- **L68-75 [T] [D false] [H]** The heading says "(directive)"; the text says "add a **narrow non-enforced precondition
  there** (the orthogonal / gauged pattern), never a blanket construction-time restriction"; and "*(Decided
  2026-06-30, ...)*". Orthogonality and gauge are **enforced** in safe mode (`CLAUDE.md`, Errors and checks), so
  "non-enforced ... the orthogonal / gauged pattern" contradicts itself. Remedy: write it as advice and drop the
  date: "If an operation turns out to need the same rank across `C`, check that as a numerical precondition at the
  operation (safe mode, frontend), not at construction: shapes stay the only structural error." It may belong in
  `numerical_contract_catalog.md` instead. *(Maintainer, item 4.)*
- **L77-90 [H] [D false]** "executed in the U1–U6 uniform-optimizers build" (slice labels). "the backend gets it by
  **object reuse**" is false: the backend uniform geometry holds `shape`, `masks` and `var_masks` as value-hashed
  fields (`UniformManifoldGeometryOps`, geometry.py:779-800), so the backend gets cache stability by value, the
  same way the frontend does. The parenthetical at L86-90 ("If the finest separation is ever wanted ... optional")
  is speculation. Remedy: replace the section with 3 lines: "The masks are loop-invariant state, held on the uniform
  geometry as value-hashed fields. They change only when the ranks change, where a recompile is right. The user
  recipe is `uniform_backend_jit_recipe.md`."

## `uniform_svd_prefix_orthogonalization.md` (92 lines): light edit, about 8 lines

The argument is sound and current, and "must be SVD-based" is a true invariant given with its reason.

- **L59, L69-70 [H]** The heading "(pad-safe since 2026-08)", "(it hit every zero-padded `resize` warm start)" and
  "Since 2026-08". Remedy: the heading becomes "The completion at zero-σ slots"; drop the two clauses.
- **L78-80 [D stale]** "the functions are named `down_svd_*` / `left_svd_*` / `right_svd_*`". The names are
  `t3_down_svd_tucker_core`, `t3_left_svd_tt_core`, `t3_right_svd_tt_core`, `t3_down_svd_tt_core` and
  `t3_up_svd_tt_core` (t3_orthogonalization.py:23-27), over `linalg.{left,right,up,down}_svd_pair`; the list
  leaves out `up`. Remedy: "the step functions are `t3_{down,up,left,right}_svd_*`, over `linalg.*_svd_pair`".
- **L89-90 [C]** "The ragged twin uses the same sign-fixed Householder completion (`pinned_completion`), so the
  layers' starts agree to rounding". `padded_frame_internals.md` L103-106 says the layers' starts "differ
  (generically by about 1.0 in span)". Both are true, under different premises: the completions agree when both
  layers start from the same old frame, but each layer starts from its own orthogonalization. Remedy: "given the same
  old frame, the two layers' completions agree to rounding". L86-92 also repeats `padded_frame_internals.md` L87-101
  [A one home]: cut it to one sentence and a link.
- **L8** Trivial: the path styles are mixed (`docs/...` and `../...`).

## `uniform_rank_masks_rationale.md` (143 lines): light edit, about 12 lines

- **L11-13** Structure: "## Part I" is followed directly by "## What the masks do", at the same level. Remedy: make
  the subsections `###`.
- **L18-19, L48-50 [A]** "the masks **zero the variation in the padded slots**, so a gradient step cannot put content
  beyond the real rank" and "The masks are exactly what zero that content". This states the rank constraint as zeros
  sitting in the padding. Under `CLAUDE.md`, only the real entries mean anything. Remedy: "the masks name the real
  slots; whatever lies in a variation's padded slots is not part of the tangent, so a step stays within the real
  rank". The argument of Part I does not change.
- **L107-108 [D false]** "the same non-enforced status as orthogonal/minimal/gauged". Orthogonality and gauge are
  checked preconditions in safe mode; only minimal rank is unchecked. Remedy: "like minimal rank, `validate` does
  not check it".
- **L109 [C]** "Masks do **not** save you from rank growth" contradicts Part I, which calls the masks "a
  **functional rank constraint**" that stops rank growth. The intended meaning is growth under arithmetic. Remedy:
  "Masks do not prevent rank growth under arithmetic (`+` adds ranks)."
- **L88-91, L114 [D stale]** "every `+` and `×` breaks the prefix invariant". The uniform layer has no T3×T3 product;
  `×` exists only as a weights' `kronecker` (`docs/uniform_masks_vs_ranks.md` L45). Remedy: "every `+` (and a
  weights' `kronecker`)".
- **L125 [D false]** "compaction is ragged data movement *and* data-dependent shapes ⇒ not jittable". The library
  jits a per-element compaction: `ufv_compact_frame` gathers with static host indices to fixed widths, one compile
  per structure. What still holds is the cost of a gather on every operation. Remedy: replace "*and* data-dependent
  shapes ⇒ not jittable" with "on every operation".
- **L15-16** Light: "marks slots `[0, rank)` real with a prefix mask". Add "(canonically; gappy after `+`, Part
  II)".
- **L73-74 [H]** "*(Excised from the pre-split ... preserves the decision ledger.)*" Delete.
- **L137-143 [T] [A one home]** "Maintainer guard ... **The `np.*` in mask code is intentional — do not 'fix' it to
  `xnp`.**" The fact and its one-line reason are in `CLAUDE.md`; the full why is in `uniform_pytree_composition.md`.
  Remedy: one sentence ("Masks are host numpy because their values are read on the host under `jit`") and a link.

## `uniform_pytree_composition.md` (209 lines): substantial rewrite, cut about 85 lines

The core (L13-67 and L87-123) is good, current rationale. Around it sit history, a how-to that has a user-facing
home, a section whose premise is gone, and a shouted rule that the page states three times.

- **L25-27 [H]** "(An early UT3 draft put a bare tuple of three mask arrays in `aux_data`; it did not survive
  `jit`.)" Delete.
- **L38 [D stale]** In the sketch, `@dataclass(frozen=True)` on `UniformTuckerTensorTrain`. The code has
  `@dataclass(frozen=True, eq=False)` with the `common.ExplicitEquality` mixin (`==` raises). Remedy: correct the
  decorator line.
- **L65-66** Reads against L42: "(two rank masks; `shape` and the sizes are not stored redundantly)", while L42 shows
  `shape` as a field. Remedy: "the holder stores only the two masks; `shape` is a field of the train".
- **L75-79 [A one home] [H]** The `vmap` bullet, "(verified 2026-08-24)". `batching_and_stacking.md` §7 says the same
  thing. Remedy: one sentence and a link.
- **L89-92 [H] dev ref** "(it cost a debugging session — see `dev/archive/uniform_slice_handoff.md`)". Delete.
- **L97-98 [D stale]** The `int(mask.sum())` examples: "`ut3_to_dense`'s static prefix-slice, `t3svd`, the `.shape`
  property". `ut3_to_dense` slices by the static `shape` ints (`x[2]`), and `.shape` is a field. Current mask reads
  are the `tucker_ranks`/`tt_ranks` properties, the orthogonalization rank recurrences (`ttm.sum(axis=-1)`) and
  `ufv_compact_frame`'s counts. Remedy: swap in those examples. L101 "the `+`/`×` concat/Kronecker": as above, there
  is no uniform T3 `×`.
- **L125-128 [T] [A]** "**Deferred future option (do NOT build speculatively):**". A deferred item belongs in
  `deferred_and_rejected.md`. Remedy: one line ("a cached device copy of the masks would remove the eager transfer;
  not built, since `jit` removes it anyway") or move it there.
- **L130-155 [A one home]** "How to jit a uniform op" repeats `docs/uniform_backend_jit_recipe.md` (the user page,
  which covers closing over the masks and the guard's message) and the doctest in `ut3_conversions.ut3_to_dense`.
  Remedy: replace it with a link.
- **L157-178 [A today] [H]** "Why `T3Frame` (jax arrays) is fine as aux, but masks aren't". The premise is history:
  the frame is a pytree **leaf** (manifold.py:1555), as the section concedes at L159-160. Remedy: delete it, or keep 2
  lines: "a frame's arrays are only used as data, so it is a traced leaf; the masks' values are read on the host, so
  they are aux".
- **L180-186 [T]** "**⚠️ Maintainers (human or AI): the `np.*` ... is INTENTIONAL** ... MUST be numpy. Do **not**
  'fix'". The same fact is at L71-74 and L105-107, and in `CLAUDE.md`. Remedy: delete the box. L105-107 already says
  it, with its reason. Keep the useful last sentence (mask builders emit numpy; `to_jax`/`to_numpy` convert only the
  supercores) if no other text has it.
- **L199-202 [H]** "*(Optional further optimization: ... gravy, not required for correctness.)* This **retires** the
  earlier identity-hashing caveat (the original design deferred value hashing; ...)". Delete.
- **L204-209 [H]** "Scope note": meta and history. Delete.

## `padded_frame_internals.md` (172 lines): light edit, about 15 lines

Factual, current in its algorithm and jit sections (the names, statics `(2, …, 7)` and `(2, 3, 4, 5)`, `clock`,
`_jitted` and the transport-truncate guard all check out). The optimizer-seam section names the pre-oracle API.

- **L151-154 [D false]** "The optimizers pass `_misfit_gradient_at` as `project` and `(problem, residual)` as the
  hint". `_misfit_gradient_at` does not exist. The projector is `_alignment_projector(geom, oracle)`
  (optimizers.py:941): one oracle query wanting `g` per pass, projected by `geom.with_frame(frame)`. The hint is the
  batch. Remedy: replace the sentence with that.
- **L156-157 [D stale]** "`_cone_reference` calls the member at the zero tensor (`x_old=None`) with the zero point's
  residual". It passes the batch; each pass's query reads the residual. Remedy: "with the batch".
- **L159-162 [D false]** "Build the problem (`least_squares_problem`, the public constructor) and call
  `...padded_start(problem, x0, x_old, ...)`. It returns the member's frame and movements; `Problem.local_model(x0,
  frame=F)`". `Problem` and `least_squares_problem` are gone (tests/backend/test_optimizers.py:1310 asserts it). The
  call is now `padded_start(geom, oracle, batch, x0, x_old, ...)` and returns `(frame, centers, movements)`; then
  `local_model(geom, oracle, batch, x0, frame=frame, centers=centers)`. (07 item 107.) Remedy: rewrite the paragraph,
  4 lines.
- **L89-92 [H]** "the integers of 2026.4.0's same physical stores, so seeded streams are unchanged". Keep the tags
  and drop the clause; it belongs in the release notes.
- **L103-108 [H] dev ref** "This was accepted" is reviewer's voice. "Representation-level canonical bases are a
  separate audit item" cannot be looked up. Also, `TestStartChains` is in `tests/backend/test_uniform_padded_frame.py`
  (L256), not `test_padded_frame.py`. Remedy: "The aligned output is representation-independent to `tol`, so this
  does not matter downstream". Drop the audit-item sentence, and fix the file name.
- **L130-131 [T] [C]** "This is accepted in this instance only and sets no precedent". By
  `scan_body_principles.md`'s own reasoning (L185-187: inside a `jit` a body is traced once, whatever its
  identity), a `partial` bound inside the one jit is not an exception at all. Remedy: "The loop bodies are bound with
  `functools.partial`; inside the one jit this is harmless (a body inside a jit is traced once per compile)."
- **L101** Light [A]: "and the result is bitwise zero there" reads as a promise about output padding. Remedy: "so no
  reflector mixes junk into the real rows".

## `scan_body_principles.md` (251 lines): light-to-moderate edit, about 35 lines

The principles are sound and the tone is the target one ("within reason", L5-6 and L242-251). The problems are a
stale exemplar, history, and a section repeated in `parameters_not_closures.md`.

- **L221-240 [D false]** The exemplar: "`_mu_jets_step` and its caller `compute_mu_jets` in
  `backend/sampling_derivatives.py`". None of the three exists (07 item 104). Today's equivalent is the engine's
  `_site_body` / `_sweep_body` in `backend/sampling/sampling_variables.py` (L1411-1434): factories memoized on
  hashable statics (principle 4), whose `sampling_steps` functions dispatch on their own operands (principle 3).
  Remedy: swap the exemplar and its code block. Then fix L63-64 (principle 2's `order = mu_jet.shape[0] - 1`) and
  L246-247 ("The `order`-from-the-carry recovery in the exemplar"), which refer to the deleted carry. L238-240 ("In a
  downstream consumer ... removed 6 of the 19") is [H]: delete it.
- **L135-143 [A one home] [T]** The `_ufv_aligned_loop_kernel` paragraph: "accepted in this instance only and sets no
  precedent ... It must never reach a jitted body ... is the guard". This is padded-frame implementation detail,
  and it is not an exception (see padded_frame L130). Remedy: delete it. Optionally add one sentence after principle
  4: "Binding statics with `partial` inside a single `jit` is harmless (see 'Why not simply jit the callers')."
- **L196-219 [A one home]** The `_cg_solve` story and its blockquote ("When the values a body reads are awkward to
  defunctionalize ...") are nearly word for word in `parameters_not_closures.md` L119-145, and the "1 → 0 compiles"
  figure is in both. Keep them here (`CLAUDE.md` routes loop bodies to this page) and cut the other copy. The code
  claims check out (optimizers.py:1428 state tuple; 1432 signature). L198 "(since the trust region, 2026.3.0)" is
  [H].
- **L213-214 [D stale]** "the geometry and the sampling kind are frozen dataclasses". There are no kinds now: say
  "the geometry and the oracle" (`LeastSquaresOracle`; the batch's `kind`/`order` ride as static aux).
- **L189-191 [D stale]** "`apply`, `probe`, `probe_derivatives` or `t3svd`". `probe_derivatives` is no longer a
  function or a kind (optimizers.py:156 treats it as an old name). Remedy: "`probe`, `apply`, `entries` or `t3svd`".
- **L185-187 [H] unfindable** "tracked separately as the full-jit question". Drop the clause.
- **L3-6 [H]** "Written after the eager-jax recompilation problem found 2026-08-20". Drop the dated clause. **L21-22**
  "before any of this was addressed": the measurement is a good reason, so keep the numbers and drop the clause.
- **L127 [T]** Light: "> **A cached factory may close over hashable scalars and modules only — never arrays.**" The
  reason follows at once, so this is acceptable. Optionally soften it to "Close over hashable scalars and modules,
  not arrays:" so that it reads as advice.

## `precompute_and_caching.md` (132 lines): substantial rewrite, cut about 45 lines, fix about 10

The three mechanisms, the scope ladder and the checklist are the useful core. The page also carries a dated audit
report, reviewer argument, and the pre-oracle names.

- **L11 [D false]** "the carrying cost is **not memory**". The local model now holds `held` (a `HeldVariables` from
  the build's query, which can scale with the sample, optimizers.py:329). Already 07 item 101. Remedy: "usually small
  (frames, companions, masks); a held sweep over a large sample is not, so weigh memory there".
- **L22-27, L73, L80, L126 [D stale]** "the sampling `sweep`" and "a leaf beside `sweep`". The per-frame channel is
  `held` (optimizers.py:1481: "in place of sweep and residual"). L24 "the frontend `fitting.LocalModel.geometry_aux`":
  no such field exists; the frontend model wraps a backend one (`model.backend.geom_aux`, fitting.py:1012). Remedy:
  rename.
- **L71 [D false]** The ladder row "per-problem | new data/sample | `Problem` fields | packed sample/data, ω,
  canonical `groups`, `row_splits`". `Problem` is gone. Sample, data and weights are fields of `LeastSquaresBatch`
  (traced leaves); `groups` is a geometry field; `row_splits` is per-frame, in the shared companion `SharedFrameData`
  (sharing.py:478). Remedy: "per-fit | new data | the batch, the geometry's fields | sample, `y`, weights; `groups`".
  Move `row_splits` to the per-frame row.
- **L30-35 [C] [H]** "**mechanism 2 is the only cache that is correct by construction here**" sits against
  mechanism 1, which L19-21 call "Safe" (invalidation is impossible). "We re-derived this from first principles
  during the audit (deliberately setting the house convention aside) and landed in the same place" is a reviewer
  being persuaded. Remedy: "mechanism 2 is the only correct one for data not derivable from one object"; delete the
  re-derivation sentence.
- **L76-80 [T] [C]** The blockquote ends "**Never hide state in pytree data objects.**", but L37-55 has just
  described the one place the library does exactly that (`_gauge_scale`). Remedy: "Hidden state on a pytree data
  object is lost by a round trip and poisoned by a trace; `_gauge_scale` is the one exception, admissible for the
  three reasons above."
- **L37, L52-55, L57-62 [H]** "(2026-10-27)" and "measured 2026-10-27". "The alternatives were weighed and rejected:
  ... (the honest roundoff bound, but not the ruling; ...)" is reviewer argument, and "the ruling" cannot be looked
  up. Remedy: drop the dates; move the alternatives to `deferred_and_rejected.md`, or delete them.
- **L82-121 [H] [A]** "The audit's findings (2026-08-20)". "Fixed — the regularizer leak" is history: its lesson is
  already checklist item 4, so delete the paragraph. "Recorded, not built — retract→frame fusion" is a deferred idea
  that has no entry in `deferred_and_rejected.md`, so move it there. L99 "`t3_orthogonal_representations` even has an
  **unused** `already_left_orthogonal=True` fast path" is **[D false]**: it is used (frame_variations_format.py:1637,
  uniform_frame_variations_format.py:1446). "Examined and left alone": cut it to 2 or 3 bullets, or move it.
- **L128-129** Confusing: "(the shared-geometry pattern — now the geometry's `groups` field)". The fallback is
  `aux=None`, which recomputes the companion; `groups` has nothing to do with it. Remedy: "(as the shared geometry's
  `project(..., aux=None)` does)".
- **L19-20** Optional: add `T3Frame.consistency_residual` to the mechanism-1 examples (07 item 101).

## `parameters_not_closures.md` (225 lines): substantial rewrite, to about 90 lines

`CLAUDE.md` routes "add an object that is a compilation key" here. That reader wants the rule, its reason and its
limits. Most of the page is instead the story of the 2026-08-21 change, told with names the oracle refactor has since
removed. The rule (L60-66, L79-80) and "Honest limits" (L160-194) are current; the limits were checked
(`require_parameters_are_fields` runs from `_fields_key`, common.py:694-700; `__eq__` compares types, L706-710).

- **L3-5 [H]** "*Decision record for the optimization-layer restructuring (2026-08-21) ...*" Remedy: open with the
  rule and its reason. Then "Options are not parameters", then "Honest limits", then a short "Rejected".
- **L9 [D imprecise]** "Every jax cache — `jit`, `scan`, `while_loop` — is keyed on **identity**." `jit` keys on the
  function's identity plus the treedef (aux compared by hash/eq) and the avals. The problem was that objects built
  from closures hash by identity. Remedy: reword to that, since the page itself relies on the value-hashed treedef at
  L134.
- **L17-56 [H] [D stale names]** The before-measurements table (`MANIFOLD_OPS`, `uniform_geometry_ops`,
  `shared_geometry_ops`, `probe_derivatives_kind`), "The tell" (`SamplingKind.identity`, `UniformGaussNewtonModel`)
  and the `dc.replace(APPLY, ...)` miscompile: all history, with names that no longer exist (07 item 105). Remedy:
  keep at most 3 lines of the miscompile as the reason a hand-kept identity fails. L55-56 "`dc.replace` on a kind
  raises ... a variant is a **subclass**": still true, of the geometry and oracle classes; rename.
- **L88-95 [H]** The table of the four duplications removed. Delete it. (`t3_corewise_frame` /
  `ut3_corewise_frame` are due for a use check after P19, 07 §7.1 item 1.)
- **L99-105 [D false]** "the measurement operator (a kind's `order`, `weight`, `chunk_size`). Those are fields, and
  they hash." There are no kinds. In `LeastSquaresBatch`, `kind` and `order` are static aux, but `block_weight` and
  `full_weight` are **traced leaves** (fitting.py:95-110), and `chunk_size` is accepted and dropped (optimizers.py:373).
  `ValueHashedFields._value_key` refuses a device array as a field (common.py:656-664). So a weight changes *what* is
  computed and is still a leaf. The code draws the line differently from the page: (1) structure that changes the
  compiled program (kind, jet shape, `groups`, masks) is a hashed field or aux; (2) array values (data, weights, the
  damping) are traced leaves; (3) solver choices are keywords. Remedy: restate the section that way. *(Maintainer,
  item 2.)*
- **L107-117 [D stale] [H]** "`Problem.local_model(x, hessian, curvature_damping)`". The call is now
  `local_model(geom, oracle, batch, x_cores, ..., hessian=, curvature_damping=)` (optimizers.py:454). The rest
  checks out: `curvature_precompute`, `DEFAULT_CURVATURE_DAMPING`, `LiftFactors.eps`, and the raise under
  Gauss-Newton. "(2026.3.0)" is [H].
- **L119-145 [A one home]** "Where to put a jit boundary" repeats `scan_body_principles.md` L183-219 almost word for
  word, blockquote included. Remedy: keep the paragraph on `partition_static` (L139-145, current) plus one sentence,
  "a jit boundary is only as good as the value hashing of what crosses it", and link to the scan page for the
  `_cg_solve` story.
- **L147-158 [H]** "What it bought" and the deletions list. Delete them; they belong in the release notes.
- **L187 [D stale]** `unittest.mock.patch.object(ApplyKind, 'forward', ...)`. Use an oracle class in the example.
- **L196-211 [H]** "Rejected": the `identity` field on `GeometryOps` and "Aliasing `UniformGaussNewtonModel`" concern
  removed names. Their home is `deferred_and_rejected.md`. "Design B" (structured backend data) is worth keeping
  there.
- **L213-225 [A one home]** "A verification note". Both lessons (sizes that differ; compare invariants) are already
  `CLAUDE.md` testing aims and in `testing_strategy.md`. Delete.

---

## Noticed in passing (outside these pages)

- `t3toolbox/backend/algebra/ut3_linalg.py`, `_ut3_left_orthogonalized` docstring (L186): "there is no
  `ut3_norm`/`ut3_inner` twin to delegate to here". Both exist, a few lines below.
- `t3toolbox/backend/optimization/geometry.py:791`, `UniformManifoldGeometryOps` docstring: "The uniform layer
  requires a **minimal-rank** start". Worth checking against `CLAUDE.md`'s "Minimal rank is a precondition of
  nothing". It may be the documented `retract` caveat, worded as a requirement.

## For the maintainer

1. **Polymorphism (`uniform_polymorphism.md` Lens 1).** The page says a read-out is one polymorphic function under the
   ragged name. The code's typed twins over one engine, and `ut3_norm`/`ut3_inner`, say: share the mask-free kernel,
   and twin the public function. Confirm that this is the guidance now. `docs/naming_conventions.md` §Polymorphism
   may need the same change.
2. **What hashes (`parameters_not_closures.md` L99-105).** The page says a value that changes *what* is computed is a
   hashed field. The code makes weights traced leaves and keeps only structure in the key. Confirm the three-way line
   (structure / arrays / solver options) as the rule.
3. **Memory (`precompute_and_caching.md` L11, 07 item 101).** Held variables make memory a real carrying cost. Say
   how much the page should weigh it.
4. **The varying-`C` "directive" (`uniform_internals.md` L68-75).** Keep it as advice, move it to the numerical
   catalog, or drop it.
5. **One home for the jit-boundary story.** It is in both `scan_body_principles.md` and `parameters_not_closures.md`.
   I recommend the scan page.
