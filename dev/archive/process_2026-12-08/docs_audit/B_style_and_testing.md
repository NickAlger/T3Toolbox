# Docs audit B: style, testing and records pages

Audited 2026-12-06 against `CLAUDE.md` (the aims rewrite, 53e3199e), the code on `graded-messages` (after the
folder move 3249bc70 and the padding withdrawal ac54a282). Read-only; nothing else changed.

Kinds: **[1]** internal contradiction (in the page, across this set, or with `CLAUDE.md`); **[2s]** doc vs code,
stale name (the statement still holds); **[2f]** doc vs code, false statement; **[3]** cuts across an aim in
`CLAUDE.md`; **[4]** tone (a rule where advice with a reason would serve); **[H]** history, dates, slice or decision
labels, reviewer-facing argument, or a pointer into `dev/`.

Verdicts: fine / light edit / substantial rewrite / largely stale.

---

## `docs/contributor/signature_style.md` (197 lines): light edit, about 30 lines

The grammar, the column rule and the "annotate what Python can say" section are sound. The guide now says a
comment answers one question, "what is this?", not what the argument is for, and that behaviour, defaults and
reasons go in the docstring. The page grants comments more room than that in five places.

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 36 | "cross-argument constraints (`1 <= max_rank <= min(N,M)`), and semantics (`requires unstacked`)" | 3 | Drop "and semantics (`requires unstacked`)". Keep ranges and cross-argument bounds, which the guide counts as type. `requires unstacked` is a precondition on *another* argument (what to know to call it), so it belongs in the docstring. This is a judgement call; see the decisions in the summary. |
| 78-80 | "Non-array / scalar args: a short **role or constraint** note" | 3 | Replace "role or constraint note" with "a constraint (a range, an enumerated value set)". Delete the sentence on roles. |
| 79 | "`# 'left' \| 'right'`" | 1 | This contradicts the page's own lines 30-33 ("whatever Python can express, put in the annotation"), because `typ.Literal['left', 'right']` expresses it. Change the example to a range only, or show it as `typ.Literal`. |
| 59 | "`# mus. len=d, elm_shape=...`" | 1, 2s | The page's own example uses the period form, which line 89 tells you to avoid, and `compute_mu` no longer exists. Replace the whole block (54-62) with a real signature: the `t3_probe_corewise_transpose` excerpt at line 109 already serves, or `tt_operations.tt_zipper_left_to_right`, which the guide quotes. |
| 90-106 | the paragraph that starts "**Types, in the sampling signatures:**" (17 lines) | 3, H | It is a run of rulings, one sentence each: role-and-no-type for the frame and `Vc`; "the two weights take no type (a weight is not an element of `Y` or `Y*`: the diagonal of `M` is `gamma * block_weight**2 * full_weight**2`)"; the transpose's container. The last two are an argument with a reviewer, not grammar. Cut it to 4-5 lines: the order (role name if any, then the algebraic type, then `len`, then the shape, then a tag), with one example, and a pointer to the glossary's `## Symbols` for the vocabulary. The per-object rulings go into the glossary entries for those objects. |
| 99-100 | "A **role name**, where the comment gives one (a return, mostly), comes first" | 3 | Narrow this to what the guide allows: "which part of a plain tuple this is" (return elements). Say that an argument's name is its role. |
| 113 | exemplar: `sum_over_samples: bool = True, # False: W joins the stack, W+K+C` | 3 | The exemplar carries a behaviour note: what `False` does. The return comment's `[W]` already says it as a shape. Either drop the comment in the code and on the page, or say on the page that this is the borderline case and why it stays. The page should not present it as the model without comment. |
| 124, 144 | "**Names and types are *always* column-aligned**", "**Don't use the staircase.**" | 4 | Plain statement is enough: "Names and annotations sit in one column across the signature. Comments sit in one column per block." The staircase sentence already gives its reason (O(n) to find), so drop the bold imperative. |
| 148-149 | "(`t3m`, frontend and backend, is the worked example …)" | 2f | The backend `t3m_form_then_round`, `t3m_inplace_fused` and `t3m_swap` (`backend/algebra/t3_linalg.py:297, 326, 515`) put `x`/`y` annotations in column 12, the rest in column 29. That breaks this page's "names/types stay aligned across the whole signature" (confirmed with `dev/process/check_signature_columns.py`). Name only `TuckerTensorTrain.t3m` (`tucker_tensor_train.py:2163`). |
| 155-160 | "> **The iron imperative for every comment is that it be useful…**" | 4 | Keep the reason, drop the framing: "A comment that repeats what the annotation or the name already says is a second copy that can drift; leave it out." Two lines. |
| 162-164 | "**These rules cannot anticipate every case … follow their spirit than their wording.**" | (ok) | Fine. It matches the guide's opening. |
| 174-181 | the `contract` call-site bullet | 3 (scope) | This is about comments at `contract` call sites, not signatures. Keep one sentence ("a `contract` string is already the shape contract; do not restate it in a comment") and drop the remark about where role prose belongs. |
| 183-186 | "The two costs we accept knowingly … we pay it on purpose." | H, 4 | Argument for the convention. Shorten to one line: "The comments are unchecked and the columns are hand-kept, so update them when a shape changes." |
| 190-193 | "(Whether docstrings should stop repeating shapes is a separate, undecided question — don't conflate it …)" | 1, 3 | The guide's Documentation section ("a signature comment says what an argument is; a docstring, what the function computes and what to know to call it"; "one home for each fact") now answers this: shapes live in the signature. Either state that, or leave it to the maintainer (decision list). Don't keep an open question in a durable page. |
| missing | the guide's "One signature at a time. A change touches the signatures it needs to; restyling others is work of its own" | 3 | Add this line to "Within reason". It is the main defence against restyle creep. |
| missing | type aliases and `typ.Any` | 3 | The guide says typing "has drifted (`typ.Any`); an audit is planned". The page says nothing on aliases (`UT3Data`, `Point`) or on `typ.Any`. One line would help: an alias only where it says more than the inline type would. |

Line 86-88 ("This keeps the old 'a bare `np.` is a backend-agnosticism tell' intuition usable") is history. Cut
the clause.

---

## `docs/contributor/doctest_style.md` (180 lines): light edit, about 12 lines

A sound page. One stale philosophy and a few stale names.

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 86 | "(and matches the house 'warn, don't enforce, but document the failure mode' philosophy)" | 2f, 1 | Superseded. `CLAUDE.md` "Errors and checks" now says numerical preconditions are checked in safe mode and raise. Delete the parenthesis. |
| 96-98 | "**Numerical violation → it warns (returns a wrong value)** → show the wrong value next to the right one … (`# WRONG: frame not orthogonal, so this is not the HS inner product`)" | 2f | Split it in two. A numerical **precondition** raises in safe mode: show a traceback block, as for structural problems. A **caveat** returns a valid number that means something else: show it next to the right one with a `# WRONG:` label. The current example label describes a caveat (`corewise_inner` vs HS), so it can stay under the caveat bullet. |
| 113-114 | "e.g. `include_shift`, `sum_over_probes`" | 2s | `sum_over_probes` is now `sum_over_samples` (`backend/sampling/probing.py:303`). |
| 146 | "Filter the leftover debug prints when running (`… grep -vE "^(RAGGED\|NUMPY)"`)" | 2f | No such prints remain in `t3toolbox/`. Delete the bullet. |
| 4 | "(and the reworked `TuckerTensorTrain.__mul__` / `inner`)" | H | Drop "reworked". |
| 17-19 | "(a real case we hit: a doc claimed `xy.tt_ranks == (1, 6, 6, 1)` …)" | H | Fine as an illustration. Optional: cut the anecdote and keep the point. |
| 50-52 vs 173-174 | "Self-contained blocks are the norm" vs "Each file is its own namespace, shared across all its blocks. Put imports and setup in the first block and reuse the names later" | 1 (mild) | Both hold in their own context (docstrings vs pages). Say so in one clause at 173: "Unlike a docstring, a page shares one namespace across its blocks." |
| 161-177 | "CI runs `python -m doctest` over … every `docs/*.md` … Write page examples as `>>>` sessions" | 1 (with `howdoi_pages.md`) | Read literally, this covers the how-do-I pages, which use a different format (no prompts, outputs in `text` blocks, their own guard) and are not in the CI doctest glob (`docs/howdoi/` is not matched). Add one line: "How-do-I pages have their own format and guard: [`howdoi_pages.md`](howdoi_pages.md)." |
| 107-108, 141 | "**Never the cross-product.**", "**Never hand-write outputs**" | 4 (light) | Both have reasons beside them, so they are acceptable. Optional: "Avoid the cross-product." |

Checked: the mechanics example (lines 36-47) reproduces exactly: `True`, `(8, 15, 24)`, `(3, 6, 6, 2)`. The CI
claims (lines 12-13, 163-164, 179-180) match `.github/workflows/tests.yaml`. Note that the named exemplar
`t3toolbox/manifold.py` has no `# WRONG` or traceback-gotcha doctests (its `ValueError` lines are in `Raises`
sections). `tucker_tensor_train.py:4769` (`rank_adjustment_sweep`) and `ut3_conversions.py:114` show those
patterns; one could be named as the gotcha exemplar.

---

## `docs/contributor/testing_strategy.md` (180 lines): substantial rewrite, about 50 lines, mostly cuts

The guide now gives the aims of a test and the kinds of test, and says this page covers "what to check beyond
agreement with ragged" for uniform code. Most of the page does exactly that (phantom rank, exact masks, finite
junk, isolating a rejection check), and those parts are good. The rest overlaps the guide, carries history, or
issues mandates.

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 1 | "# Testing strategy — correctness, and the clean-padding blind spot" | 3 | Retitle to match the guide's pointer: "Testing uniform code: what agreement with ragged cannot see". |
| 3-8 | "The mechanics (unittest + `subTest`, …) are in `CLAUDE.md` …" | 3 | Replace with two lines: the guide states the aims and kinds of test; this page adds what uniform code needs beyond them. |
| 10-22 | "## The model: equivalence against ground truth" (13 lines) | 3 (one home) | This repeats the guide's table rows "Dense ground truth" and "The other layer". Cut it to two sentences that link the guide and `uniform_equivalence_contract.md`. |
| 17-20 | "`to_ragged(uniform_op(to_uniform(x))) == ragged_op(x)` on the real (masked) content … every uniform op is verified against it" | 2f | False for gauge-carrying operations (orthogonalization, `t3svd`, frames), which agree only up to gauge (`uniform_equivalence_contract.md` §"Gauge-carrying operations"). Add: "for gauge-carrying operations, compare gauge-invariant quantities (dense tensors, norms, projectors), from a numerically full-rank start, never cores entrywise". |
| missing | the guide's "When you work on" row: "compare ragged and uniform in a test → `testing_strategy.md` … compare gauge-invariant quantities from a nonzero start, not raw coordinates" | 1 | The page does not contain this. `uniform_equivalence_contract.md:92` also sends the reader here for it ("never compare gauge-carrying cores entrywise across representations (`contributor/testing_strategy.md`)"). Add a short section, 4-5 lines, with the link to `fitting_and_optimization.md` §4.11. Otherwise point both referrers at the equivalence contract instead. |
| 33-34 | "**all our natural test inputs have clean (zeroed) padding** — they come from `ut3_orthogonal_representations` / `from_t3`" | 2f | No longer true of the tests. `tests/_junk.py`: "The helpers that build uniform objects … put finite junk in the padding by default". Reword: "objects the library builds (`from_t3`, orthogonal representations) usually have zero padding, and on zero padding a phantom-rank mask is silent". Mention `tests/_junk.py` as the shared helper. |
| 39-42 | "`utv_to_ut3` once built the doubled-rank tensor with `ones` boundary masks … the fix is the honest `zeros` boundaries" | (code bug, outside this page) | The page is right: `utv_operations.py:323-325` builds `zeros`. The **docstring** of `utv_to_ut3` (`utv_operations.py:200-203`) still says "the appended boundary slots are FULL `ones`". Report it as a code docstring fix. Here, "once built" is history. Keep it as the motivating example but drop "once". |
| 63-64 | "**a correct op must give the identical result on a garbage-padded input as on a clean one** (`tests/test_uniform_manifold.py`'s `_corrupt` helper …)" | 3 (padding withdrawal) | "Identical result" reads as whole arrays. After the withdrawal, nothing is promised about the output's padding. Say "the same real entries". Name `tests/_junk.py` as the shared helper (`_corrupt` still exists, at `tests/test_uniform_manifold.py:86`). |
| 67 | "ops that read raw padding instead of **masking-once** on entry" | 3, 4 | This prescribes a masking method; the withdrawal says padding "may be masked by any means". Reword: "ops whose real entries depend on input padding". |
| 75 | "Three precisions, all learned on the exact Hessian's uniform twins (2026.3.0):" | H | Drop the provenance: "Three precisions:". |
| 77-78 | "the contract is 'finite garbage is don't-care'" | (ok) | Consistent with the guide's "known rough edges" on nan/inf and with what ac54a282 kept. Optionally add "nothing is promised for nan or inf". |
| 82-85 | "**'Bitwise invariant' holds for equal (C-contiguous) layouts.** … Write the garbage into a copy of the clean array's own layout, and assert bitwise there." | 3 (padding withdrawal) | Say what is compared bitwise: the real entries. A whole-array bitwise compare asserts something about output padding, which nobody promises. |
| 94-100 | "Every op test is parametrized over a standard matrix (`_CONFIGS`) …" | 2f (scope) | `_CONFIGS` lives in six uniform test files (e.g. `tests/test_uniform_manifold.py:139`), not every op test. Say "the uniform tests are parametrized …". The guide's "Able to fail" already makes the general point. |
| 102-114 | "## Why the masks earned their keep" | H, 3 | Rationale and a celebratory history ("A striking outcome of the hardening pass … confirmed independently by an adversarial cold-read audit"). It belongs in `uniform_rank_masks_rationale.md`, if anywhere. Cut it here, or keep one sentence. |
| 118-120 | "the lesson of the weighted build (2026-07-15), where **mutation testing caught a hole in the new tests twice**" | H | Keep the two examples (they teach), drop the date and the framing. |
| 135-140 | "Two rules follow … 1. **A rejection test must isolate the check under test.** 2. **Enumerate the families.**" | 4 (light) | Good content. Call them advice: "Two things follow". |
| 147-149 | "It is worth doing routinely on any mask-carrying op" | 3, 4 | The guide says checking is in proportion to the change. Reword: "a quick way to check that a rejection test can fail; worth it when the check is new or subtle". |
| 151-158 | "## The adversarial audit pattern" | 3, H | Agent process ("a fresh agent … tries to construct a passing-but-wrong case"), plus a history note ("here: the garbage-in-padding coverage gap"). The guide says there is no standing review process and the maintainer asks for a reviewer when a change calls for it. Cut it, or reduce it to one sentence under "Able to fail". |
| 160-174 | "## Checklist for a new uniform op … Numbers 2 and 3 … Do not skip them." | 4, 3 | A five-item mandate, including a mutation check, which reads as a gate on every uniform op. Recast it as "What to consider for a new uniform op", with one reason per item. Replace "Do not skip them" with "These two are what dense and ragged comparison cannot see." |
| 176-180 | "For a **fitting / Hessian** op, also add it to the dense oracle sweeps" | 4 | Same treatment: "consider adding". The seeding advice is good. Keep it. |

---

## `docs/contributor/naming_rules.md` (28 lines): light edit, about 6 lines; one item needs a decision

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 4 | "**Read it before naming anything new.**" | 1, 4 | The guide now sends the namer to `docs/glossary.md` first ("search it for the idea before naming something"), then to `naming_conventions.md`. Say: "Search the glossary for the idea; the grammar and exceptions are in `naming_conventions.md`." |
| 8 | "**Governing principle (Nick):**" | H | Drop the attribution. The guide already states the principle. Cut the bullet, or keep it as one line without "(Nick)". |
| 10-13 | "**rename-invariant**: no rename may add or drop them" | 4 | A true fact stated as a law. Better: "These markers carry meaning: a rename that adds or drops one changes what the name claims." |
| 14-18 | "**Do not 'unify' the converter names**", "Do not add `utt_` members" | 4 (light) | Each has its reason, so they are acceptable. Optional softening: "The converter names carry the operand types; unifying them would lose that." Checked: no `utt_` function exists. |
| 19-22 | "(decisions log: `dev/archive/naming_review.md`; execution: `dev/archive/naming_pass_plan.md`). Do not 'normalize' them" | H, 4 | `dev/` pointers in a rendered page. Drop the parenthesis. "The catalog in the user doc is the registry" is enough. |
| 23-24 | "**Parameter names encode representation** (`x` ragged vs `data` uniform; `xx` vs `uxx`) — keep them" | 2f | The code no longer follows this. Of 42 `ut3_*` backend functions, 27 take `x` as their uniform data and 15 take `data`. All the uniform sampling twins take `x` on purpose (`ut3_sampling.py` docstring: "take the ragged functions' signatures, with `x` the uniform point's `.data`"). `ut3_operations.py:152` uses `xx` for uniform collections. No `uxx` parameter exists. **Decision needed** (summary): retire the rule, or rename the code. |
| 25-28 | "gate discipline" | H | "gate" is vocabulary of the retired review process. Write "and running the tests". |

---

## `docs/naming_conventions.md` (285 lines, user-facing): substantial rewrite, about 60 lines

The grammar, the folder table, the module map, converters, checkers, lift, capability-honest tails, "frame not
basis" and the intended asymmetries all check out against the code. The parts that describe the sampling layer
and the old fitting interface predate the sampling engine.

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 40-51 | blockquote "**`weight=` on the optimizers is a different thing entirely.** … `weight=` shipped in 2026.0.0, so it stays; …" | 2f, H, format | (a) The new optimizer form takes no `weight=`. The residual weights are `block_weight=`/`full_weight=` on `LeastSquaresBatch` (`fitting.py:186`). `weight=` survives only in the translated old call form (`optimizers.py:327`, which P17 deletes). Rewrite: "the fitting batch's `block_weight`/`full_weight` scale the measurements; the plural `weights` and the `*Weights` classes mean edge weights". (b) "shipped in 2026.0.0, so it stays" is history. (c) Lines 45-51 ("**Shared Tucker factors** work the same way …" and "The founding disambiguation example …") are lazy continuations inside the blockquote, so they render as part of the `weight=` aside. End the quote at line 45 and make 46-51 their own paragraphs. |
| 38 | "the old `wt3_*` prefix layer was retired" | H | Cut the clause. |
| 59-60 | "`t3_apply` and `t3_entries` likewise take either representation" | 2f | Both refuse a uniform point now (`apply.py`: `_require_layout(x, 'ragged', 't3_apply', 'ut3_sampling.ut3_apply')`). Delete the clause. The `tt_` family claim still holds (`tt_reverse` dispatches on `is_ndarray`). |
| 96-111 | "**Sampling is the deliberate exception** … plus one `sampling_derivatives.py` for all the jet (derivative) machinery. Why: for one sampling type the t3 evaluation, the tangent 𝒥/𝒥ᵀ, and the sweeps form a single connected algorithm … The uniform sampling functions … each is a thin wrapper (mask once, pack, delegate to the shared polymorphic ragged machinery, re-mask) … the algorithm story lives in the ragged type files they delegate to." | 2f | `sampling_derivatives.py` no longer exists. Every public sampling function, ragged or uniform, is now "one call of the engine" (`sampling_variables`, `sampling_steps`). None delegates to the other layer. Rewrite to about 6 lines: the ragged named entries are grouped by kind (`probing`, `apply`, `entries`), the uniform ones by object (`ut3_sampling`, `utv_sampling`), and both are thin entries to one engine (link to the guide's `sampling` folder aim). Drop the mask-once and wrapper description. |
| 132 | "`ww` — probe/apply vectors; `pp` — perturbation vectors" | 2s | No `pp` parameter remains: perturbations are input jets (`affine_jet`). Write "`ww` — the input jets". |
| 129-130 | "`x` — ragged T3 data; `data` — uniform UT3 data" | 2f | See `naming_rules.md` line 23. **Decision needed.** |
| 157-160 | "**Backend: `<family>_<subject>_<predicate>`** … `ranks.frame_has_minimal_ranks`" | 1 (mild) | `frame_has_minimal_ranks` fits neither the family-first nor the adjective-last pattern it illustrates. List it as an exception or drop it from the examples. |
| 163-169 | "**`_trs` suffix** … live only in the test suite (`tests/_jet_trs_twins.py`, …) … `compute_mu_jets` (shipped) vs the test twin `compute_mu_jets_trs`" | 2f | No `_trs` function exists in the package or the tests, `tests/_jet_trs_twins.py` is gone, and `compute_mu_jets` is gone. Delete the bullet. |
| 170-176 | "**`_hessian`** (the exact Hessian's kernels, 2026.3.0) … `t3_<kind>_corewise_derivatives_hessian` of `t3_<kind>_corewise_derivatives_transpose` … a `_from_sweep` tail … `SamplingKind.corewise_hessian`" | 2f, H | The `*_corewise_derivatives_*` functions and `SamplingKind` no longer exist. `_from_sweep` survives only on `t3_inner_product_corewise_hessian_from_sweep` and its uniform twin. Keep the first rule (`t3_<kind>_corewise_hessian` is `d/dθ̂` of `t3_<kind>_corewise_transpose`) and the inner-product pair. Drop the date and the rest. |
| 177-181 | "**`_tangent` stem** … `compute_tau_tilde_tangent_jets` … `assemble_tt_tangent_variation_jets` … `compute_dxi_tilde_tangent`" | 2s | The rule still holds, but three of four examples are gone. Use `t3_probe_corewise_tangent` (the derivative of `t3_probe` along raw cores) and `tt_zipper_tangent_left_to_right`. |
| 202-209 | "**Derivative order has no letter …: the scalar is spelled `order`.** The order/jet axis (length `order + 1`) is lowercase **`t`** … `K` means the tangent stack *only* -- a 2026-08-24 ruling … (This `t` is the order axis of the derivative kernels in `backend/sampling_derivatives.py`; …)" | 2f, H | `order` is now a tuple, the jet shape (`order: typ.Tuple[int, ...] = ()  # the jet shape; F=tuple(n+1 for n in order)`). The kernels with a `t` axis are gone. Rewrite to 3 lines: `order` is the jet shape, its box is `F`, its axes are the group `P`, and `K` is the tangent stack only. Drop the ruling date. Lines 211-214 (the `.tex` note's letters) can stay if the note is still current. |
| 224 | "(The T4S paper names the object neither way, so there is no paper conflict to worry about.)" | H | Cut. |
| 235-237 | "`uniform_minimal`, `uniform_least_squares_problem`, the `uniform_*_kind` seam builders, and `pack_batch`" | 2f | `uniform_least_squares_problem` and `uniform_*_kind` are gone. `uniform_minimal` and `pack_batch` remain (`backend/optimization/uniform_fitting.py`). |
| 254-256 | "the fitting pairs `fitting.LocalModel` / `backend.optimization.optimizers.LocalModel` and `optimizers.least_squares_problem` / `backend.optimization.optimizers.least_squares_problem`" | 2f | `least_squares_problem` exists at neither level. Replace with the current pair: `fitting.LeastSquaresBatch` / `backend.optimization.fitting.LeastSquaresBatch`. The `LocalModel` pair is correct. |
| 259-261 | "The weighted free functions were briefly unprefixed and hit exactly this; prefixing them was the fix (2026-07-15)." | H | Cut. The preceding sentence carries the reason. |
| 271-272 | "the gap is a design decision, not an unfinished port — do not read these as TODOs" | (ok) | Fine. All four asymmetries checked true (`uniform_manifold.py` has no `save`/`load`/`to_vector`/`from_vector`; `UniformTuckerTensorTrain.sum_stack(self)`, `to_dense(self)`, `t3svd` without `rtol`/`atol`). |

---

## `docs/contributor/refactoring_methodology.md` (46 lines): light edit, about 10 lines

Useful mechanics, written as a checklist of laws, with provenance and two process sections.

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 3-6 | "distilled from the frame rename, the 2026-07 naming pass (`dev/archive/naming_pass_plan.md`), and the doctest sweep (`dev/archive/doctest_handoff.md`). Every item below cost a real incident or a real near-miss." | H | Replace with one line: "Mechanics for renames and moves; each item comes from a real mistake." |
| 10-13 | "For file moves this is non-negotiable" | 4 | Give the reason instead: "for a file move, plan the reference sweep from the inventory; build failures find only some of the references". |
| 8-40 | `- [ ]` checkbox format throughout | 4 | Checkboxes turn advice into a gate. Use plain bullets. |
| 25-26 | "(`orthogonalization.py` ⊂ `t3_orthogonalization.py`)" | 2s | No bare `orthogonalization.py` exists now. Use a live pair, e.g. `t3_svd` ⊂ `ut3_svd`. |
| 29 | "`compute_xis/mus/...`" | 2s | Illustrative, but the names are gone. Any slash-glob example will do. |
| 32-39 | "## Gates … **Never pipe the gate.** … **Never edit tracked files while a gate runs.**" | 4, H | "Gate" is vocabulary of the retired review process. Rename the section "Running the checks". Keep the pipe-status fact ("`… \| tail` reports the pipe's status; use `set -o pipefail`"). Phrase the second as advice with its reason: a test run on a tree that is changing checks neither version. |
| 41-46 | "## Delegating mechanical sweeps to agents … **One agent per file.** … **Always re-verify by running**" | 3 | Agent process in a rendered contributor page. The guide's "There is no standing review process" puts this outside the guide's scope. Cut it, or keep one line: "two editors on one file lose each other's edits". |
| missing | the folder move | 3 | For a module move, one useful line: `tests/test_import_graph.py` checks the folder strata (the guide's "Where code lives"). |

---

## `docs/contributor/howdoi_pages.md` (277 lines): fine as is, 2-line edit

This is the model page: a named reader, principles in priority order, an exemplar, judgement calls named as
such, and a checklist that records what was done rather than gating it. All checked names resolve
(`ManifoldGeometry`, `t3_linalg.t3_add`, `fv_variations_randn`, `examples/howdoi/`).

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 251-252 | "The 'Current state' section of the repository's `CLAUDE.md` says what is being reworked" | 2f | The guide's "Current state" now says only "The work in progress …: `dev/HANDOFF.md`. This file … does not track status." Change to "`dev/HANDOFF.md` says what is being reworked; ask a maintainer if unsure." |
| 1-3 | `orphan: true` | 3 | The guide lists this page with `doctest_style.md` and `signature_style.md` as the three documentation-kind pages, but it is absent from `docs/contributor_guide.rst`'s toctree. Add it under "Conventions for new code" and drop `orphan`. |
| 224 | "Until the guard runs in CI, run both by hand before committing a page." | (ok) | True: `tests.yaml` does not run `check_howdoi.py`, and its doctest glob does not reach `docs/howdoi/`. |

---

## `docs/contributor/numerical_contract_catalog.md` (200 lines): largely stale as a reference; needs a decision

The guide routes "add a numerical check" here and calls it "the record of which property is a precondition and
which a caveat". The page calls itself "The decision record that designed safe mode, preserved as approved
(2026-06-19)". Its tables are self-declared pre-experiment (lines 71-74: "Read the `minimal` entries … as
pre-experiment"), with migration arrows from a code state long gone. The present-tense version of everything in
it is the user page `docs/numerical_contracts.md`: the classification rule, the checkers, what each surface
checks, the minimal-rank verdict with its evidence table, and the operand-scaled gauge check. So the page fails
"one home for each fact" and "describes the library as it is today".

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 3-39 | approval banner, "Superseded (same session, 2026-06-19)" | H | Archive it as history if it is kept at all. |
| 55 | "*new* `same_frame(b1,b2)`" | 2f | No `same_frame` exists. The check is inline: `a.frame is b.frame or safety.frames_equal_or_skip(...)` (`manifold.py:415`, `manifold.py:1064`, `fitting.py:712`; the pattern is in `safety.frames_equal_or_skip`'s docstring, `safety.py:246`). |
| 76, 79, 87, 108, 122-131 | "(after the rename)", "today an `is`-identity 'structural' guard → becomes `same_frame`", "today `_require_at_frame` identity → `same_frame`", "## The blurs this fixes (current code conflations)" | H, 2f | All done. `fitting._require_at_frame` now uses `frames_equal_or_skip` (`fitting.py:686-714`). Delete. |
| 81-82, 94-102 | caveat "= HS iff ORTH+GAUGE+minimal", "minimal (for exact HS)", … | 1 | The page's own lines 143-149 disprove these. Delete. |
| 85 | "`*_derivatives` (+transposes)" | 2s | The `*_derivatives` methods are gone (derivatives are `order=` on `probe`/`apply`). |
| 117 | "`probing.*` (`*_from_sweep`, `precompute_*`, `*_tangent`/`*_transpose`)" | 2f | `probing.py` has no `*_from_sweep` or `precompute_*` now (it holds `t3_probe`, `tv_probe`, the transposes, `*_corewise_tangent`, `*_corewise_hessian`, `dense_probe`). |
| 169-173 | "**Where checks live (razor):** to serve raw-`.data` users, the ORTH/GAUGE checks belong at the **backend** functions that consume raw data (`tv_operations.*` …), with the frontend methods inheriting them." | 1 | Contradicts the page's own lines 17-18 and 197-198 ("Frontend-only enforcement — the backend stays check-free") and the guide ("The backend offers the checkers … and runs none of them itself; it does not import `safety`"). Confirmed: no backend module imports `safety`. Delete. |
| 186-188 | "`safety.is_tracing` detects the global trace state (`jax.core.trace_state_clean`, with a committed-array-probe fallback)" | 2f | `safety.py:180` says `trace_state_clean` "does not exist in jax 0.10". The committed-array probe is now the only global detector, and it detects jit only (`_inside_jax_trace`). |
| 190-200 | "## Sign-off resolutions (Nick, 2026-06-19 …)" | H | Archive. |

Remedy (decision): either (a) move the page whole to `dev/archive/` as the record it says it is, and point the
guide's two references at `docs/numerical_contracts.md` plus a short contributor "Adding a numerical check"
section. That section would be about 25 lines: `safety.checks_active(*operands)` → `safety.require(<checker>(atol=safety.effective_rtol(...)).all(), msg)`, cached residuals (`orthogonality_residual`, `gauge_residual`), frontend only, `.all()` over the stack, the operand-scaled gauge residual. Or (b) rewrite it in place as that section. Either way the user page keeps the tables.

---

## `docs/contributor/deferred_and_rejected.md` (286 lines): substantial rewrite, about 120 lines deleted or rewritten

A ledger is the right home for "considered and rejected" and "deferred". About 40% of this one is now history
(resolved or built entries kept with strikethrough or "BUILT"), or describes code the sampling engine and the
oracle interface replaced. One rejected design is now what the code does.

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 20-26 | "**A kwarg-unified derivative interface** (`probe(..., order=)` instead of separate `*_derivatives` methods). Rejected (locked decision)" | 2f, 1 | The code now does exactly this: `TuckerTensorTrain.probe(ww, order=())`, `t3_probe(x, ww, order=())`, and no `*_derivatives` method remains. The "return-rank polymorphism" objection is answered by the jet group `F`/`P` in every shape. Delete the entry, or turn it into one line pointing at wherever the graded-messages design records the reversal (**decision**: where that reason lives). |
| 10-19 | "The `'t3svd'` method is kept solely as an **independent cross-check oracle**" | 2f | `tv_project_dense_onto_tangent_space` has no `method` argument, and no `'t3svd'` projection method was found in `t3toolbox/` or `tests/`. Drop the sentence, and keep the reason truncation kwargs were rejected. |
| 42-47 | "**A capability flag for the exact Hessian (`has_corewise_hessian`)** … a **required sixth operation** … `Problem.local_model(hessian='exact')` … `has_block_sumsq`" | 2f | `SamplingKind`, `Problem` (outside a test helper) and `has_block_sumsq` no longer exist; the optimizer speaks to an `Oracle` (`backend/optimization/optimizers.py:181`). Delete, or restate against the oracle protocol if the point still applies. |
| 48-50 | "**A `LocalContext` bundle of the kind-operation arguments** … a later rethink of the kind protocol (Nick, 2026-10-26)" | 2f, H | The kind protocol is gone. Delete. |
| 74-78 | "**A guard that a sampling kind and a geometry were built at the same rank.** … `Problem.__post_init__` could compare them" | 2f | The subject is gone. **Decision**: does the same hazard exist between a packed `LeastSquaresBatch` and a uniform geometry? If yes, restate it; if no, delete. |
| 80-85 | "~~**`d = 1` on the uniform layer.**~~ **Resolved 2026-08-22.**" | H | Delete (release notes have it). |
| 116-140 | "**The bidiagonal-`trs` jet optimization — deferred, then BUILT; finished in 2026.3.0** … `backend/sampling_derivatives.py` … `tests/_jet_trs_twins.py` … `tests/test_jet_recurrence.py`" | H, 2f | Built, and its code since replaced. None of the three files exists. Delete. |
| 141-149 | "**Small-problem latency of the scanned jet kernels — recorded, accepted (2026.3.0).**" | 2f | Those kernels are gone. The engine's latency is a new question. Delete, or reopen after measuring the engine. |
| 178-194 | "~~**Backend `ut3_norm` / `ut3_inner` twins**~~ **Built 2026-08-22** … The original note, for the record" | H | Delete. |
| 204-223 | "**The Newton schedule — an open, empirical question** … **Built now: the override hooks** … **Built in 2026.5.0: `hessian='switch'`**" | H | Keep the open question (which mode a level should start in) in 3-4 lines with a link to `verification_records.md`. Cut the build narrative. |
| 224-238 | "**The Gauss-Newton-to-exact switch: what 2026.5.0 left out** (the switch plan's §4 and §9 …; … `nicks-optimizers`' `dev/TODO.md`) … *G-4* … *G-6*" | H | Decision labels (G-4, G-6) and pointers a reader cannot follow (another repo's `dev/TODO.md`). Keep the list of left-out items and drop the labels and pointers. |
| 239-252 | "**Exact-Newton refinements** (2026.3.0 …)" | (mostly ok) | The items remain plausible deferrals. Drop the date. "routing the frontend exact `hessian(p)` through the backend `hvp`" should be rechecked against the current `fitting.LocalModel`. |
| 253-261 | "**No W-chunked path for the apply / entries … transposes and two-holes** … `chunk_size='auto'` … `_wchunked_sum`", "**Chunk-estimator edges** … `max_chunk_size_within`" | 2f | Chunking is gone: `_wchunked_sum` and `max_chunk_size_within` do not exist, and `chunk_size` is "accepted and dropped" by the old-call translator (`optimizers.py:373`). Delete both. If W-chunking is wanted for the engine, add one fresh "deferred" line. |
| 262-269 | "**The uniform tied projection's clip** (a follow-up slice) … not robust to garbage in a *hand-built* companion's padded levels" | H, 3 (padding) | Drop "(a follow-up slice)". The garbage-robustness clause is a padding statement: keep only the real-slot discrepancy (17% off ragged at a near-singular point). |
| 274-286 | "**Small dtype / dispatch leftovers** … the plain `probe` / `apply` / `entries` scan inits …" | 2f (partly) | The sampling scan inits are engine code now. The float32→float64 claim was "checked 2026-10-29", before the engine. Mark it "to re-check on the engine", or re-measure. |
| 27-31, 33-41, 51-62, 66-72, 87-114, 150-177, 196-203, 270-273 | the remaining entries | (ok, light H) | These hold. Checked: `canonical_groups`, the uniform-geometry duplicates, `_grouped_einsum`'s "already BLAS" claim (`contractions.py:116`), `ut3_norm`/`ut3_inner`, `UT3Tangent` lacking `__truediv__`, `corewise_stack_norm`, `TestCurvatureJvpOracle` in `tests/test_dispatch.py`, and the stacked-optimization raise (`optimizers.py:696`). Strip "(Nick, date)" tags and `dev/archive/` "Source:" pointers, or keep a single "sources are in `dev/archive/`" line at the top. |

---

## `docs/contributor/verification_records.md` (244 lines): light edit, about 10 lines; one decision

A lab notebook is history by nature. The page says so ("lab-notebook entries … the automated tests are the living
guarantee"), and the tests it names all exist (`tests/backend/test_curvature.py`, `test_uniform_curvature.py`,
`test_padded_frame.py`, `test_uniform_padded_frame.py`, `test_padded_start.py`, `test_optimizers.py`,
`test_optimizer_display.py`, `tests/test_aligned_padded_frame_frontend.py`, `tests/oracle_sweeps/sweep_exact.py`).
The issue is whether it belongs in the rendered contributor guide, given the guide's "history in the release
notes" (**decision**).

| Line | Quote | Kind | Remedy |
|---|---|---|---|
| 12 | "`op_transpose(r, …, sum_over_probes=True)`" | 2s | `sum_over_samples`. |
| 38 | "the recurrence kernels vs the dense `_trs` twins (orders 0–4)" | 2s, H | Those kernels and twins are gone. Add a note at the section head (line 26): "measured on the 2026.3.0 kernels; the sampling engine replaced them". |
| 83-89 | the "Cost and memory" table, incl. "the chunked probe-derivative two-hole at `estimate_chunk_size(hessian='exact')`" | 2f (as current) | `estimate_chunk_size` and the chunked path are gone, and the cost ratios describe replaced kernels. Mark the table as historical, or drop the chunked row. |
| 28-29, 137-139, 157, 171 | "writer/critic verification scripts", "each implementation slice's handoff and independent review", "(slice records)", "Acceptance (slice N10 …)", "plan gate", "plan bar" | H | Process vocabulary. Replace with "the implementation's verification runs". |
| 50-53 | "**The critic's first restart experiment was ONE unseeded draw.** `check_restart_tr.py` …" | H | This corrects an archived record, and a reader cannot look up the script. Cut, or reduce to "cite the seeded rows below". |
| 116, 204 | "(the records are archived under `dev/archive/`)", "The benchmark's record (W3)" | H | `dev/` pointers and a slice label. Drop the label; one "sources: `dev/archive/`" line is enough. |

---

## Cross-page notes

- **`howdoi_pages.md` as the model.** Measured against it, `signature_style.md` and `doctest_style.md` already
  have its structure (principle first, mechanics, "within reason"). What they lack is a named reader and a short
  priority list. `testing_strategy.md`, `refactoring_methodology.md` and `deferred_and_rejected.md` read as
  records of past work rather than advice to a reader. `numerical_contract_catalog.md` has no reader today.
- **Pointers that point at nothing.** The guide's "When you work on" row and `uniform_equivalence_contract.md:92`
  both send readers to `testing_strategy.md` for gauge-invariant comparison. It is not there.
- **Outside these pages, found in passing.** The `utv_to_ut3` docstring (`backend/algebra/utv_operations.py:200-203`) says the
  doubled boundary mask slots are "FULL `ones`", but the code (lines 323-325) builds `zeros`. Several frontend
  signature comments show the description creep the guide names, e.g. `fitting.py:974`
  (`# J p = J(Π p): Y*, of the type of z with p's stack K; a PackedVectors for the probe kind on a …`) and the
  `newton_cg` keyword comments (`optimizers.py:556-590`), which describe behaviour and defaults.
