# Consistency pass over the twenty "How do I ...?" pages

Date: 2026-12-05. Scope: every page in `docs/howdoi/` except `index.md`, read in full against each
other and against the settled facts in the brief. Part A reports; nothing in it was fixed on the
pages, except the two broken promises that were wrong link anchors (A-B1, A-B2), which Part B
retargets. Line numbers are those of the pages after Part B's edits.

Evidence scripts were run against the read-only exports of the released library and of the
refactor head; both gave the same answers.

Totals: 6 CONTRADICTION, 6 TERMINOLOGY, 1 SPELLING, 4 DUPLICATION, 5 BROKEN PROMISE.

## Part A: findings

### CONTRADICTION

**A-C1. "Correct only when gauged" is stated more strongly than the settled fact.**

- arithmetic.md:439: "They are computed from the stored coordinates, which is correct only when both
  vectors are **gauged**."
- checking.md:359: "`allclose` compares the **coordinates**, which equals comparing the tensors only
  when both vectors are **gauged**."
- outside_tools.md:8-10: "The dot product of two flat vectors is the inner product of the tensors
  only for tangent vectors with gauged variations at an orthogonal frame, never for the cores of two
  T3s."

Against: modes.md:343-346 ("That gauge [the mirror image] also makes the coordinate inner product
equal the inner product of the tensors") and tangent_vectors.md:274-278 ("for gauged variations the
coordinate inner product equals the inner product of the tensors; for variations in general it does
not. (A reversed vector meets the mirror image of these conditions, which also gives the right inner
product ...)"). The settled fact: both vectors in the SAME gauge, the library's or its mirror image.

Fix: reword the three to the tangent_vectors.md form, e.g. "which is correct for gauged vectors;
for vectors in general it is not". For outside_tools.md:9 drop "only"; the "never for the cores of
two T3s" half is right.

**A-C2. marginals.md says the backend cannot build the rank-1 weight T3.**

- marginals.md:24-26: "In the backend, `W` is the `.data` of a rank-1 T3, which only the frontend
  ([`from_canonical`](#weighted-sums-and-integrals)) builds".

Against: create.md:25 and tensor_trains.md:27 list the backend `t3_from_canonical(factors)`.
Evidence: `t3_conversions.t3_from_canonical([w[None, :] for w in ws])` returns the same tensor as
the frontend `from_canonical` (checked against `to_dense`). The same pattern as the settled
"backend can build frames" fact.

Fix: "`W` is the `.data` of a rank-1 T3, from
[`t3_from_canonical`](#t3toolbox.backend.t3_conversions.t3_from_canonical)". The marginals backend
programs could then build `W` with it instead of taking frontend `.data` (a code change; the
maintainer's call).

**A-C3. marginals.md's table gives a wrong-number recipe for a uniform tangent vector's integral.**

- marginals.md:21 (row "Integral against weights", uniform backend): "`ut3_inner(x, W)`"; with
  marginals.md:22 (row "Any of these for a tangent vector `u`"): "`utv_to_ut3(frame, u)` first" (and
  the frontend cell: "uniform: `u.to_ut3()`").

Against the settled fact (checking.md "Uniform tangent vectors"; arithmetic.md "Uniform
supercores"): `ut3_inner` / `inner` need `ut3_squash_tails` first on `to_ut3` / `utv_to_ut3` output.
Evidence (both exports): for a uniform tangent vector and a rank-1 uniform weight T3,
`uu.to_ut3().inner(uW)` and `ut3_inner(utv_to_ut3(frame, u), W)` disagree with the dense oracle
(`False`); after `squash_tails` / `ut3_squash_tails` both agree (`True`). The page's own programs
use only the full sum, which is right without squashing, so the guard does not catch this.

Fix: in row 22's uniform cells add "then `ut3_squash_tails`" (frontend: "`u.to_ut3().squash_tails()`"),
as reproducible.md:25 and checking.md:32 already do.

**A-C4. tangent_vectors.md says uniform corewise variations cannot be built in the backend; shared_factors.md builds them there.**

- tangent_vectors.md:842: "There is no backend constructor for its variations, so build them in the
  frontend and take `.data`".
- shared_factors.md:806-822 builds them in the backend: random supercores of the shapes of `ux`'s
  supercores, with masks from
  [`ufv_variation_masks`](#t3toolbox.backend.ufv_masking.ufv_variation_masks), then retracts with
  `utv_corewise_retract`.

There is no single constructor, but the backend can build them, which is the same distinction the
settled fact draws for frames and manifold variations.

Fix: in tangent_vectors.md "Backend: uniform frames and variations", replace the sentence and the
frontend build with the shared_factors.md recipe (or say "For brevity this program builds them in
the frontend; `ufv_variation_masks` gives their masks").

**A-C5. ragged_uniform.md uses weights built from singular values, which the settled scope excludes.**

- ragged_uniform.md:347 and :504: `weights = t3t.T3Weights.from_t3svd(x)  # the singular values on
  every edge`; API reference lists `T3Weights.from_t3svd`.
- weights.md:12: "This page builds weights by hand. Weights built from singular values are not
  covered here yet". Settled fact: such weights are deliberately not covered at present.

Fix: build the weights in ragged_uniform.md's two weight programs by hand (any positive vectors of
the right lengths, as weights.md:66-80 does), and drop `from_t3svd` from its API reference. This is a
code change, so it needs `--update`.

**A-C6. Why the uniform frames need masking before `frames_equal`: the two pages give different reasons.**

- checking.md:740-742: "`frames_equal` compares raw arrays, padding included, so zero the padding
  first with `ufv_apply_frame_masks`".
- safety.md:577-578: "Mask the frames before `frames_equal`, so that the padding is ignored (on the
  unmasked data it raises)".

Evidence: `safety.frames_equal(f, f)` on the full raw data of a uniform frame raises
`AttributeError: 'int' object has no attribute 'shape'` (from the `shape` entry). So safety.md is
right that it raises. checking.md's reason (padding would be compared) applies only if a reader
passes the four supercores alone. Minor, but a reader who skips masking gets an exception, not the
silent mismatch checking.md implies.

Fix: give both pages one sentence: "`frames_equal` takes the four supercores; `ufv_apply_frame_masks`
returns them with the padding zeroed, and the full data tuple raises."

### TERMINOLOGY

**A-T1. `n` and `r` mean two things.**

- Padded sizes: create.md:397 ("the padded sizes are `N` (mode size), `n` (Tucker rank) and `r` (TT
  rank)"), errors.md:84, ragged_uniform.md:76-77, the contributor guide ("the padded sizes `N`, `n`,
  `r`").
- Rank values: ranks.md:14-15 ("`n` and `r` are the new Tucker and TT ranks"), ranks.md:28 and
  rounding.md:25 ("In the uniform backend, `n` and `r` are the rank arrays read from the masks"),
  ranks.md:67-69 (`n[i]`, `r[i]`), and the table cells `compute_minimal_ranks(shape, n, r)` on
  ranks.md, rounding.md:20, checking.md:46 and shared_factors.md:28 and :32.

A reader going from ragged_uniform.md to ranks.md meets `n` as a padded size, then as a rank.
Recommend: keep `N`, `n`, `r` for padded sizes only, and write `tucker_ranks`, `tt_ranks` (as
tangent_vectors.md:28 does: `compute_manifold_dim(shape, tucker_ranks, tt_ranks)`) for rank values.

**A-T2. "Padded widths" versus "padded sizes".**

"Padded widths": arithmetic.md:339 and :376, ranks.md:213 (and its See also note). "Padded sizes":
nine pages (create, errors, modes, numpy_jax, orthogonalize, outside_tools, ragged_uniform, ranks,
weights), the ragged_uniform.md heading "Choose the padded sizes", and the contributor guide.
Recommend "padded sizes" throughout.

**A-T3. The outer TT ranks have three names.**

"Boundary TT ranks" (eleven pages, incl. arithmetic.md:674, checking.md:623, modes.md, the
ragged_uniform.md heading "Boundary TT ranks"); "outer TT ranks" (ragged_uniform.md:147 and :152,
errors.md:271); "boundary ranks" (tensor_trains.md, six times, partly about plain tensor trains).
Recommend "boundary TT ranks" for T3s ("boundary ranks" is fine for a plain tensor train, which has
no Tucker ranks to confuse it with). Replace "outer TT ranks" on ragged_uniform.md and errors.md.

**A-T4. An edge of the TT has three names.**

"TT bond" (rounding.md:111, ranks.md:161 and :515), "TT edge" (weights.md:67), "bond" for a cut
(modes.md, "open bond"), against "Tucker edge" everywhere. Recommend "TT edge" beside "Tucker edge"
in rank and singular-value contexts; keep "open bond" on modes.md, where it names something
different (a dangling index).

**A-T5. The uniform masks are spelled three ways.**

`(tucker_mask, tt_mask)` (modes.md:445, orthogonalize.md:633, rounding.md:458, ranks.md:587);
`(tucker_edge_mask, tt_edge_mask)` (ragged_uniform.md:405, the actual `UT3Masks` field names used in
ragged_uniform.md:97's code); plain `masks` (most pages). Recommend the field names wherever the pair
is spelled out.

**A-T6. See also entries named pages in two styles.**

Most pages quote the target's title; orthogonalize.md, ranks.md, rounding.md, ragged_uniform.md,
shared_factors.md, stacking.md and compress.md used short names ("[Rounding](rounding.md)",
"[Converting between ragged and uniform](ragged_uniform.md)"), and 23 links quoted a title wrongly
("How do I round a T3?", "How do I create, read and save a Tucker tensor train?", "How do I check a
result?"). Fixed in Part B: every See also entry for a how-do-I page now quotes its exact title.
Short inline labels in running prose ("[Rounding](rounding.md)" on ranks.md:7) were left; they do not
pose as titles.

### SPELLING

**A-S1. `rank_adjustment_sweep` with and without its direction.**

- rounding.md:19 (table): `x.rank_adjustment_sweep()`, `t3_rank_adjustment_sweep(x)`,
  `ut3_rank_adjustment_sweep(x)`.
- rounding.md:141-148 and :318-319: "A `t3svd` result needs `'right_to_left'` ... in the uniform
  layer [the other direction] can silently change the tensor"; the code passes it.
- compress.md:23, shared_factors.md:29, orthogonalize.md:269: always `'right_to_left'`.

The default is `'right_to_left'` (checked in both exports), so the table's spelling works. But the
page that warns the direction matters is the one table that hides it. Recommend the explicit
`'right_to_left'` in rounding.md's table.

### DUPLICATION

**A-D1. Two tables of what safe mode checks.**

tangent_vectors.md:348-362 ("What safe mode checks") repeats a subset of safety.md:26-42 ("What each
operation checks in safe mode"). They agree today, but safety.md's is complete (corewise geometry,
shared geometry, `allclose`, `corewise_inner`) and is the one to maintain. Recommend tangent_vectors.md
keep its one sentence and the corewise-frame example, and point to safety.md for the table (Part B
added the link).

**A-D2. The uniform squash wart is shown on two pages.**

arithmetic.md:674-693 and checking.md:623-675 both demonstrate that `ut3_norm` / `ut3_inner` are
wrong on an unsquashed `ut3_add` result; checking.md:413-436 does the same for `to_ut3`. checking.md
has the fuller account (prefix masks, `use_orthogonalization=False`). Recommend arithmetic.md keep
its short demonstration (it is where a reader of `ut3_add` lands) and link checking.md's "Uniform
supercores" for the detail.

**A-D3. Safe mode under jit is explained on two pages.**

numpy_jax.md:411-438 ("Safe mode is off under jit") and safety.md:330-387 ("Jax arrays and jit").
safety.md has the full rule (`grad`, `vmap`, `checks_active`); numpy_jax.md has the example.
Acceptable as a split; each now links the other (Part B). Keep the rule on safety.md.

**A-D4. `t3svd_dense` on a stack.**

create.md:362-381 (without `stack_shape` the stack axes become modes, silently; a tolerance raises)
and compress.md:197-255 ("Stacked arrays") cover the same two behaviours. compress.md already links
create.md for the first. Recommend create.md keep the silent-modes warning and compress.md keep the
tolerance-per-element workaround, each with one sentence and a link for the other.

### BROKEN PROMISE

**A-B1. tangent_vectors.md promised a frame-equality test in the wrong section.** (fixed in Part B)

tangent_vectors.md:485-486: "[How do I check ...?](checking.md#compare-two-tangent-vectors) shows how
to test whether two frames are the same." That section shows `allclose` raising across frames;
`frames_equal` and `T3Frame.allclose` are in checking.md "Check the properties operations rely on".
Part B retargeted the link there.

**A-B2. create.md's backend tangent-vector links pointed at a frontend section.** (fixed in Part B)

create.md:47 (both backend cells, "more ways") and create.md:736 ("makes them with backend
functions") linked `tangent_vectors.md#make-tangent-vectors`, which is frontend only. Part B
retargeted them to `#backend-ragged-frames-and-variations` and `#backend-uniform-frames-and-variations`.

**A-B3. checking.md says both minimal-rank checkers are on rounding.md's "Round losslessly".**

checking.md:557-559: "`has_minimal_ranks` and `has_numerically_minimal_ranks` are shown on the
[rounding page](rounding.md#round-losslessly)". `has_numerically_minimal_ranks` is in the next
section, rounding.md "Rank that is redundant only numerically" (line 82). Recommend linking
`#rank-that-is-redundant-only-numerically` for the second.

**A-B4. safety.md says tangent_vectors.md shows the wrong number the orthogonal-frame check prevents.**

safety.md:202-204: "[tangent_vectors.md#what-safe-mode-checks] shows the orthogonal-frame check, and
[the arithmetic page] the gauge check, each with the wrong number it prevents." tangent_vectors.md
"What safe mode checks" shows only the `ValueError`; no wrong number. (The arithmetic half holds.)
Recommend either "shows the orthogonal-frame check" without the wrong-number claim, or an unsafe-mode
line on tangent_vectors.md.

**A-B5. Three pages promise pages that do not exist.**

- compress.md:258-260: "a T3 can instead be fitted from samples of it, which a later page will
  cover."
- outside_tools.md:454: "How to compute a gradient with `jax.grad` is a topic for another page."
- tangent_vectors.md:266-267: "obtaining the gradient is a topic for another page."

No how-do-I page covers fitting or gradients yet. Recommend linking the existing
[Fitting and optimization](../fitting_and_optimization.md) meanwhile (reproducible.md:28-29 already
does), and replacing the links when those pages are written.

### Checked and consistent

For the record, these were compared across pages and agree with each other and with the settled
facts: when jax recompiles (numpy_jax.md, ranks.md:239-240, ragged_uniform.md:129-130,
rounding.md:274-275); `==` and `hash` raising (arithmetic, checking, create, errors); float32
comparisons (checking, numpy_jax, outside_tools, reproducible); lossless `t3svd` and
`rank_adjustment_sweep` removing only structurally redundant rank, caps leaving waste (rounding,
compress, orthogonalize, ranks, tensor_trains); no dense compression that reads in pieces (compress);
the frame stack `C` and tangent stack `K` (errors, stacking, outside_tools, weights, numpy_jax); the
`allclose` and checker default tolerances (checking, safety); random backend tangent vectors as
`fv_variations_randn` then `tv_orthogonal_gauge_projection` (tangent_vectors, reproducible,
shared_factors, weights); the frontend `+` squashing on uniform T3s (arithmetic, checking, weights).

## Part B: links added

Every changed page passes `check_howdoi.py` (prints "ok"), run against the refactor-head export.
Eighteen pages changed; reproducible.md and weights.md needed nothing; index.md was not touched.
66 links to how-do-I pages were added (25 in the text, 41 in See also lists), 4 were retargeted, and
23 link texts that misquoted a title were corrected. No code block, output block or statement of fact
was changed.

### Links added in the text

| Page | Where | Link target |
|---|---|---|
| arithmetic.md | What raises ("no `==`") | checking.md#compare-two-t3s |
| arithmetic.md | Inner products and norms: gauge first (after "Numerical contracts lists ...") | safety.md |
| arithmetic.md | Add a tangent vector to a T3 (after "Frames and variations describes ...") | tangent_vectors.md#retract-and-transport |
| checking.md | Float32 and jax ("64-bit mode") | numpy_jax.md#float32-and-float64 |
| checking.md | Check the properties operations rely on (intro) | safety.md#what-each-operation-checks |
| checking.md | Check the properties operations rely on (two frames of one point) | tangent_vectors.md#transport |
| create.md | Random, zeros and ones (`use_jax=True`) | numpy_jax.md#numpy-or-jax-arrays |
| errors.md | Stack T3s of different ranks (`resize`) | ranks.md#raise-the-ranks |
| marginals.md | Marginals of a probability table ("no elementwise division") | arithmetic.md#what-raises |
| numpy_jax.md | Numpy or jax arrays (constructors draw from numpy's state) | reproducible.md#jax-arrays |
| numpy_jax.md | Jit-compile a function (pytrees) | outside_tools.md#pytrees-for-jax |
| numpy_jax.md | Safe mode is off under jit (closing paragraph) | safety.md#jax-arrays-and-jit |
| outside_tools.md | Tangent vectors as flat vectors ("tangent stack") | stacking.md#stacked-tangent-vectors |
| outside_tools.md | Pytrees for jax (intro) | numpy_jax.md#jit-compile-a-function |
| outside_tools.md | Pytrees for jax (`ravel_pytree`, "64-bit mode") | numpy_jax.md#float32-and-float64 |
| ragged_uniform.md | Stacked Tucker tensor trains (different ranks) | stacking.md#ranks-may-vary-across-a-uniform-stack |
| ragged_uniform.md | Weights (closing sentence) | weights.md |
| ranks.md | Raise the ranks (`sharing=`) | shared_factors.md#ranks-with-shared-factors |
| rounding.md | Choose ranks from the singular values (closing) | compress.md |
| rounding.md | Minimal ranks after a cap (`sharing=`) | shared_factors.md#round-and-read-the-group-spectrum |
| rounding.md | Tangent vectors (closing) | tangent_vectors.md#retract |
| safety.md | What each operation checks (checkers paragraph) | shared_factors.md#what-the-shared-geometry-checks |
| stacking.md | Unstack, convert back and sum (`jax.vmap`) | numpy_jax.md#vmap-and-the-stack |
| tangent_vectors.md | Random, zero and unit vectors (`to_vector`, `from_vector`) | outside_tools.md#tangent-vectors-as-flat-vectors |
| tangent_vectors.md | What safe mode checks (closing) | safety.md |

### Links retargeted (broken promises A-B1, A-B2)

| Page | Where | Old target | New target |
|---|---|---|---|
| create.md | Tangent-vector table, ragged backend cell | tangent_vectors.md#make-tangent-vectors | tangent_vectors.md#backend-ragged-frames-and-variations |
| create.md | Tangent-vector table, uniform backend cell | tangent_vectors.md#make-tangent-vectors | tangent_vectors.md#backend-uniform-frames-and-variations |
| create.md | Backend: tangent vectors (intro) | tangent_vectors.md#make-tangent-vectors | tangent_vectors.md#backend-ragged-frames-and-variations |
| tangent_vectors.md | Transport (closing) | checking.md#compare-two-tangent-vectors | checking.md#check-the-properties-operations-rely-on |

### See also entries added

| Page | Link targets added |
|---|---|
| arithmetic.md | tangent_vectors.md, checking.md, weights.md, safety.md |
| checking.md | tangent_vectors.md, safety.md, numpy_jax.md#float32-and-float64 |
| create.md | compress.md, tensor_trains.md, reproducible.md |
| errors.md | ranks.md |
| marginals.md | modes.md |
| numpy_jax.md | safety.md#jax-arrays-and-jit, outside_tools.md#pytrees-for-jax, reproducible.md#jax-arrays |
| orthogonalize.md | tensor_trains.md#backend-plain-tensor-trains |
| outside_tools.md | numpy_jax.md, stacking.md#stacked-tangent-vectors |
| ragged_uniform.md | stacking.md#stacked-uniform-tucker-tensor-trains, tangent_vectors.md#uniform-tangent-vectors, weights.md#uniform-objects, numpy_jax.md#uniform-objects-under-jit |
| ranks.md | shared_factors.md#ranks-with-shared-factors |
| rounding.md | compress.md, ranks.md, orthogonalize.md, stacking.md, tangent_vectors.md#retract, shared_factors.md#round-and-read-the-group-spectrum |
| safety.md | shared_factors.md#what-the-shared-geometry-checks, errors.md |
| shared_factors.md | safety.md |
| stacking.md | numpy_jax.md#vmap-and-the-stack, errors.md#combine-two-t3s |
| tangent_vectors.md | safety.md, outside_tools.md#tangent-vectors-as-flat-vectors, shared_factors.md#tangent-vectors, weights.md#tangent-vectors |
| tensor_trains.md | compress.md#other-formats, modes.md, errors.md |

Each See also list now leads with the how-do-I pages, by closeness, then the design pages, then the
back link. Existing how-do-I entries with a short name were rewritten to the exact title
(orthogonalize, ranks, rounding, ragged_uniform, shared_factors, stacking, compress), and a few
gained a section anchor (stacking.md's arithmetic, rounding and ragged_uniform entries).

### Link texts corrected to the exact title

| Page | Lines | Was |
|---|---|---|
| arithmetic.md | 216, See also | How do I round a Tucker tensor train? |
| checking.md | See also | How do I round a Tucker tensor train? |
| compress.md | See also (4) | How do I round a Tucker tensor train?; How do I create a Tucker tensor train?; How do I change the ranks?; "convert between ragged and uniform?" (also split into its own entry) |
| create.md | See also | How do I round a Tucker tensor train? |
| errors.md | See also | How do I move between tensor trains and Tucker tensor trains? |
| marginals.md | 88, See also | How do I round a Tucker tensor train? |
| modes.md | 243, See also (3) | How do I change the ranks? (twice); How do I sum, average or marginalize over modes?; How do I move between tensor trains and Tucker tensor trains? |
| numpy_jax.md | See also (2) | How do I create a Tucker tensor train?; How do I check a result? |
| outside_tools.md | See also (2) | How do I create, read and save a Tucker tensor train?; How do I check a result? |
| stacking.md | 333 | How do I convert between ragged and uniform? |
| tangent_vectors.md | 436, See also | How do I round a T3? |
| tensor_trains.md | See also (2) | How do I create a Tucker tensor train?; How do I round a Tucker tensor train? |
