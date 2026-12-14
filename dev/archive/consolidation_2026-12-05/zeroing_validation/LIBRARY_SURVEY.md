# The zeroing guidelines applied to the uniform layer: a survey

*Read-only survey, 2026-12-05, on `HEAD` = `53f22f80`. Decisions come from `docs/contributor/padding_zeroing_guidelines.md`
alone (nothing under `dev/` was read). Scripts and outputs: the scratch folder
`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/zeroing_library_survey/`
(listed at the end).*

## Summary

- **Reading: 6 findings.** Two change real values with *finite* junk: `UT3Variations.sum_stack` over a stack whose
  masks vary (relative change ~3e2), and the backend `ut3svd_supercores`, which reads the TT supercore's padding and
  states a precondition only for the Tucker one (dense result changes by ~8e9). The other four need `inf`/`nan` in the
  padding, which the library's design docs forbid (`docs/uniform_equivalence_contract.md` §"What the padding may hold":
  core padding "must be finite"), but the page says "never a multiply". The big one is the three product-mask
  chokepoints (`ut3_apply_masks`, `ufv_apply_frame_masks`, `ufv_apply_variations_masks`): about 40 public calls give
  `nan`, raise `LinAlgError`, or flip a verdict. That includes the three same-frame guards and the page's own example
  ("an object with `nan` in its padding equals itself"): `x.allclose(x)` raises. A 16-line scratch patch switching
  those three functions to selection fixes every case in my table but two, `ut3_sum_stack` and the tied
  `utv_to_ut3`, which need about a line each.
- **Returns junk where the page would zero: 10 findings** (5 sure, 5 lean). Sure: tensor `+`/`-` and `sum_stack` (the
  page's own worked case), `left/right_orthogonalize_tt_cores`, and `apply_masks` (×3), which returns `nan` padding
  for `nan` input. One change in `ut3_squash_tails` would fix `+`, `-`, `sum_stack` and `squash_tails` together.
- **Carried but returned as a new object: 1 finding, minor** (`LocalModel.batch` rebuilds its container). Every frame
  identity check (22) holds.
- **The page fell short in 6 places.** The largest: it has no answer for a library-wide *finite*-padding contract
  stated in a design doc, as opposed to a docstring's "zero padding in".

## How the survey was done

I built padded objects with every kind of padding: `N > max(shape)`, `n` and `r` above the ranks, and a stack of two
elements with different ranks. I then called each public function three ways: on clean inputs, with finite junk
(`1e3 · N(0,1)`) in every padded slot, and with `nan`/`inf` junk. For each output I compared its real slots with the
clean run's, counted the non-zero and non-finite padded slots in every piece, and checked `is` for carried frames.
The real slots come from each object's own masks, through the library's chokepoints applied to ones
(`common._supercore_real_slots`). Geometry calls were also run under `safety.unsafe()`, with one input junked at a
time, so that the safe-mode checks would not hide what the computation itself reads. I read the code of every
candidate before reporting it. Everything ran on numpy, against a `git archive HEAD` copy, one small process at a
time.

Baseline: with **clean** inputs, every *made* output I measured has zero padding. The library never leaves stale
values from its own computation. Every finding below is about junk that came in.

## 1. Reading

| # | Function (file:line at HEAD) | What it reads | Measured | Page | How sure | Change |
|---|---|---|---|---|---|---|
| R1 | `UT3Variations.sum_stack` (`uniform_frame_variations_format.py:894`) → `ufv_variations_sum_stack` (`backend/ufv_operations.py:198`) | It sums the supercores as stored and ORs the masks. On a stack whose masks vary (a frame stack `C`), one element's padding lands in a slot that is real in the union. | Finite junk: the real slots of the sum change by 2.1e3 (scale 7.8). `nan` junk: `nan` in real slots. With clean padding the result equals the sum of the real parts. | Reading, "close to absolute". The docstring anticipates varying masks ("a no-op for a same-mask stack"). | sure | 2–3 lines: select (`_select_real_slots`) before the sum |
| R2 | `ut3_svd.ut3svd_supercores` (`backend/ut3_svd.py:321`), in `__all__` | The `tt_supercore`'s padding. The docstring marks only `tucker_supercore` "(assumed masked)". | Finite junk in the TT padding only: the result's dense tensor changes by 8.1e9 (relative), with and without `content=`. | "A raw primitive that needs zero padding in and does not say so in its docstring." `ut3svd` itself masks first, so only raw callers are exposed. | sure | 1 line: state "(assumed masked)" on the TT argument, or mask it |
| R3 | The three chokepoints that "zero the padding by multiplying through the masks": `ut3_masking.ut3_apply_masks` (`backend/ut3_masking.py:52`), `ufv_masking.ufv_apply_frame_masks` (`backend/ufv_masking.py:89`), `ufv_masking.ufv_apply_variations_masks` (`:146`). Every read that "masks on entry" through them. | `0 · inf = nan`: `inf`/`nan` in core padding reach real results. | Finite junk: no real value changes anywhere (the documented contract holds). `nan`/`inf`: see the list below. | "must select the real slots first (`where(mask, x, 0)`, never a multiply)". The exception ("a raw primitive that states 'zero padding in' … in its docstring") does not apply: the precondition is "finite", and it lives in a design doc. See "Where the page was not enough", 1. | sure on the page's terms; conflicts with a documented library contract | ~16 lines in two files (scratch patch, `patched/`). It fixes every R3/R4 row of `repro_reading_product_masks.py`. Also update the contract paragraph (`docs/uniform_equivalence_contract.md:118`), and the `cores='finite'` rows of `tests/test_junk_coverage.py` could move to hostile junk. |
| R4 | The same-frame guards: `UT3Tangent._check_same_tangent_space` (`uniform_manifold.py:264`, used by `+`, `-`, `corewise_inner`, `weighted_inner`, `allclose`, `UNIFORM_MANIFOLD.inner`), `UT3Tangent.stack_tangents` (`uniform_manifold.py:821`), `fitting._require_at_frame` (`fitting.py:706–713`, the `LocalModel` trial-tangent guard) | They compare product-masked copies of the two frames. | A copy of the frame with `nan`/`inf` padding is judged "a different tangent space" and the call raises (finite padding passes). The same holds for a `LocalModel` trial tangent at such a copy (`repro_guard_localmodel.py`). | Worked case "a guard that compares two frames": it may mask copies, but this is reading. | sure | Fixed by R3, or 3 one-line switches to `_select_real_slots` |
| R5 | `ut3_linalg.ut3_sum_stack` (`backend/ut3_linalg.py:95`, line 118), behind `UniformTuckerTensorTrain.sum_stack` | It builds the block diagonal with `einsum(..., I_S, I_S, I_S)`, so element `s`'s padding times 0 lands in element `x`'s real slots. | `nan` junk: 77 real slots non-finite at HEAD, still 45 with the R3 patch. Finite: unchanged. | never a multiply | sure | 1 line: select on entry |
| R6 | `utv_operations.utv_to_ut3(shared_data=…)` (`backend/utv_operations.py:226`), behind `shared(UNIFORM_MANIFOLD).retract` | It hands the raw `(tkv, ttv)` to `sharing.fv_tied_ambient_directions`, which multiplies the padding by the companion's zero rows. | `nan`/`inf` junk in the variations: `LinAlgError` at HEAD and with the R3 patch. Finite: unchanged. | never a multiply | sure | 1 line: select the variations before the tied solve |

**R3: the calls affected** (`repro_reading_product_masks.py`; each gives the same result as clean with finite junk):

| Behaviour with `nan` or `inf` in the padding | Calls |
|---|---|
| Raises `LinAlgError` | `UT3.norm()`, `inner()`, `allclose(self)`, `t3svd`, `rank_adjustment_sweep`, the four `*_orthogonalize_*`, `UT3Frame.from_ut3` / `UNIFORM_MANIFOLD.frame` / `ut3_orthogonal_representations` / `ut3svd_orthogonal_representations` / `orthogonalize` / `padded` / `UT3Tangent.align_padded` / `ufv_aligned_padded_frame`, `UT3Frame.allclose(self)`, `ut3_weighted_norm`, `UT3Weights.from_ut3svd`, `shared(UNIFORM_MANIFOLD).frame` / `project_ambient` |
| Real result `nan` | `UT3.norm(use_orthogonalization=False)`, `inner(..., False)`, `to_dense`, `x + y`, `squash_tails`; `UT3Frame.orthogonality_residual`; `UT3Tangent.gauge_residual` (frame or variations junk); under `unsafe()`, `UNIFORM_MANIFOLD.project` / `project_oblique` / `project_ambient` / `transport` (frame, variations or gradient junk) and the shared `project`; `utv_corewise_lift`, `utv_corewise_lift_transpose`; `ut3_inner_product`, `ut3_precompute_inner_product_sweep`, `ut3_inner_product_corewise_transpose` / `_hessian` |
| Verdict flips (`True` → `False`) | `UT3Frame.is_orthogonal`, `has_numerically_minimal_ranks`, `UT3Tangent.is_gauged`. In safe mode this is how the geometries refuse: `project`, `project_oblique`, `project_ambient`, `transport`, `retract`, `norm` raise "requires an orthogonal frame" for a frame that is orthogonal. |

Robust to `nan`/`inf` today (they select): `UT3Tangent.to_ut3` (with and without the shift), `UNIFORM_MANIFOLD.retract`,
`UT3Tangent.corewise_inner` / `corewise_norm` / `weighted_*` / `allclose`, `UT3Variations` / `UT3Weights` /
`UT3FrameWeights` / `PackedVectors.allclose`, every `corewise_equal`, `consistency_residual`, the sharing residuals,
the `to_t3*` gathers, and the whole sampling surface (`tests/test_junk_coverage.py`).

## 2. Returns junk where the page would zero

Each count is non-zero padded slots / padded slots of that piece, given finite junk in the inputs' padding. Clean
inputs give 0 everywhere (`repro_returns_junk.py`, `returns_junk_output.txt`).

| # | Function (file:line) | Pieces and what they hold today | Page decides | How sure | Change |
|---|---|---|---|---|---|
| J1 | `UniformTuckerTensorTrain.__add__` / `__sub__` (`uniform_tucker_tensor_train.py:705/720`; `ut3_linalg.ut3_add:61` then `ut3_squash_tails`) | Tucker supercore: both inputs' junk, 174/174. TT: zeroed by the squash's product, 0/2796, but 294 `nan` with `nan` input. Raw `ut3_add`: 852 junk. | Worked case "adding two tensors": zero throughout. | sure | 1–2 lines; see the note under the table |
| J2 | `__mul__` / `__rmul__` / `__truediv__` / `__neg__` (`:646–704`; `ut3_linalg.ut3_scale:51`) | Tucker: 87/87 (one slice scaled, the rest passed through). TT: passed through, 339/339. | Q2's example ("a rescaled tensor … nothing promises how it is represented") and the rescaling worked case: zero throughout. Q4 pulls against: the op scales one slice, and the selection touches everything. But "look past the function": what follows (`+`, norms, SVD) is expensive. | lean | 2 lines in `ut3_scale` |
| J3 | `UniformTuckerTensorTrain.sum_stack` (`:723`) | Tucker: 87/87. TT: zeroed by the squash (finite only). | Same as adding (a new tensor assembled from the stack). | sure | as J1 |
| J4 | `squash_tails` (`backend/ut3_operations.py:72`) | Tucker: passed through, 87/87. TT: product-masked, 0 finite / 147 `nan`. | A new representation of one tensor: by the rescaling case, zero throughout. | lean | 1–2 lines |
| J5 | `left_orthogonalize_tt_cores` / `right_orthogonalize_tt_cores` (`backend/ut3_orthogonalization.py:235/248`) | Tucker: passed through, 87/87. TT: clean. | The rescaling case ("half not recomputed is still one new tensor"), and Q4: the sweep is expensive, so the selection is noise. | sure | 2 lines |
| J6 | `apply_masks()` on `UniformTuckerTensorTrain` (`:557`), `UT3Frame` (`uniform_frame_variations_format.py:214`), `UT3Variations` (`:732`); also `ufv_compact_frame` (`backend/uniform_padded_frames.py:720`, docstring "junk zeroed"), the TT piece of J1/J3/J4, and `shared(UNIFORM_COREWISE).project` | Finite junk: zeroed. `nan` junk: every padded slot `nan` (87+339, 1104, 426; compact frame 1104 of 1849). | The function's contract (Q2) is to zero the padding, and it hands back `nan`. | sure | Fixed by R3 |
| J7 | `UT3Weights.concatenate` / `kronecker` (`uniform_tucker_tensor_train.py:1662/1668`; `ut3_operations.py:332/359`); `UT3FrameWeights.concatenate` / `kronecker` (`uniform_frame_variations_format.py:1327/1331`; `ufv_operations.py:848/863`) | All padding junk: 10+20, 31+54, 20+20+26+26, 62+62+73+73. | Q1: "entries of several inputs combined into a new structure are made, even if no arithmetic is done." The docstrings say "garbage padding stays in the padding" by design. | lean | 1–2 lines each |
| J8 | `ut3_absorb_weights` (frontend `uniform_tucker_tensor_train.py:1798`; backend `ut3_operations.py:193`) | Tucker 43/43, TT 172/172. | A new tensor made from two inputs: zero. Its docstring argues "garbage-transparent; do not add a defensive entry-mask". That is right about the *read*; it does not decide the *return*. | lean | 1–2 lines, plus the docstring |
| J9 | `sharing.ut3_tie_tucker_factors` (`backend/sharing.py:378`; used by `shared(...).frame` on uniform points and `fitting._tied`) | Tucker: the group mean of the junk, 50/50. TT: passed through, 176/176. Through it, `shared(UNIFORM_COREWISE).frame(x)` carries the junk into all four frame stores. | Like rescaling: one new tensor, zero throughout. The docstring "garbage-transparent" is about reading. | lean | 1–2 lines |
| J10 | `geometry.ufv_base_point_tangent` (`backend/geometry.py:138`; `UniformManifoldGeometryOps.point_tangent`) | The last TT variation slice is the frame's last left core, padding included: 60/172. | A new tangent: zero. Q5: only the masked `inner` reads it, so nothing breaks today. | lean, tentative | 1 line |

Note on J1, J3 and J4: `__add__`, `__sub__` and `sum_stack` all end in `ut3_squash_tails`. If `ut3_squash_tails`
selected both supercores (instead of a product mask on the TT one and passing the Tucker one through), all three would
be fixed in one place, with no extra pass. J2 is then the only scaling path left (`-y` inside `x - y` would be selected
twice; that is harmless).

**Borderline, not counted** (the page names adding two tangents as borderline, so I did not force a decision). In each
case the variations' padding carries the inputs' junk, and the frame is carried and the same object:
`UT3Tangent.__add__` / `__sub__` / `__mul__` / `__neg__` / `normalized` / `sum_tangents` / `absorb_weights`;
`UT3Variations.__add__` / `__sub__` / `__mul__` / `__neg__` / `sum_stack` over `K` (same masks);
`ufv_absorb_weights`. My lean: leave them as they are. These are cheap entrywise ops used inside solver loops, and the
solver's own projections (`project`, the model's `gradient` and `hessian`) already return zero padding.
`absorb_weights` partly zeroes today, by accident: the weights' zero padding multiplies the variations' padding on the
rank axes (27/87 slots non-zero remain, on the mode axis).

## 3. Carried but returned new

| # | Function | Today | Page | How sure | Change |
|---|---|---|---|---|---|
| C1 | `LocalModel.batch` (`fitting.py:912`) | Every access builds a new frontend `LeastSquaresBatch` and new `PackedVectors` wrappers, around the caller's own arrays. `model.batch is batch` is `False`; `model.batch.sample.array is batch.sample.array` is `True`. Documented ("rebuilt from the backend model's"). | Worked case: "a batch held by a model: hand the data back as it came". The data is the same; the containers are not. Q5, first case: nothing compares batches by identity. | borderline; leave | — |

Nothing else came back new. Every carried frame is the given object (22 `is` checks): `project`, `project_oblique`,
`project_ambient`, `transport` (the new frame given), tangent `+`, `-`, `*`, `-v`, `normalized`, `absorb_weights`,
`stack_tangents`, `sum_tangents`, `unstack_tangents`, `UT3Tangent.zeros` / `unit`, `UNIFORM_MANIFOLD.randn`,
`UNIFORM_COREWISE.project`, the shared `project` / `project_ambient`, `local_model(frame=F).frame`, and the model's
`gradient`, `hessian` and `gn_hessian` frames. `uniform_minimal(x) is x` when `x` is minimal. `LeastSquaresBatch.take`
hands the batch's padding back as given.

## In line with the page (checked, by family)

- **Reads that select (robust to finite, `nan` and `inf`): 22.** `corewise_equal` on 6 classes; `allclose` on
  `UT3Variations`, `UT3Weights`, `UT3FrameWeights`, `UT3Tangent`, `PackedVectors`; `UT3Tangent.corewise_inner` /
  `corewise_norm` / `weighted_norm` / `weighted_inner`; `UNIFORM_COREWISE.inner`; `UT3Frame.consistency_residual`;
  `has_shared_tucker_factors`, `ut3_sharing_residual`; `UT3Weights.is_consistent_with`; the `to_t3*` gathers;
  `LeastSquaresBatch.data_metric`; `PackedVectors.unpack`.
- **Made outputs zeroed, `nan` input included: 25.** `UT3Tangent.to_ut3` (both forms); `UNIFORM_MANIFOLD.retract`;
  `UNIFORM_COREWISE.project` / `retract`; shared corewise `retract`; `reciprocal` / `sqrt` on both weight classes;
  the `LocalModel` gradient / Hessians / retract and `newton_cg` / `gradient_descent` results (finite junk; the rest of
  the optimizers are rows in `test_junk_coverage`); `UT3Tangent.zeros`, `zeros_like`; the constructors `zeros`, `ones`,
  `randn` (UT3), `random_orthogonal` (frame, manifold), `UNIFORM_*.randn`; the `from_t3*` conversions (tensor, frame,
  variations, tangent, both weights); `PackedVectors.pack`.
- **Made outputs zeroed for finite junk (`nan` only through R3): 24.** `t3svd`, `rank_adjustment_sweep`,
  `down` / `up` orthogonalization, frame `from_ut3` / `orthogonalize` / `padded`, `align_padded`, the aligned loop,
  `ufv_compact_frame`, the manifold `project` / `project_oblique` / `project_ambient` / `transport` (variations),
  `utv_corewise_lift` and its transpose, `ut3_inner_product_corewise_transpose` / `_hessian`, `UT3Weights.from_ut3svd`,
  `ut3svd_orthogonal_representations`, and the shared manifold `frame` / `project` / `project_ambient` / `retract`.
- **Carried and handed back as given: 18.** `reverse` (tensor, frame, variations, tangent); `stack` / `unstack`
  (tensor, frame, variations, the tangent's `K` and `C`); `copy`, `to_numpy`; `ut3_pad_ranks`; `UT3Frame.to_ut3` (see
  "Where the page was not enough", 6); `UNIFORM_COREWISE.frame` (the point's `B`, `G`); `UT3FrameWeights.from_ut3weights`
  (slices); `LeastSquaresBatch.take` / `unpack`; `save` / `load`.

Not a finding: `UT3Variations.unit(..., masks=...)` with the entry in a padded slot puts a 1 in the padding (2 slots).
The docstring already says the entry must land in a real slot, and this is the caller's request.

## Where the page was not enough

1. **A library-wide "finite padding" contract (R3).** The page says reads must select ("never a multiply"), and its
   only exception is "a raw primitive that states 'zero padding in' as a precondition in its docstring". The library
   states a *weaker* precondition, *finite* padding, *library-wide*, in a design page
   (`docs/uniform_equivalence_contract.md`, "the rest of the uniform library masks by a product … so the padding of a
   uniform tensor's cores must be finite") and in the tests (`tests/_hostile.py`: "the users' contract"). The page does
   not say whether such a contract counts. I followed the page's letter (R3 is a finding). The fix is cheap (Q4 does
   not push back), but it overturns a documented decision. That is Nick's call.
2. **Docstrings that argue for junk-through.** `ut3_absorb_weights` ("Do not add a defensive entry-mask"),
   `ut3_concatenate_weights` ("garbage padding stays in the padding") and `ut3_tie_tucker_factors`
   ("Garbage-transparent") explicitly keep junk in the padding, on the grounds that padding is "don't-care". Q2 says
   look at the docstring for the contract, but these describe what happens, not a promise anyone relies on. The page
   does not say which wins: an explicit docstring rationale, or the principle "strict in what you produce". I leaned
   to the principle (J7–J9, "lean").
3. **Scaling a tensor (J2).** Q4 ("a small helper … a full selection can cost as much as the function") and "look past
   the function too" pull opposite ways. The rescaling worked case settles the direction but not the confidence.
4. **Tangent-level scaling and absorb.** Two worked cases pull in different directions: "rescaling the coordinates of
   a tensor" says zero throughout, while "adding two tangents" is borderline (cheap, inside solver loops). I put
   `UT3Tangent.__mul__`, `normalized` and `absorb_weights` with the borderline. A reader could take the rescaling case
   and zero them.
5. **"As it came" for a container (C1).** Q1 says carried means "the same object, not an equal copy". For
   `LocalModel.batch` the arrays are the same objects, but the batch and `PackedVectors` wrappers are new. The page
   does not say which level must be identical.
6. **`UT3Frame.to_ut3` vs the worked case `to_ut3`.** The worked case "building a tensor from a tangent (`to_ut3`) →
   zero" shares its name with `UT3Frame.to_ut3`, which re-bundles one input's two arrays (Q1: carried; cheap; a view of
   the base point). I decided carried and in line, but a skim of the table points the other way. The worked case's
   reason ("assembled from inputs") is what separates them.

## Not covered

- jax: jit, tracers, float32. Everything ran on numpy. The R3 patch was checked only against my tables, not against
  the test suite (no suite was run, by instruction). Under jax, `where` differentiates cleanly here because the dead
  branch is the constant 0, but that is not tested.
- The sampling engine internals (`sampling_definitions`, `sampling_steps`, `sampling_variables`, `jets`) and the
  `LeastSquaresOracle`: I relied on `tests/test_junk_coverage.py`, which junks them with `inf`/`nan` (I read its case
  list; I did not re-run it).
- `mc_sgd` and `adam` on a uniform point (rows in that test), `regularization`'s uniform path, `optimizer_display`, and
  the shared geometries with weights or with `align_padded(sharing=…)`.
- The ragged layer, and `data_preparation`'s ragged functions (no padding). Stacked optimization (refused by the
  library).

## Scripts (scratch folder above)

| Script | What it shows |
|---|---|
| `harness.py`, `runner.py` | builders, junk filling, padded-slot counts, real-slot comparison |
| `s1_ut3.py` … `s7_padded_ctor.py`, `s6b_shared.py` | the broad sweeps by family (tensor; frame / variations / tangent / geometries; weights and stacks; fitting and packing; `unsafe()` one-input junk; backend linalg and sharing; padded frames and constructors) |
| `repro_reading_product_masks.py` | R3 and R4: finite / `nan` / `inf` table. Run it with `PYTHONPATH=head` (HEAD) and with `PYTHONPATH=patched` (the 16-line chokepoint patch). |
| `repro_reading_sum_stack_and_svd.py` | R1 and R2 (finite junk changes real values) |
| `repro_reading_sumstack_tied.py` | R5 and R6 (fail on HEAD and on the patched copy) |
| `repro_guard_localmodel.py` | R4 through `LocalModel` |
| `repro_returns_junk.py`, `returns_junk_output.txt` | J1–J10 and the borderline rows, per piece |
| `head/`, `patched/` | the HEAD copy, and the same with `ut3_masking.py` / `ufv_masking.py` switched to selection |
