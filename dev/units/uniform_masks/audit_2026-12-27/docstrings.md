# Docstrings and doctests: the old uniform modules against `t3toolbox/uniform/`

Branch `uniform-masks`, commit dc3fade99, 2026-12-27. Read-only. **[run]** marks what was checked by running the new code, or a documentation build of a copy.
Files. Old: `uttt` = `uniform_tucker_tensor_train.py`, `utv` = `uniform_tangent_vectors.py`, `cwv` = `corewise_vectors.py`, `man` = `manifold.py`.
New: `ttt` = `uniform/tucker_tensor_train.py`, `tv` = `uniform/tangent_vectors.py`, `ts` = `uniform/tangent_sampling.py`, `cv` = `uniform/corewise_vectors.py`, `mf` = `uniform/manifold.py`.

## The short answer

| | Count |
|---|---|
| Pairs compared (class, method, function; from the table of the earlier audit) | 249 |
| **restore**: a user of the new function needs it | 22 |
| **shorten**: needed, in fewer words than before | 44 |
| fine | 183 |
| Module docstrings, counted apart: restore / shorten | 2 / 2 |
| Old docstrings of these pairs with a doctest; the new one has none | 67; 50 |

Most of the shortening is good. The one-line definitions are usually clearer than the old ones, and shapes moved into the types. What is lost sits in three places: the **classes**, which
no longer say what their arrays mean; the **caveats**, which a user finds only by getting a wrong or poor answer; and the **examples**: 80 of the 96 public functions have none.

## What matters most

### Losses

| # | Loss | Old | New |
|---|---|---|---|
| 1 | **What the arrays of a frame, a point, a vector and a covector are.** Gone: the drawing of a padded slice with its masks, the table of which mask reads which axis, the diagram of the left-canonical point, the tensor of a vector as a sum of `2d` networks, and when two arrays are the same vector or covector. The frame's docstring says "four families" and "four kinds of edges" and names neither. Drafts 1 to 4 | utv:211, 984, 1910, 2426 | tv:46, 342, 371, 390 |
| 2 | **A retraction above minimal rank** is of first order only, may leave redundant ranks, and what removes them. Draft 6 | man:525 | mf:133 |
| 3 | **The metric counts the boundary legs in**, and how to get the one with a leg closed; the three projections told apart by type. Draft 5 | man:311, 437 | mf:61, 110 |
| 4 | **In the core space the Gauss-Newton Hessian is singular**, and Newton needs a regularizer. The flagship optimizer is Newton-CG, so this is the first thing its user meets there. Draft 7 | man:1282 | mf:495 |
| 5 | **Which way to sweep.** `rank_adjustment_sweep` in the other direction leaves redundant ranks without a word. The rule is kept; what happens otherwise, the example, and what `sharing` changes are gone. Draft 8 | uttt:2281 | ttt:801 |
| 6 | **How to close a sum in one environment**: `np.concatenate([a, a])`, and `np.tile(a, k)` for a summed stack. `direct_sum_stack` no longer says that it is a sum. Draft 10 | uttt:1080, 1149 | ttt:180, 204 |
| 7 | **Ranks that vary over the stack**, which only the uniform layer has: no new docstring shows them. Draft 9 | uttt:2512 | ttt:397 |
| 8 | **The bare dot is not the metric.** `tangent_coordinate_dot` no longer names `MANIFOLD.inner`, which gauges first | utv:2101 | tv:1071 |
| 9 | **What an argument means**, where it is no plain array: `index` of `tangent_unit`, `scales` of `unscale_modes`, the matrices of the two `*_boundaries` | utv:1741, 1976; uttt:908, 1713 | tv:855, 930; ttt:170; cv:293 |
| 10 | `project_ambient` has no example and no longer says row by row how a matrix attaches `z`; `norm` no longer says that `jax.grad` through it is finite on padded trains (still true [run]); `from_t3` no longer says that padding never truncates | man:588; uttt:1229, 751 | mf:159; ttt:453, 351 |

### Four things that go through all the files

| # | What | Evidence | What to do |
|---|---|---|---|
| S1 | **Words in a trailing comment of a signature reach neither the documentation pages nor `help()`.** `docs/conf.py` shows a signature as written only if it has no `Spec`, and nearly all of these have. So for a reader of the pages there is no account anywhere of `masks=None`, of `sharing` ("a hashable group label per mode"), `atol=None`, `assume_orthogonal`, `already_left_orthogonal`, `compiled`, `sum_over_samples`, or of the new masks of `t3svd`. The old docstrings said most of these in the text | the page of `rank_adjustment_sweep`, built from a copy, shows `sharing – len=d` and nothing else [run] | One decision for the maintainer. Either the pages also show the comments (a change in `conf.py`, which serves the whole library), or the few arguments that need words get them in the docstring. I would do the first: it says each thing once |
| S2 | **Forgetting the masks is guarded; passing the wrong ones is not, and no docstring says so.** The old objects could not be mixed up | `ut3.norm(y, masks_of_another)` gives 26.08 for 73.47, no error [run] | One sentence in the package docstring (below) |
| S3 | **Links that go nowhere.** `:py:func:`~t3toolbox.uniform.entries`` and the like: the pages document an object in the module that defines it, not in the package. 11 places: tv:346, 602, 723, 743; ts:37, 77, 121; mf:96, 117, 565, 580. Also bare `entries`, `apply`, `probe`, `UT3Supercores` in `corewise_vectors.py`, and every `UT3Masks.x`, `UT3FrameMasks.x`, whose classes are still in the old files | a build with `-n` on a copy [run]; the gate builds without `-n` and does not see them | Name the defining module, `~t3toolbox.uniform.tucker_tensor_train.entries`. The mask classes solve themselves only for names in the file they move to |
| S4 | **Few ways onward.** The old uniform docstrings pointed to the ragged twin for the full account and to nine docs pages. The new ones link `/boundary_legs` 7 times, `/entries_apply_probe` once, and nothing else | counted | Worth one link each: `/uniform_ranks_and_varieties` (`UT3Supercores`, `t3svd`), `/sharing` (`t3svd`, `minimal_ranks`, `shared`), `/frame_variations` (`gauged`, frame), `/t3svd_minimal_ranks` (`rank_adjustment_sweep`), `/sampling_variables` (`compiled`), `/uniform_equivalence_contract` (package) |

### Wrong, unclear, or less than the function does

| # | Where | What it says | What is so |
|---|---|---|---|
| W1 | `base_point_consistency_residual` tv:649 | "relative to its norm" | It is divided by `max(1, norm)`. A point of norm 1e-4 with all Tucker centers half too large gives 5e-5, not 0.5 [run]. Say "relative to its norm, or to 1 if that is smaller"; or the normalization is the mistake, a question for the maintainer |
| W2 | `is_left_orthogonal`, `is_right_orthogonal` ttt:724, 734 | "the TT cores are left-orthogonal" | All but the last (the first): that core carries the rest and is not looked at [run]. The old text had the same fault |
| W3 | `corewise_equal` ttt:544 | "`False` on any mismatch, never an error" | `AttributeError` if the other is not a `UT3Supercores` [run]. The earlier audit has it as B1: fix the code |
| W4 | `UT3CotangentSupercores` tv:390, `UT3CorewiseCotangentSupercores` cv:149, the three `*_corewise_transpose` cv:426, 457, 504 | a covector "such as the gradient" | The gradient is a vector, the Riesz image of the derivative, as `riesz` itself says (mf:100). The library is strict about this: write "the derivative" |
| W5 | the six transposes, the three Hessians, cv and ts | nothing | Numbers stand at slots that are not in use, where the old results had zeros: 159975 for a squared norm of 85593 [run]. Add to `apply_corewise_transpose` and `tangent_apply_transpose`: "What stands at the slots not in use is arbitrary: before giving the raw arrays to another library, set it to zero." No public function does that for a covector; `tangent_apply_masks` is for vectors. That gap is for the maintainer |
| W6 | `COREWISE.randn` mf:617, `MANIFOLD.randn(entrywise=True)` mf:220 | "A standard Gaussian vector" | The draw also fills the unused slots: raw squared norm 129.6 for 67.7 [run]. The same sentence |
| W7 | `UT3ManifoldGeometry` mf:61 | "a T3 with its two masks ... the frame's four"; "the padded widths are those of `x` after the first step" | "Two", "four" count arrays that the user holds as one object. Which `x`, which step? Measured: a retracted T3 keeps its widths from then on; the first can be narrower, `n = 5` to `4` where the modes have size 4. "From the first retraction on the widths stay, so in a loop only the masks can change" |
| W8 | `frame_has_minimal_ranks` tv:749 | "No function needs it." | Reads as if the function had no use. "No function here asks for minimal ranks." |
| W9 | `project_ambient` mf:159 | "`z` and the frame stand in one environment" | Unclear without /boundary_legs, which is not linked. "By default the legs of `z` are those of the frame, slot `k` with slot `k`: ..." |
| W10 | `UT3Masks`, `UT3FrameMasks`, `PackedVectors` (shared, uttt:60, 411, utv:52) | speak of `aux_data`, "jit cache key", `UniformTuckerTensorTrain` | They are public names of the new package. The mask classes give the user neither the shapes in words nor an example, only jit internals. To rewrite when they move |

## Module docstrings

| Old | New | Lost | Judgement |
|---|---|---|---|
| uttt:1 | `uniform/__init__.py`, ttt:5 | What the padded sizes `n`, `r`, `N` are; **that the uniform layer is a faster ragged one, equal to it on the slots in use** (/uniform_equivalence_contract); per-mode objects are `PackedVectors`. The new example is excellent | **restore**. After the first paragraph of the package: "It is the ragged layer padded to common sizes, for jax: what a function gives at the slots in use is what the ragged one gives (:doc:`/uniform_equivalence_contract`). Vectors for each mode are held alike, in a :py:class:`PackedVectors`." After the sentence on `None`: "Give the masks that came with the arrays: others of the same widths give a wrong number and no error." |
| utv:1 | tv:5, ts:5 | that a frame's masks read everything at it | shorten: "Everything at a frame is read through the frame's masks." |
| cwv:1 | cv:5 | **What the core space is**: flat, no frame, no base point; the functional `Σ <g, v>`; the metric, the Riesz map and the retraction | **restore**, three sentences: "The core space of T3s of fixed shapes is flat: a point is a T3's cores, a vector a pair of arrays of their shapes, with no frame. A covector is the same kind of pair, read as `v -> the dot of the entries in use`. The geometry is ``ut3.COREWISE``." |
| man:1 | mf:5 | "A geometry is three choices: how a frame is put at a point, the metric, and the retraction" | shorten: that sentence |

## Doctests

| | Count |
|---|---|
| Public functions of the new package | 96, **16 with a doctest**, 80 without |
| Public methods with a doctest | `segment`, `narrowed`, `*` of `UT3Supercores`; **none of the 24 methods of the geometries** |
| Classes with a doctest | the 3 geometries; none of the 7 classes that hold arrays |
| Docstrings with one in the new package, the package's own included | 23 |
| Old doctests with no successor on the same function | 50 |
| New ones where the old had none | `t3svd`, `tangent_to_ut3`, `tangent_to_dense`, `tangent_apply_transpose`, `tangent_add` |

With one doctest: `squash_tails`, `t3svd`, `entries`, `apply`, `probe`, `pushforward`, `apply_corewise_transpose`, `orthogonal_representations`, `tangent_to_ut3`, `tangent_to_dense`, `tangent_add`, `gauged`,
`tangent_entries`, `tangent_apply`, `tangent_probe`, `tangent_apply_transpose`.

Lost examples that show something no new doctest shows, those worth having first:

| What it showed | Old | Now |
|---|---|---|
| ranks that vary over a stack | `randn` | Draft 9 |
| a sum closed in one environment; the sum over a stack axis | `direct_sum`, `direct_sum_stack` | Draft 10; none for the stack |
| redundant ranks after a truncation; the wrong direction | `rank_adjustment_sweep` | Draft 8 |
| the retraction is `x + v` to second order | `retract` | Draft 6 |
| the metric is the inner product of the tensors | `inner`, `norm`, `coordinate_dot` | norm in Draft 3; none for `inner` |
| the residual of the ambient projection is orthogonal to the tangent space | `project_ambient`, `transport` | none |
| a vector and its gauged form are one vector | `UT3Tangent`, `allclose` | Draft 3 |
| a covector and its Riesz image | `UT3Cotangent`, `riesz` | Draft 4 |
| padding does not count | corewise `coordinate_dot` | none, and it is the idea of the layer |
| what the closing vectors of a doubled chain look like | both `*_boundaries` | none |
| the transpose of a probe, with `c` packed | `probe_transpose` | none |
| a point made inconsistent by hand | `consistency_residual` | none |
| the tied vector nearest to a given one | `project_tied` | none |
| `ut3.norm` and `ut3.inner` against dense, a leg open | `norm`, `inner` | `inner` in the package docstring, legs closed |
| save and load | `save` | none |
| rescaled modes | `unscale_modes` | none |
| oversampled ranks | `oversampled_ranks` | none |
| padding to given widths, `N=`, `n=`, `r=` | `from_t3corewisetangent`, `to_t3tangent` | none |

The rest are shown elsewhere or say what a sentence says. New examples make vectors by hand, `UT3TangentSupercores(p.frame, tuple(np.random.randn(*A.shape) for A in p.centers))`, where
`ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)` is what a user would write; they predate the geometry.

## Every pair

"Lost" is what the old docstring gives and the new does not. The doctest column: "kept", "lost: what it showed", or "-" where the old had none. A judgement of **shorten** means that the
words in the last column, or fewer than before, should be there. S and W numbers refer to the tables above. `UTTT` is `UniformTuckerTensorTrain`. Fields have no docstring and are left out.

| Old | New | Lost | Doctest | Judgement | Reason, or the words to add |
|---|---|---|---|---|---|
| `UTTT` uttt:569 | `UT3Supercores` ttt:50 | `N >= max(N[i])` and the like; the links on ranks that vary and on the layout | - | **shorten** | The user needs "each at least the largest real size" and one link, :doc:`/uniform_ranks_and_varieties`. The class has no example; that of `randn` or `from_t3` serves. Why `d` leads (`lax.scan`) is a design note |
| `UTTT.supercores` uttt:588 | `UT3Supercores.supercores` ttt:75 | nothing | - | fine |  |
| `UTTT.d` uttt:618 | `UT3Supercores.d` ttt:83 | nothing | - | fine |  |
| `UTTT.n` uttt:623 | `UT3Supercores.n` ttt:93 | "at least the largest rank" | - | fine | in the class docstring, once it says it (row above) |
| `UTTT.N` uttt:628 | `UT3Supercores.N` ttt:88 | same | - | fine | same |
| `UTTT.r` uttt:633 | `UT3Supercores.r` ttt:98 | same | - | fine | the new adds that the boundary legs are as wide |
| `UTTT.stack_shape` uttt:638 | `UT3Supercores.stack_shape` ttt:103 | which axes it is on | - | fine | the class docstring: "the mode index leads, then the stack" |
| `UTTT.uniform_structure` uttt:643 | `UT3Supercores.uniform_structure` ttt:108 | nothing | - | fine |  |
| `UTTT.tucker_ranks` uttt:651 | `masks.tucker_ranks` (shared) | nothing | - | fine | on `UT3Masks`: "the number of slots in use on each Tucker edge" |
| `UTTT.tt_ranks` uttt:656 | `masks.tt_ranks` (shared) | nothing | - | fine | on `UT3Masks` |
| `UTTT.size` uttt:671 | `UT3Supercores.size` ttt:113 | nothing | - | fine |  |
| `UTTT.data_size` uttt:676 | `data_size` ttt:580 | that it equals the ragged `data_size`; padding is not counted | lost: equality with the ragged count, against the raw array sizes | fine | the new words say both |
| `UTTT.validate` uttt:695 | `UT3Supercores.validate` ttt:61 | which errors | - | fine | misfits raise everywhere |
| `UTTT.__post_init__` uttt:701 | `UT3Supercores.__post_init__` ttt:65 | nothing | - | fine | the old has no docstring |
| `UTTT.__repr__` uttt:705 | `UT3Supercores.__repr__` ttt:69 | nothing | - | fine | the old has no docstring |
| `UTTT.apply_masks` uttt:711 | `apply_masks` ttt:431 | nothing | - | fine |  |
| `UTTT.to_dense` uttt:720 | `to_dense` ttt:440 | that a closing entry at an unused slot is ignored; "for inspection: it is the full array" | lost: open leg as an axis of width `r`; closing vector against the ragged one | **shorten** | Definition kept. It is the function every reader tries first and has no example: add one. `tangent_to_dense` shows the open leg |
| `UTTT.from_t3` uttt:751 | `from_t3` ttt:351 | The legs are padded as they are; **padding never truncates**, and what to use to reduce ranks (`resize`, `t3svd`) | - | **restore** | "To reduce ranks use t3svd first." No example of the entry point into the layer: `ut3.from_t3(a, N=8)` and printing the result. The package docstring shows the plain call |
| `UTTT.to_t3` uttt:777 | `to_t3` ttt:366 | why a tree | - | fine | "whose elements may differ in rank" says it |
| `UTTT.reverse` uttt:791 | `UT3Supercores.reverse` ttt:217 | nothing | - | fine |  |
| `UTTT.segment` uttt:805 | `UT3Supercores.segment` ttt:226 | that its natural reading is with both legs open; that an empty piece raises; the inverse | kept: piece equal to the ragged one, legs open | **shorten** | "Its boundary legs are the cut bonds" and the new round-trip example do most of it. Add "so read it with both legs open" |
| `UTTT.concatenate` uttt:842 | `UT3Supercores.concatenate` ttt:253 | the seam rule in words | lost: round trip | fine | the seam rule is on `UT3Masks.concatenate`, linked; the round trip is in `segment` |
| `UTTT.squash_tails` uttt:870 | `squash_tails` ttt:594 | `"open"` leaves an end as it is | kept: one end closed, the other open | fine | said by the return comment and /boundary_legs; example kept with one leg |
| `UTTT.unscale_modes` uttt:908 | `UT3Supercores.unscale_modes` ttt:170 | **What `scales` is**: the numbers the coordinates were multiplied by in `probe_rescale_modes`/`apply_rescale_modes`, `PackedVectors.pack(scales, N=x.N)`; the way round (divide or multiply) | lost: against the ragged method | **restore** | The ragged twin (linked) has the account, so two sentences: "`scales[i][j]` is what coordinate `j` of mode `i` of the samples was multiplied by (`fitting.apply_rescale_modes`), packed: `PackedVectors.pack(scales, N=x.N)`." `scales` is explained by a comment only |
| `UTTT.__mul__` uttt:961 | `UT3Supercores.__mul__` ttt:132 | that it is not numpy's alignment | kept | fine | "lined up with the stack axes", and the example shows it |
| `UTTT.__truediv__` uttt:998 | `UT3Supercores.__truediv__` ttt:154 | nothing | - | fine |  |
| `UTTT.allclose` uttt:1013 | `allclose` ttt:508 | per stack element; accuracy as on the ragged layer; widths and slots may differ; shape mismatch raises; the neighbour `corewise_equal` | - | **shorten** | "The widths, and the slots of closed legs, may differ" matters most: it is why one uses it. One example with a widened copy, where `corewise_equal` is `False` |
| `UTTT.corewise_equal` uttt:1051 | `corewise_equal` ttt:544 | nan counts as equal to itself; padding ignored | - | fine | "at the slots in use" kept. **But "never an error" is false**: see W3 |
| `UTTT.__neg__` uttt:1064 | `UT3Supercores.__neg__` ttt:161 | nothing | - | fine | the old has no docstring |
| `UTTT.__add__` uttt:1072 | `UT3Supercores._refuse_sum` ttt:164 | why `+` is refused, and what to do | - | **shorten** | now only in the error text; a docs page shows nothing for `+`. Fine if the class docstring says "x + y is `direct_sum`" |
| `UTTT.direct_sum` uttt:1080 | `UT3Supercores.direct_sum` ttt:180 | How to close the sum for one environment, `np.concatenate([a, a])`; that legs of one slot become legs of two; the difference | lost: sum against dense; closing in one environment | **restore** | Draft 10. The package docstring shows `a + 2 b` closed with ones only. The new text says "(a_x, a_y)", which reads as a tuple |
| `UTTT.__sub__` uttt:1128 | `UT3Supercores._refuse_sum` ttt:164 | the refusal | - | fine | one text for all in the error, as `__add__` |
| `UTTT.__radd__` uttt:1135 | `UT3Supercores._refuse_sum` ttt:164 | the refusal | - | fine | one text for all in the error, as `__add__` |
| `UTTT.__rsub__` uttt:1142 | `UT3Supercores._refuse_sum` ttt:164 | the refusal | - | fine | one text for all in the error, as `__add__` |
| `UTTT.direct_sum_stack` uttt:1149 | `UT3Supercores.direct_sum_stack` ttt:204 | **`np.tile(a, k)` closes it in one environment**; the rest of the stack is kept; ranks may differ; it is the sum of the elements | lost: sum over an axis against dense; legs widen until closed | **restore** | "Closed with ones, it is the sum of the elements. In one environment `a`, close it with `np.tile(a, k)`, `k` the elements summed." The new text never says it is a sum |
| `UTTT.inner` uttt:1182 | `inner` ttt:469 | what the pair of flags does: "orthogonalizes both" | lost: against dense; open leg against ragged | **shorten** | definition kept, orthogonalization is a comment that pages do not show (S1). An example: the package docstring has one |
| `UTTT.norm` uttt:1229 | `norm` ttt:453 | **`jax.grad` through it is finite on a padded train** (checked, holds in the new); the float32 range 1e-19 to 1e19 | lost: against dense, closed and open | **restore** | "`jax.grad` through it is finite, also where ranks are padded." The range: "in float32, a norm between about 1e-19 and 1e19" |
| `UTTT.entries` uttt:1263 | `entries` ttt:887 | result shape; Raises; where a numpy index comes from; `compiled` | kept: less the refusal of a tuple | fine | shapes are in the return type; the refusals name the way out [earlier audit]; `np.stack(idx)` kept. Lost link: "The ways of asking for entries" in /entries_apply_probe, worth one `:doc:` |
| `UTTT.apply` uttt:1329 | `apply` ttt:921 | Raises; `order=` when packing jets of different sizes | kept: less the refusal | fine | the refusal text names it; `PackedVectors.pack` has `order` |
| `UTTT.probe` uttt:1392 | `probe` ttt:961 | that the backend's `ut3_probe` gives an open right leg; result shape | kept: less the shapes | fine | the refusal names the backend call; the shape is in the type |
| `UTTT.apply_corewise_transpose` uttt:1469 | `apply_corewise_transpose` cv:457 | an open leg is contracted with `c`; the stack `W` leads with `sum_over_samples=False`; "`c = M r` gives the Gauss-Newton gradient" | kept: adjoint identity kept; the per-sample stack | **shorten** | add "A leg that is open in `c` is contracted" as the three `tangent_*_transpose` have. **Says less than it does**: numbers stand at unused slots, W5 |
| `UTTT.entries_corewise_transpose` uttt:1548 | `entries_corewise_transpose` cv:426 | as `apply` | - | **shorten** | as `apply`; "see `apply_corewise_transpose`" would shorten all three |
| `UTTT.probe_corewise_transpose` uttt:1586 | `probe_corewise_transpose` cv:504 | as `apply`; the form of `c` (what `probe` returned, or `dataclasses.replace(z, array=...)`); the right leg | - | **shorten** | as `apply`; "`c` is a `PackedVectors`, as `probe` returns" |
| `UTTT.pushforward` uttt:1668 | `pushforward` cv:243 | which slots of each leg are in use; that padding leaves gaps in the masks | kept: (finite difference) | **shorten** | return comment has the masks, not shown on pages (S1). Text "left leg in the first block" kept |
| `UTTT.pushforward_boundaries` uttt:1713 | `pushforward_boundaries` cv:293 | closed with them, it is the derivative of `to_dense(x, a, b)` along `v`; what a row of the matrix means; of `v` only the stack is read | lost: the only example of closing a pushforward; derivative with a leg closed by a vector | **restore** | "Closed with them, `pushforward(x, v, masks)` is the derivative of `to_dense(x, masks, a, b)` along `v`. Row `k` of a matrix closes the chain where the environment is slot `k` of the leg of `x`." |
| `UTTT.probe_corewise_tangent` uttt:1750 | `probe_corewise_tangent` cv:386 | legs; the right leg may not be open; result form | - | fine | types, and `probe`, which it names |
| `UTTT.probe_corewise_hessian` uttt:1809 | `probe_corewise_hessian` cv:624 | "the Hessian of <c, z>, not of a fit"; an open leg is contracted with `c` | - | fine | the new says of what it is the Hessian. No example in old or new; an identity such as symmetry would serve one of the three |
| `UTTT.apply_corewise_tangent` uttt:1873 | `apply_corewise_tangent` cv:351 | nothing | - | fine |  |
| `UTTT.apply_corewise_hessian` uttt:1915 | `apply_corewise_hessian` cv:582 | "the Hessian of <c, z>, not of a fit"; an open leg is contracted with `c` | - | fine | the new says of what it is the Hessian. No example in old or new; an identity such as symmetry would serve one of the three |
| `UTTT.entries_corewise_tangent` uttt:1969 | `entries_corewise_tangent` cv:322 | nothing | - | fine |  |
| `UTTT.entries_corewise_hessian` uttt:2005 | `entries_corewise_hessian` cv:545 | "the Hessian of <c, z>, not of a fit"; an open leg is contracted with `c` | - | fine | the new says of what it is the Hessian. No example in old or new; an identity such as symmetry would serve one of the three |
| `UTTT.sum` uttt:2052 | `sum` ttt:571 | nothing | - | fine | ones beyond the legs, and the way to a partial sum, kept |
| `UTTT.down_orthogonalize_tucker_cores` uttt:2069 | `down_orthogonalize_tucker_cores` ttt:636 | nothing | - | fine |  |
| `UTTT.up_orthogonalize_tt_cores` uttt:2084 | `up_orthogonalize_tt_cores` ttt:658 | nothing | - | fine |  |
| `UTTT.left_orthogonalize_tt_cores` uttt:2099 | `left_orthogonalize_tt_cores` ttt:680 | nothing | - | **shorten** | no loss, but it states less than it does: where the remainder goes ("pushed into the last core, so the tensor stays"), which the two Tucker-edge steps do say. "The tensor stays" belongs on all four |
| `UTTT.right_orthogonalize_tt_cores` uttt:2114 | `right_orthogonalize_tt_cores` ttt:702 | nothing | - | **shorten** | as `left_` |
| `UTTT.is_left_orthogonal` uttt:2129 | `is_left_orthogonal` ttt:724 | per stack element; `atol=None` is 1e-9, 1e-5 in single precision; it reports and does not raise | - | **shorten** | tolerance: S1. Also unclear: "the TT cores are left-orthogonal" and the last is not looked at, W2 |
| `UTTT.is_right_orthogonal` uttt:2140 | `is_right_orthogonal` ttt:734 | **"verify before `t3svd(..., assume_orthogonal=True)`"**: its one use | - | **restore** | "What `t3svd(assume_orthogonal=True)` asks for." And W2 |
| `UTTT.minimal_ranks` uttt:2150 | `minimal_ranks` ttt:844 | host numpy; link to /sharing | - | **shorten** | the type says HOST; add :doc:`/sharing` |
| `UTTT.oversampled_ranks` uttt:2165 | `oversampled_ranks` ttt:869 | "per stack element"; legs bound the bonds next to them | lost: the ranks (4,6,5),(2,3,2),(1,2,2,1) with p=2 | **shorten** | a four-line example says more than the sentence; `sharing` is not in the text at all |
| `UTTT.has_minimal_ranks` uttt:2188 | `has_minimal_ranks` ttt:858 | `sharing`; `False` where the ranks of a group differ | - | **shorten** | `sharing` is a comment only. Add "with `sharing`, for tied factors" |
| `UTTT.t3svd` uttt:2200 | `t3svd` ttt:749 | what is a cap per stack element; `assume_orthogonal`; the group spectrum is reported at every mode of the group; safe mode checks both; singular values of a leg | old had none; the new has one | **shorten** | kept and shorter: why no tolerance, widths stay, not minimal, legs. Missing: "`assume_orthogonal=True` skips a sweep and asks for a right-orthogonal `x` (`is_right_orthogonal`)", the link /uniform_ranks_and_varieties, /sharing |
| `UTTT.has_shared_tucker_factors` uttt:2249 | `has_shared_tucker_factors` ttt:829 | padding ignored; reduce with `.all()` | lost: tied and untied | **shorten** | example of the geometry shows `True`; a `False` case and how to tie (`shared(...).base_point`) would help |
| `UTTT.rank_adjustment_sweep` uttt:2281 | `rank_adjustment_sweep` ttt:801 | **what the other direction leaves**; which orthogonality the result has; Tucker cores orthonormal only if they were; widths stay; legs; what `sharing` changes | lost: truncation leaves redundant ranks, one direction removes them, the other does not | **restore** | Draft 8. The one function here that is easy to call the wrong way round |
| `UTTT.widened` uttt:2337 | `UT3Supercores.widened` ttt:264 | **what it is for** (stacking T3s of different widths); the ranks stay; `narrowed` reverses | lost: widths before and after, ranks unchanged | **shorten** | "Two T3s that differ in their widths can be stacked once both have the larger ones." Example not needed, `narrowed` shows the call |
| `UTTT.narrowed` uttt:2368 | `UT3Supercores.narrowed` ttt:277 | leg slots are not moved to the front | kept | fine | kept in full |
| `UTTT.unstack` uttt:2405 | `UT3Supercores.unstack` ttt:304 | nothing | - | fine |  |
| `UTTT.stack` uttt:2411 | `UT3Supercores.stack` ttt:309 | one shape and one `N, n, r`, and how to get them | - | fine | the refusal says it. A comment only (S1), so "of one shape and one `N, n, r`" is worth the words |
| `UTTT.contains_jax` uttt:2437 | `UT3Supercores.contains_jax` ttt:119 | nothing | - | fine | the old has no docstring |
| `UTTT.to_jax` uttt:2440 | `UT3Supercores.to_jax` ttt:122 | nothing | - | fine | the old has no docstring |
| `UTTT.to_numpy` uttt:2446 | `UT3Supercores.to_numpy` ttt:125 | nothing | - | fine | the old has no docstring |
| `UTTT.copy` uttt:2451 | `UT3Supercores.copy` ttt:128 | nothing | - | fine | the old has no docstring |
| `UTTT.zeros` uttt:2463 | `zeros` ttt:375 | `None` gives ranks 1 | lost: shape, zero norm | **shorten** | `None` is a comment only (S1). Example not needed: `randn` is called alike |
| `UTTT.ones` uttt:2490 | `ones` ttt:387 | nothing | lost: equal to dense ones; ranks 1 | fine | said in words |
| `UTTT.randn` uttt:2512 | `randn` ttt:397 | ranks that vary over the stack, which no ragged T3 has; widths are the largest ranks | lost: the same, by example | **restore** | Draft 9. No other new text shows it. The new says nothing of the forms of the ranks but a comment "as in zeros" |
| `UTTT.save` uttt:2559 | `save` ttt:409 | nothing | lost: round trip; the shape and the masks survive | fine | the pair `save`/`load` is plain |
| `UTTT.load` uttt:2585 | `load` ttt:419 | supercores follow `use_jax`, the masks stay numpy | - | **shorten** | "The masks are numpy arrays either way." Also a four-line round trip for the pair |
| `UT3Frame` utv:211 | `UT3FrameSupercores` tv:46 | **The table of which entries of each store are in use, and the padded slice drawn with its masks**; the names `down`, `up`, `left`, `right`; which legs are the boundary legs; what makes one; link to the ragged class's networks | lost: how to get a frame, its shapes and ranks | **restore** | Draft 1. The new says "four families" and "four kinds of edges" and names neither |
| `UT3Frame.d` utv:288 | `UT3FrameSupercores.d` tv:80 | nothing | - | fine | the old has no docstring |
| `UT3Frame.N` utv:292 | `UT3FrameSupercores.N` tv:85 | nothing | - | fine | the old has no docstring |
| `UT3Frame.nD` utv:296 | `UT3FrameSupercores.nD` tv:90 | nothing | - | fine | the old has no docstring |
| `UT3Frame.nU` utv:300 | `UT3FrameSupercores.nU` tv:95 | nothing | - | fine | the old has no docstring |
| `UT3Frame.rL` utv:304 | `UT3FrameSupercores.rL` tv:100 | nothing | - | fine | the old has no docstring |
| `UT3Frame.rR` utv:308 | `UT3FrameSupercores.rR` tv:105 | nothing | - | fine | the old has no docstring |
| `UT3Frame.stack_shape` utv:312 | `UT3FrameSupercores.stack_shape` tv:110 | nothing | - | fine |  |
| `UT3Frame.down_ranks` utv:331 | `masks.down_ranks` (shared) | nothing | - | fine | the old has no docstring |
| `UT3Frame.up_ranks` utv:335 | `masks.up_ranks` (shared) | nothing | - | fine | the old has no docstring |
| `UT3Frame.left_ranks` utv:339 | `masks.left_ranks` (shared) | nothing | - | fine | the old has no docstring |
| `UT3Frame.right_ranks` utv:343 | `masks.right_ranks` (shared) | nothing | - | fine | the old has no docstring |
| `UT3Frame.apply_masks` utv:371 | `frame_apply_masks` tv:671 | nothing | - | fine |  |
| `UT3Frame.orthogonality_residual` utv:381 | `frame_orthogonality_residual` tv:680 | per stack element; every core, the end cores too | - | **shorten** | say what a frame's orthonormality is: link `T3Frame`, which defines it. "Cached" is no longer true |
| `UT3Frame.is_orthogonal` utv:387 | `frame_is_orthogonal` tv:689 | tolerance; link to the ragged definition | - | **shorten** | S1; the link goes on the residual |
| `UT3Frame.minimal_ranks` utv:397 | `frame_minimal_ranks` tv:735 | nothing | - | fine | linked to the T3 one |
| `UT3Frame.has_minimal_ranks` utv:410 | `frame_has_minimal_ranks` tv:749 | `left == right`, `down == up`, and those minimal | - | **shorten** | the new sentence defines it well but "No function needs it" reads as if the function were useless: "No function asks for minimal ranks" |
| `UT3Frame.tangent_space_dimension` utv:435 | `tangent_space_dimension` tv:760 | nothing | - | fine |  |
| `UT3Frame.allclose` utv:445 | `frame_allclose` tv:699 | **frames of other masks**; "the same point is `x.to_ut3().allclose(y.to_ut3())`" | lost: a frame and that of `-x` | fine | the second is on `base_point_allclose`. Add "with one set of masks" |
| `UT3Frame.from_t3frame` utv:476 | `from_t3frame` tv:441 | masks alike over the stack | - | fine |  |
| `UT3Frame.to_t3frame` utv:492 | `to_t3frame` tv:458 | nothing | - | fine |  |
| `UT3Frame.reverse` utv:502 | `UT3FrameSupercores.reverse` tv:128 | nothing | - | fine | the new says more |
| `UT3Frame.squash_tails` utv:521 | `frame_squash_tails` tv:772 | that the frame need not stay orthonormal: old by reference to `T3Frame.squash_tails` | - | **shorten** | on `base_point_squash_tails` in the new; it belongs here, since the others refer here. Add /boundary_legs |
| `UT3Frame.segment` utv:545 | `UT3FrameSupercores.segment` tv:140 | nothing | - | fine |  |
| `UT3Frame.concatenate` utv:571 | `UT3FrameSupercores.concatenate` tv:156 | nothing | lost: cut and join | fine | the T3 one shows it |
| `UT3Frame.random_orthogonal` utv:597 | `random_orthogonal_frame` tv:609 | nothing | lost: ranks and orthonormality | fine | said in words |
| `UT3Frame.supercores` utv:655 | `UT3FrameSupercores.supercores` tv:70 | nothing | - | fine |  |
| `UT3Frame.contains_jax` utv:666 | `UT3FrameSupercores.contains_jax` tv:115 | true if a supercore is jax | - | fine | the masks are apart now. No docstring in any new class; one line would do for the pages |
| `UT3Frame.to_jax` utv:670 | `UT3FrameSupercores.to_jax` tv:118 | **the masks stay numpy** | - | fine | the masks are apart now. No docstring in any new class; one line would do for the pages |
| `UT3Frame.to_numpy` utv:674 | `UT3FrameSupercores.to_numpy` tv:121 | nothing | - | fine | the masks are apart now. No docstring in any new class; one line would do for the pages |
| `UT3Frame.copy` utv:678 | `UT3FrameSupercores.copy` tv:124 | nothing | - | fine | the masks are apart now. No docstring in any new class; one line would do for the pages |
| `UT3Frame.__repr__` utv:682 | `UT3FrameSupercores.__repr__` tv:65 | nothing | - | fine | the old has no docstring |
| `UT3Frame.validate` utv:687 | `UT3FrameSupercores.validate` tv:57 | which errors | - | fine |  |
| `UT3Frame.__post_init__` utv:694 | `UT3FrameSupercores.__post_init__` tv:61 | nothing | - | fine | the old has no docstring |
| `UT3Frame.unstack` utv:697 | `UT3FrameSupercores.unstack` tv:164 | nothing | - | fine |  |
| `UT3Frame.stack` utv:704 | `UT3FrameSupercores.stack` tv:169 | widths and `shape` must agree | - | fine | the refusal says it |
| `UT3Frame.probe_transpose` utv:721 | `tangent_probe_transpose` ts:232 | formula `(Jᵀc).pair(v) = Σ<c, J v>` kept; the right leg may not be open | lost: adjoint identity for a probe, where `c` is packed | **shorten** | `c` packed and unpacked in the identity is not shown anywhere in the new package; one example here |
| `UT3Frame.apply_transpose` utv:799 | `tangent_apply_transpose` ts:179 | nothing | old had none; the new has one | fine | W5 |
| `UT3Frame.entries_transpose` utv:847 | `tangent_entries_transpose` ts:143 | nothing | - | fine | W5 |
| `UT3BasePoint` utv:984 | `UT3BasePointSupercores` tv:342 | **The diagram of the left-canonical form**; which masks read `Vc` and `Hc`; that consistency is not checked at construction, and what measures it | lost: orthonormal, consistent, gives back `x` | **restore** | Draft 2 |
| `UT3BasePoint.__post_init__` utv:1035 | `_AtFrame.__post_init__` tv:196 | nothing | - | fine | the old has no docstring |
| `UT3BasePoint.validate` utv:1040 | `UT3BasePointSupercores.validate` tv:355 | nothing | - | fine |  |
| `UT3BasePoint.d` utv:1053 | `_AtFrame.d` tv:202 | nothing | - | fine | the old has no docstring |
| `UT3BasePoint.shape` utv:1057 | `_AtFrame.shape` tv:207 | nothing | - | fine | the old has no docstring |
| `UT3BasePoint.stack_shape` utv:1061 | `_AtFrame.stack_shape` tv:212 | nothing | - | fine |  |
| `UT3BasePoint.to_jax` utv:1089 | `_AtFrame.to_jax` tv:220 | nothing | - | fine | as the frame's |
| `UT3BasePoint.to_numpy` utv:1093 | `_AtFrame.to_numpy` tv:223 | nothing | - | fine | as the frame's |
| `UT3BasePoint.copy` utv:1097 | `_AtFrame.copy` tv:226 | nothing | - | fine | as the frame's |
| `UT3BasePoint.contains_jax` utv:1102 | `_AtFrame.contains_jax` tv:217 | nothing | - | fine | the old has no docstring |
| `UT3BasePoint.__repr__` utv:1115 | `UT3BasePointSupercores.__repr__` tv:359 | nothing | - | fine | the old has no docstring |
| `UT3BasePoint.to_ut3` utv:1131 | `base_point_to_ut3` tv:625 | nothing | lost: ranks and tensor of the result | **shorten** | the example fits in the class docstring (Draft 2) |
| `UT3BasePoint.as_tangent` utv:1160 | `UT3BasePointSupercores.as_tangent` tv:362 | nothing | lost: tensor and gauge | fine | example in `tangent_to_ut3` uses it; the new says more |
| `UT3BasePoint.consistency_residual` utv:1182 | `base_point_consistency_residual` tv:649 | per stack element; link to the ragged definition | lost: a consistent point, and one with wrong centers | **shorten** | the only example of what a value means. And **the normalization is stated wrongly**, W1 |
| `UT3BasePoint.is_consistent` utv:1204 | `base_point_is_consistent` tv:658 | tolerance | - | fine | S1 |
| `UT3BasePoint.unstack` utv:1212 | `_AtFrame.unstack` tv:254 | nothing | - | fine |  |
| `UT3BasePoint.stack` utv:1217 | `_AtFrame.stack` tv:260 | nothing | - | fine |  |
| `UT3BasePoint.reverse` utv:1225 | `_AtFrame.reverse` tv:230 | nothing | - | fine |  |
| `UT3BasePoint.squash_tails` utv:1246 | `base_point_squash_tails` tv:804 | nothing | - | fine |  |
| `UT3BasePoint.segment` utv:1272 | `_AtFrame.segment` tv:234 | link to what a piece of a base point **is** | - | **shorten** | a piece of a point is not the point of a piece; `T3BasePoint.segment` says it. One link |
| `UT3BasePoint.concatenate` utv:1299 | `_AtFrame.concatenate` tv:244 | nothing | - | fine |  |
| `UT3BasePoint.allclose` utv:1310 | `base_point_allclose` tv:714 | nothing | - | fine | the new keeps the way to compare points |
| `UT3BasePoint.from_t3basepoint` utv:1330 | `from_t3basepoint` tv:480 | nothing | - | fine |  |
| `UT3BasePoint.to_t3basepoint` utv:1344 | `to_t3basepoint` tv:496 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.__post_init__` utv:1539 | `_AtFrame.__post_init__` tv:196 | nothing | - | fine | the old has no docstring |
| `_UniformCoordinatesAtFrame.validate` utv:1544 | `UT3TangentSupercores.validate` tv:384 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.d` utv:1557 | `_AtFrame.d` tv:202 | nothing | - | fine | the old has no docstring |
| `_UniformCoordinatesAtFrame.shape` utv:1561 | `_AtFrame.shape` tv:207 | nothing | - | fine | the old has no docstring |
| `_UniformCoordinatesAtFrame.tangent_stack_shape` utv:1570 | `_Coordinates.tangent_stack_shape` tv:284 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.stack_shape` utv:1576 | `_AtFrame.stack_shape` tv:212 | "the shape of a value per stack member" | - | fine |  |
| `_UniformCoordinatesAtFrame.to_jax` utv:1617 | `_AtFrame.to_jax` tv:220 | nothing | - | fine | as the frame's |
| `_UniformCoordinatesAtFrame.to_numpy` utv:1621 | `_AtFrame.to_numpy` tv:223 | nothing | - | fine | as the frame's |
| `_UniformCoordinatesAtFrame.copy` utv:1625 | `_AtFrame.copy` tv:226 | nothing | - | fine | as the frame's |
| `_UniformCoordinatesAtFrame.contains_jax` utv:1630 | `_AtFrame.contains_jax` tv:217 | nothing | - | fine | the old has no docstring |
| `_UniformCoordinatesAtFrame.__repr__` utv:1643 | `_Coordinates.__repr__` tv:280 | nothing | - | fine | the old has no docstring |
| `_UniformCoordinatesAtFrame.__add__` utv:1665 | `tangent_add` tv:972 | nothing | - | fine | the function says more |
| `_UniformCoordinatesAtFrame.__add__` utv:1665 | `cotangent_add` tv:1135 | nothing | - | fine | the function says more |
| `_UniformCoordinatesAtFrame.__sub__` utv:1673 | `_Coordinates._refuse_sum` tv:322 | nothing | - | fine | in `tangent_add`, "The difference is ..." |
| `_UniformCoordinatesAtFrame.__mul__` utv:1681 | `_Coordinates.__mul__` tv:300 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.__truediv__` utv:1694 | `_Coordinates.__truediv__` tv:312 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.__neg__` utv:1703 | `_Coordinates.__neg__` tv:319 | nothing | - | fine | the old has no docstring |
| `_UniformCoordinatesAtFrame.zeros` utv:1717 | `_Coordinates.zeros` tv:289 | numpy or jax as the frame | - | fine |  |
| `_UniformCoordinatesAtFrame.unit` utv:1741 | `tangent_unit` tv:855 | **what `index` means**: (TT slot or Tucker slot, the site, the index within the padded slot) | - | **restore** | `index` is explained by a comment only (S1), and is a tuple nobody guesses. "`index = (True, i, (a, j, b))` is entry `(a, j, b)` of `H[i]`, `(False, i, (j, k))` entry `(j, k)` of `V[i]`" |
| `_UniformCoordinatesAtFrame.reverse` utv:1766 | `_AtFrame.reverse` tv:230 | what happens to `V` and `H` | - | fine | the frame's reversal implies it |
| `_UniformCoordinatesAtFrame.segment` utv:1787 | `_AtFrame.segment` tv:234 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.concatenate` utv:1812 | `_AtFrame.concatenate` tv:244 | nothing | - | fine | the gauge remark is kept |
| `_UniformCoordinatesAtFrame.sum_tangents` utv:1823 | `_Coordinates.sum_tangents` tv:328 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.unstack_tangents` utv:1844 | `_Coordinates.unstack_tangents` tv:335 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.unstack_frame` utv:1849 | `_AtFrame.unstack` tv:254 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.stack_tangents` utv:1855 | `stack_tangents` tv:996 | nothing | - | fine |  |
| `_UniformCoordinatesAtFrame.stack_frame` utv:1870 | `_AtFrame.stack` tv:260 | the leaves share widths, sizes and `K` | - | fine | the refusal says it |
| `UT3Tangent` utv:1910 | `UT3TangentSupercores` tv:371 | **The tensor as the sum of `2d` networks**; when two coordinate arrays are the same vector; that the metric gauges first; when two vectors combine | lost: gauging changes the coordinates and not the vector | **restore** | Draft 3 |
| `UT3Tangent.to_ut3` utv:1948 | `tangent_to_ut3` tv:897 | **where the size of the coordinates is held** (the last TT core); the block form `[[L, H], [0, R]]` and which block each leg is in; stack `K + C` | old had none; the new has one | **shorten** | "Every TT core is `[[L, H], [0, R]]`; the size of the coordinates is held in the last, so that the others stay balanced." The first half is there for `pushforward` |
| `UT3Tangent.to_ut3_boundaries` utv:1976 | `tangent_to_ut3_boundaries` tv:930 | closed with them it is `to_dense(a, b)`; row `k` closes the chain where the environment is slot `k` | lost: vectors printed, and the closed chain against `tangent_to_dense(v, masks, a)` | **restore** | "Closed with them, `tangent_to_ut3(v, masks)` is `tangent_to_dense(v, masks, a, b)`." plus that example [run]. Add /boundary_legs |
| `UT3Tangent.to_dense` utv:2007 | `tangent_to_dense` tv:945 | nothing | - | fine |  |
| `UT3Tangent.squash_tails` utv:2021 | `tangent_squash_tails` tv:865 | nothing | - | fine |  |
| `UT3Tangent.gauged` utv:2047 | `gauged` tv:1017 | "needs an orthonormal frame, checked in safe mode" | kept: and better | fine | the type states the need |
| `UT3Tangent.gauge_residual` utv:2078 | `gauge_residual` tv:1042 | the gauge conditions, by link | - | fine | `gauged` states them. Link it, and /frame_variations |
| `UT3Tangent.is_gauged` utv:2088 | `is_gauged` tv:1051 | tolerance | - | fine | S1 |
| `UT3Tangent.coordinate_dot` utv:2101 | `tangent_coordinate_dot` tv:1071 | **that the metric is `MANIFOLD.inner`, which gauges first** | lost: against the dense inner product, on gauged vectors | **restore** | "The metric is `ut3.MANIFOLD.inner`, which gauges first." The pair is the easiest thing here to confuse; the link exists in one direction only |
| `UT3Tangent.coordinate_norm` utv:2127 | `tangent_coordinate_norm` tv:1082 | nothing | - | **shorten** | same sentence for `MANIFOLD.norm` |
| `UT3Tangent.normalized` utv:2133 | `normalized` tv:1091 | nothing | lost: unit norm of the dense tensors | fine |  |
| `UT3Tangent.allclose` utv:2157 | `tangent_allclose` tv:1101 | "the coordinates are gauged before they are compared" | lost: a vector equals its gauged form | **shorten** | "whatever their gauges" says it; the example is in Draft 3 |
| `UT3Tangent.probe` utv:2190 | `tangent_probe` ts:97 | nothing | kept: without a stack `W` | fine | no new sampling example of a tangent has a sample stack but `tangent_entries` |
| `UT3Tangent.apply` utv:2251 | `tangent_apply` ts:57 | result stack order `W + K + C` | kept | fine | in the type |
| `UT3Tangent.entries` utv:2295 | `tangent_entries` ts:23 | nothing | kept | fine |  |
| `UT3Tangent.to_t3tangent` utv:2391 | `to_t3tangent` tv:521 | the shape of the nested tuple, `K + C`; that every leaf is unstacked | lost: round trip at `N=8` | **shorten** | the comment says it (S1), the text says "of a stack": one word, "of the shape `K + C`" |
| `UT3Tangent.from_t3tangent` utv:2410 | `from_t3tangent` tv:505 | nothing | - | fine |  |
| `UT3Cotangent` utv:2426 | `UT3CotangentSupercores` tv:390 | **What functional the arrays are**: the dot with the gauged coordinates of `v`; when two are the same covector; the way to the vector (`riesz`); a covector has no tensor | lost: a transpose, its value, and its Riesz image | **restore** | Draft 4. "gradient" is the wrong word, W4 |
| `UT3Cotangent.pair` utv:2461 | `tangent_pair` tv:1124 | orthonormal frame | lost: two covectors and two vectors, one value each, against dense | **shorten** | the only example with a stack `K` of covectors. `tangent_apply_transpose` shows the pairing without one |
| `UT3Cotangent.coordinate_dot` utv:2490 | `cotangent_coordinate_dot` tv:1146 | nothing | - | fine |  |
| `UT3Cotangent.allclose` utv:2500 | `cotangent_allclose` tv:1157 | "their Riesz images are close" | - | fine | the new states it as the dual norm, which is the definition |
| `UT3Cotangent.to_t3cotangent` utv:2522 | `to_t3cotangent` tv:546 | nothing | - | fine |  |
| `UT3Cotangent.from_t3cotangent` utv:2528 | `from_t3cotangent` tv:530 | nothing | - | fine |  |
| `ut3_orthogonal_representations` utv:2542 | `orthogonal_representations` tv:558 | link to the ragged twin and /frame_variations | kept: frame orthonormal, centers consistent | fine | new example is better: one center in its slot is the point. `already_left_orthogonal` is a comment only (S1) |
| `ut3svd_orthogonal_representations` utv:2571 | `t3svd_orthogonal_representations` tv:592 | nothing | - | fine |  |
| `_UniformCorewiseCoordinates.__post_init__` cwv:459 | `_CorewiseCoordinates.__post_init__` cv:56 | nothing | - | fine | the old has no docstring |
| `_UniformCorewiseCoordinates.validate` cwv:465 | `_CorewiseCoordinates.validate` cv:52 | nothing | - | fine |  |
| `_UniformCorewiseCoordinates.d` cwv:495 | `_CorewiseCoordinates.d` cv:67 | nothing | - | fine | the old has no docstring |
| `_UniformCorewiseCoordinates.stack_shape` cwv:499 | `_CorewiseCoordinates.stack_shape` cv:72 | nothing | - | fine |  |
| `_UniformCorewiseCoordinates.contains_jax` cwv:504 | `_CorewiseCoordinates.contains_jax` cv:77 | nothing | - | fine | the old has no docstring |
| `_UniformCorewiseCoordinates.__repr__` cwv:529 | `_CorewiseCoordinates.__repr__` cv:62 | nothing | - | fine | the old has no docstring |
| `_UniformCorewiseCoordinates.to_jax` cwv:537 | `_CorewiseCoordinates.to_jax` cv:83 | nothing | - | fine | as the frame's |
| `_UniformCorewiseCoordinates.to_numpy` cwv:541 | `_CorewiseCoordinates.to_numpy` cv:86 | nothing | - | fine | as the frame's |
| `_UniformCorewiseCoordinates.copy` cwv:545 | `_CorewiseCoordinates.copy` cv:89 | nothing | - | fine | as the frame's |
| `_UniformCorewiseCoordinates.__add__` cwv:575 | `_CorewiseCoordinates.__add__` cv:111 | one-line docstrings | - | fine | the class docstring: "Addition and scaling need no masks" |
| `_UniformCorewiseCoordinates.__sub__` cwv:590 | `_CorewiseCoordinates.__sub__` cv:114 | one-line docstrings | - | fine | the class docstring: "Addition and scaling need no masks" |
| `_UniformCorewiseCoordinates.__mul__` cwv:605 | `_CorewiseCoordinates.__mul__` cv:117 | one-line docstrings | - | fine | the class docstring: "Addition and scaling need no masks" |
| `_UniformCorewiseCoordinates.__truediv__` cwv:620 | `_CorewiseCoordinates.__truediv__` cv:128 | one-line docstrings | - | fine | the class docstring: "Addition and scaling need no masks" |
| `_UniformCorewiseCoordinates.__neg__` cwv:629 | `_CorewiseCoordinates.__neg__` cv:134 | nothing | - | fine | the old has no docstring |
| `_UniformCorewiseCoordinates.zeros` cwv:660 | `_CorewiseCoordinates.zeros` cv:93 | nothing | - | fine |  |
| `UT3CorewiseTangent` cwv:733 | `UT3CorewiseTangentSupercores` cv:139 | by link to `T3CorewiseTangent`: **its tensor is `pushforward`**; two vectors of one tensor differ by a gauge direction of the cores and are still different; `K` vectors at each point; the layout | lost: making one, its shapes and norm | **restore** | "Its tensor is `pushforward(x, v, masks)`, and `ut3.COREWISE.randn(x, masks)` makes one. Vectors with one tensor may differ, by a gauge direction of the cores, and are different vectors: this space has no gauge." |
| `UT3CorewiseTangent.coordinate_dot` cwv:764 | `coordinate_dot` cv:174 | that padding does not count: kept in words | lost: **junk in the padding does not change the dot** | **shorten** | "over the entries in use" says it. No new doctest shows the idea of the whole layer, that junk is ignored; one is worth having, here or in `apply_masks` |
| `UT3CorewiseTangent.from_t3corewisetangent` cwv:804 | `from_t3corewisetangent` cv:225 | `v` must have `x`'s ranks on every stack element | lost: norm round trip | **shorten** | the ranks condition is a comment only (S1) |
| `UT3CorewiseTangent.coordinate_norm` cwv:832 | `coordinate_norm` cv:191 | nothing | - | fine |  |
| `UT3CorewiseCotangent` cwv:839 | `UT3CorewiseCotangentSupercores` cv:149 | by link: the functional is the dot over the entries; `riesz` gives the vector; no tensor | lost: a transpose and its value | **shorten** | add "the dot of the entries in use" and `ut3.COREWISE.riesz`; the example stands in `apply_corewise_transpose`. W4 |
| `UT3CorewiseCotangent.pair` cwv:865 | `pair` cv:208 | "the dot of the entries in use" | - | **shorten** | seven words left, and the definition is not among them: "the dot of their entries in use" |
| `ManifoldGeometry` man:311 | `UT3ManifoldGeometry` mf:61 | **The three projections by type**; **the metric counts the boundary legs in, and how to get the other one**; that members need an orthonormal frame, checked in safe mode | kept: retraction by zero gives `x`; mixing layers raises (not applicable) | **restore** | Draft 5. The new example, a gradient step, is better |
| `ManifoldGeometry.base_point` man:374 | `UT3ManifoldGeometry.base_point` mf:88 | legs are kept | - | fine | on `orthogonal_representations`, linked |
| `ManifoldGeometry.riesz` man:394 | `UT3ManifoldGeometry.riesz` mf:100 | that it is the orthogonal projection onto the gauged coordinates; the gradient as `riesz` of a transpose | lost: it represents `g`; the result is gauged | **shorten** | the class example shows the gradient. The identity is in Draft 4 |
| `ManifoldGeometry.inner` man:437 | `UT3ManifoldGeometry.inner` mf:110 | **"the tensors are those with their boundary legs"** | lost: against dense, vectors not gauged, a stack `K` | **restore** | no new example shows the metric at all. "The tensors are those with their boundary legs (:doc:`/boundary_legs`)." and three lines against `np.sum(u * v)` |
| `ManifoldGeometry.norm` man:479 | `UT3ManifoldGeometry.norm` mf:123 | nothing | lost: against dense | fine | as `inner` |
| `ManifoldGeometry.retract` man:525 | `UT3ManifoldGeometry.retract` mf:133 | **At more than minimal ranks it is of first order only, the result may have redundant ranks, and what removes them**; that `v` must be at the frame of `p` | lost: `p + v` to second order; the ranks of `p` | **restore** | Draft 6, with one caveat the old one lacked too: at a zero singular value it is not even first order [run] |
| `ManifoldGeometry.project_ambient` man:588 | `UT3ManifoldGeometry.project_ambient` mf:159 | `z - result` is orthogonal to the tangent space; how a leg of `z` meets the frame's, row by row; widths may differ | lost: orthogonality of the residual; open legs of sizes 2 and 3 | **restore** | Four lines [run]: `np.isclose(np.sum((Z - Pz) * V), 0)`. "Row `k` of a matrix closes the leg of `z` where the environment is slot `k` of the frame's." Dense `z`: not applicable |
| `ManifoldGeometry.transport` man:669 | `UT3ManifoldGeometry.transport` mf:189 | "projective transport"; **close other legs first, `tangent_squash_tails`**; asks nothing of the old frame | lost: what is lost is orthogonal to the new tangent space | **shorten** | the refusal names no way out, so the sentence is needed |
| `ManifoldGeometry.randn` man:742 | `UT3ManifoldGeometry.randn` mf:220 | the default draw is the Riesz image of white noise, gauged | lost: gauged or not | **shorten** | "gauged" is in the type; the words are clear. Says less than it does: W6 |
| `SharedManifoldGeometry` man:791 | `UT3SharedManifoldGeometry` mf:269 | `V_i = S_iᵀ Ḋ_g`; how labels spell a partition | kept | fine | the ragged class is linked for the definition. Keep that link when the old uniform classes go |
| `SharedManifoldGeometry.__post_init__` man:821 | `_Sharing.__post_init__` mf:238 | nothing | - | fine | the old has no docstring |
| `SharedManifoldGeometry.__eq__` man:834 | `_Sharing.__eq__` mf:252 | nothing | - | fine | the old has no docstring |
| `SharedManifoldGeometry.__hash__` man:837 | `_Sharing.__hash__` mf:255 | nothing | - | fine | the old has no docstring |
| `SharedManifoldGeometry.__repr__` man:840 | `UT3SharedManifoldGeometry.__repr__` mf:288 | nothing | - | fine | the old has no docstring |
| `SharedManifoldGeometry.base_point` man:891 | `UT3SharedManifoldGeometry.base_point` mf:291 | nothing | - | fine |  |
| `SharedManifoldGeometry.shared_frame_data` man:914 | `UT3SharedManifoldGeometry.shared_frame_data` mf:318 | nothing | - | fine |  |
| `SharedManifoldGeometry.riesz` man:934 | `UT3SharedManifoldGeometry.riesz` mf:328 | nothing | - | fine |  |
| `SharedManifoldGeometry.inner` man:962 | `UT3SharedManifoldGeometry.inner` mf:341 | "the tied subspace's metric is the restriction" | - | fine |  |
| `SharedManifoldGeometry.norm` man:979 | `UT3SharedManifoldGeometry.norm` mf:350 | nothing | - | fine |  |
| `SharedManifoldGeometry.retract` man:1034 | `UT3SharedManifoldGeometry.retract` mf:358 | nothing | - | fine |  |
| `SharedManifoldGeometry.project_ambient` man:1090 | `UT3SharedManifoldGeometry.project_ambient` mf:393 | nothing | - | fine |  |
| `SharedManifoldGeometry.transport` man:1140 | `UT3SharedManifoldGeometry.transport` mf:422 | nothing | - | fine |  |
| `SharedManifoldGeometry.randn` man:1196 | `UT3SharedManifoldGeometry.randn` mf:455 | nothing | - | fine |  |
| `SharedManifoldGeometry.project_tied` man:1235 | `UT3SharedManifoldGeometry.project_tied` mf:469 | nothing | lost: `v - w` is orthogonal to the tied vectors | **shorten** | the only example of the property; five lines [run] |
| `CorewiseGeometry` man:1282 | `UT3CorewiseGeometry` mf:495 | **The Gauss-Newton Hessian is singular here and Newton needs a regularizer**; the tensor of a vector; what a tied vector is; what safe mode checks | kept: the shared form stays tied | **restore** | Draft 7 |
| `CorewiseGeometry.__post_init__` man:1325 | `_Sharing.__post_init__` mf:238 | nothing | - | fine | the old has no docstring |
| `CorewiseGeometry.__eq__` man:1342 | `_Sharing.__eq__` mf:252 | nothing | - | fine | the old has no docstring |
| `CorewiseGeometry.__hash__` man:1345 | `_Sharing.__hash__` mf:255 | nothing | - | fine | the old has no docstring |
| `CorewiseGeometry.__repr__` man:1348 | `UT3CorewiseGeometry.__repr__` mf:513 | nothing | - | fine | the old has no docstring |
| `CorewiseGeometry.base_point` man:1373 | `UT3CorewiseGeometry.base_point` mf:516 | nothing | - | fine |  |
| `CorewiseGeometry.riesz` man:1395 | `UT3CorewiseGeometry.riesz` mf:528 | nothing | lost: shared: the mean, and that it represents `g` on tied vectors | fine | said in words |
| `CorewiseGeometry.inner` man:1437 | `UT3CorewiseGeometry.inner` mf:552 | nothing | - | fine |  |
| `CorewiseGeometry.norm` man:1467 | `UT3CorewiseGeometry.norm` mf:568 | nothing | - | fine |  |
| `CorewiseGeometry.retract` man:1493 | `UT3CorewiseGeometry.retract` mf:583 | **shared: the result is the tied mean; safe mode checks that `x` and `v` are tied**; a stack `K` gives `K` points | lost: three vectors, three points | **shorten** | one sentence, or in the class (Draft 7) |
| `CorewiseGeometry.randn` man:1568 | `UT3CorewiseGeometry.randn` mf:617 | nothing | lost: a tied draw | fine | W6 |
| `shared` man:1621 | `shared` mf:634 | equal partitions give equal geometries; a shared geometry raises; a set or generator is refused | lost: printing, and equality of two spellings | **shorten** | the first is on `UT3SharedManifoldGeometry`. One line of doctest shows call and equality [run] |

## Counts

| Judgement | Pairs |
|---|---|
| restore | 22 |
| shorten | 44 |
| fine | 183 |
| all | 249 |

`+` of two vectors has two successors and is two rows. The members that vectors and covectors share are counted once.

## Ten drafts

For arrays and masks apart, in the words of the new package. All ten pass as doctests [run]: `drafts.py` in `ds/` beside this file. Draft 6 has a caveat that the old one lacked, measured on the new
code: the error `||y - (p + v)|| / ||v||` falls in proportion to `v` at minimal ranks and at redundant ones, and stays at 0.22 where a singular value is zero (`chk2.py`); `docs/numerical_contracts.md` says the same.

### Draft 1. `UT3FrameSupercores` (tv:46)

````text
The arrays of a uniform frame: the four families of cores of :py:class:`~t3toolbox.tangent_vectors.T3Frame`, which draws the networks they
stand in, each padded and stacked into one supercore, and the ``shape`` of the tensors. A frame only with a :py:class:`UT3FrameMasks`.

The mode index ``d`` leads, then the stack ``C``. A core has a leg for each of its axes, and an entry is in use where the mask of every leg is
``True``::

    down_tucker_supercore   D[i]   down[i]  x  the first shape[i] of the N mode slots
    up_tt_supercore         U[i]   left[i]  x  up[i]    x  right[i+1]
    left_tt_supercore       L[i]   left[i]  x  down[i]  x  left[i+1]
    right_tt_supercore      R[i]   right[i] x  down[i]  x  right[i+1]

``down`` and ``up`` have a row for each mode, ``left`` and ``right`` one for each of the ``d + 1`` bonds. The core ``L[i]`` seen along its two bonds,
where ``rL = 4``::

                      left[i+1]:   T   T   F   T
                                 +---------------
        left[i]:   T             | u   u   .   u          u  in use
                   F             | .   .   .   .          .  not in use: any number
                   T             | u   u   .   u
                   T             | u   u   .   u

The slots in use need not come first, as here, and may differ over the stack ``C``, so the ranks may too. ``left[0]`` and ``right[d]`` are the boundary
legs of the tensors, ``left[d]`` and ``right[0]`` the outer legs of the end cores (:doc:`/boundary_legs`).

:py:func:`orthogonal_representations` makes a frame at a point. What needs an orthonormal one, such as :py:func:`gauged` and the metric, says so.

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> p, masks = ut3.orthogonal_representations(*ut3.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
>>> frame = p.frame
>>> print(frame.left_tt_supercore.shape, masks.left_ranks)                 # (d, rL, nD, rL), and the slots in use on each bond
(3, 2, 4, 2) [1 2 2 1]
>>> print(ut3.frame_is_orthogonal(frame, masks))
True
````

### Draft 2. `UT3BasePointSupercores` (tv:342)

````text
The arrays of a point ``x`` with a frame at it: the frame's, and the centers ``(Vc, Hc)``, one for each of its ``2d`` slots. Each center, alone in
its slot of the frame, gives ``x``.

With ``Hc[d-1]`` in the last slot, that network is ``x`` in left-canonical form, which :py:func:`base_point_to_ut3` gives::

          rL0       rL1             rL(d-1)  rRd
      1 ------ L0 ------ L1 ---- ... ---- Hc(d-1) ------ 1
               |         |                |
               | nD0     | nD1            | nD(d-1)
               |         |                |
               D0        D1               D(d-1)
               |         |                |
               | N0      | N1             | N(d-1)

Each size is the number of slots in use on that leg. The centers stand where the coordinates of a tangent vector do, and are read through the frame's
masks as those are: ``Vc[i]`` through ``up[i]``, ``Hc[i]`` through ``left[i]``, ``down[i]`` and ``right[i+1]``.

:py:func:`orthogonal_representations` makes one from a :py:class:`UT3Supercores`. That the centers describe one point is not checked when one is made
by hand; :py:func:`base_point_is_consistent` tells.

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> x, x_masks = ut3.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
>>> p, masks = ut3.orthogonal_representations(x, x_masks)
>>> print(ut3.frame_is_orthogonal(p.frame, masks), ut3.base_point_is_consistent(p, masks))
True True
>>> y, y_masks = ut3.base_point_to_ut3(p, masks)
>>> print(ut3.allclose(x, y, x_masks, y_masks))
True
````

### Draft 3. `UT3TangentSupercores` (tv:371)

````text
The arrays of a uniform tangent vector: a frame's, and coordinates ``(V, H)`` in its slots. The vector's tensor is the sum of the ``2d`` networks in
which one core of the frame gives way to a coordinate; :py:class:`~t3toolbox.tangent_vectors.T3Tangent` draws them.

``V[i]`` stands on the frame's up edge and the mode, ``H[i]`` on its left, down and right edges, so the masks of a tangent vector are its frame's, the
same for a whole stack ``K`` of vectors at a frame.

Any arrays of these shapes are the coordinates of a vector. Two give the same vector when they differ by a gauge direction, and :py:func:`gauged` gives
the coordinates that are orthogonal to those. So the dot of the coordinates is the inner product of the tensors only where they are gauged;
``ut3.MANIFOLD.inner`` gauges first. At another frame the same numbers are another vector: what takes two vectors takes them at one frame.

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> p, masks = ut3.orthogonal_representations(*ut3.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
>>> V, H = (np.random.randn(*A.shape) for A in p.centers)                  # the centers have the shapes of the slots
>>> v = ut3.UT3TangentSupercores(p.frame, (V, H))
>>> w = ut3.gauged(v, masks)                                               # other coordinates, the same vector
>>> print(np.allclose(w.coordinates[1], H), ut3.tangent_allclose(v, w, masks))
False True
>>> size = np.linalg.norm(ut3.tangent_to_dense(v, masks))
>>> print(np.isclose(ut3.tangent_coordinate_norm(v, masks), size), np.isclose(ut3.tangent_coordinate_norm(w, masks), size))
False True
````

### Draft 4. `UT3CotangentSupercores` (tv:390)

````text
The arrays of a covector at a uniform frame, such as the derivative of a function of the tensor: a frame's, and coordinates ``(V, H)`` in its slots, read
as the function ``v -> (V, H) . (the gauged coordinates of v)`` of the tangent vectors there, :py:func:`tangent_pair`. The masks are the frame's.

Two pairs of arrays are the same covector when they differ by something orthogonal to all gauged coordinates. The transposes of the sampling functions,
such as :py:func:`tangent_apply_transpose`, give covectors, and ``ut3.MANIFOLD.riesz`` the vector that represents one, the gradient. A covector has no
tensor.

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> p, masks = ut3.orthogonal_representations(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
>>> ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in (5, 6, 7)])
>>> g = ut3.tangent_apply_transpose(p.frame, ww, np.ones(4), masks)        # v -> the sum of its four samples
>>> v = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)                 # a vector, not gauged
>>> print(np.isclose(ut3.tangent_pair(g, v, masks), np.sum(ut3.tangent_apply(v, ww, masks))))
True
>>> print(np.isclose(ut3.tangent_pair(g, v, masks), ut3.MANIFOLD.inner(ut3.MANIFOLD.riesz(g, masks), v, masks)))
True
````

### Draft 5. `UT3ManifoldGeometry` (mf:61)

````text
The Riemannian geometry of the manifold of Tucker tensor trains of fixed ranks: how a frame is put at a point, the metric, which is that of the
tensors, and the retraction, the T3-SVD of ``x + v`` truncated to the ranks of ``x``. The instance is ``ut3.MANIFOLD``.

:py:meth:`base_point` takes a T3 and its masks, and gives the point with a frame at it and the masks of the frame. Everything at the point, its
vectors and covectors too, is read through the frame's masks; those of ``x`` are for ``x`` only. :py:meth:`retract` gives a T3 and its masks again.

Three projections, told apart by what they take:

=========================  ==================  ================================
projection                 domain -> range     function
=========================  ==================  ================================
Riesz map                  covector -> vector  :py:meth:`riesz`
ambient projection         tensor -> vector    :py:meth:`project_ambient`
the same vector, gauged    vector -> vector    :py:func:`~t3toolbox.uniform.tangent_vectors.gauged`
=========================  ==================  ================================

What uses the metric needs an orthonormal frame, checked in safe mode. The metric is that of the tensors with their boundary legs, each summed over like
a mode. For that of the tensors with a leg closed, close it first, ``ut3.squash_tails``, and take the frame of the closed point (:doc:`/boundary_legs`).

A step of gradient descent for ``1/2 ||apply(x, ww) - y||^2``:

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
>>> ww, y = ut3.PackedVectors.pack([np.random.randn(20, N) for N in x.shape]), np.random.randn(20)
>>> misfit = lambda x, x_masks: 0.5 * np.sum((ut3.apply(x, ww, x_masks) - y) ** 2)
>>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
>>> c = np.array(ut3.apply(x, ww, x_masks) - y)                                        # the derivative of the misfit in the data
>>> g = ut3.tangent_apply_transpose(p.frame, ww, c, masks)                             # and in the point, a covector
>>> v = ut3.MANIFOLD.riesz(g, masks)                                                   # the gradient, a vector
>>> x_new, x_new_masks = ut3.MANIFOLD.retract(p, -1e-4 * v, masks)
>>> print(misfit(x_new, x_new_masks) < misfit(x, x_masks), x_new_masks.tt_ranks)
True [1 2 2 1]
````

### Draft 6. `UT3ManifoldGeometry.retract` (mf:133)

````text
The point ``p + v`` truncated to the ranks of ``p`` by the T3-SVD, as a uniform T3 and its masks. It depends on the tensor ``p + v`` only, so the
frame need not be orthonormal.

At a point of minimal ranks it is a retraction of second order. Where the ranks are more than minimal it is one of first order, and the result may have
lower ranks than ``p``, or still have redundant ones, which :py:func:`~t3toolbox.uniform.tucker_tensor_train.rank_adjustment_sweep` removes. Where a singular
value of ``p`` is zero, as after padding a T3 with zeros to larger ranks, the result need not be near ``p + v`` even to first order.

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
>>> v = 1e-3 * ut3.MANIFOLD.randn(p.frame, masks)
>>> y, y_masks = ut3.MANIFOLD.retract(p, v, masks)
>>> print(y_masks.tucker_ranks, y_masks.tt_ranks)                          # those of p
[2 3 2] [1 2 2 1]
>>> X, V = ut3.to_dense(*ut3.base_point_to_ut3(p, masks)), ut3.tangent_to_dense(v, masks)
>>> print(np.linalg.norm(ut3.to_dense(y, y_masks) - (X + V)) < 1e-3 * np.linalg.norm(V))
True
````

### Draft 7. `UT3CorewiseGeometry` (mf:495)

````text
The flat geometry of the core space: a point is the supercores of a T3, a vector a direction in which they move, the metric is the dot of the entries
in use, and the retraction is the sum. The instance is ``ut3.COREWISE``.

The tensor of a vector, :py:func:`~t3toolbox.uniform.corewise_vectors.pushforward`, is zero along the gauge directions of the cores. So the Gauss-Newton Hessian of a
fit is singular here: first-order and quasi-Newton methods are fine, and Newton needs a regularizer.

The masks stay those of the point throughout. The members are called as those of :py:class:`UT3ManifoldGeometry` are, with the masks also where the numbers
do not depend on them, so that one loop serves both.

With ``ut3.shared(ut3.COREWISE, sharing)`` the Tucker factors are tied within each group of modes: the vectors are those whose ``dB[i]`` are equal within a
group, and :py:meth:`riesz` takes the mean over it. That a point and a vector given to :py:meth:`retract` are tied is checked in safe mode.

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> x, masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
>>> v = ut3.COREWISE.randn(x, masks)
>>> y, y_masks = ut3.COREWISE.retract(x, v, masks)
>>> print(np.allclose(y.tt_supercore, x.tt_supercore + v.coordinates[1]), y_masks == masks)
True True

Shared, points and vectors are tied, and stay so:

>>> geometry = ut3.shared(ut3.COREWISE, (0, 0, 1))
>>> x, masks = geometry.base_point(*ut3.randn((6, 6, 5), (3, 3, 2), (1, 2, 2, 1)))      # tied by the mean
>>> y, y_masks = geometry.retract(x, geometry.randn(x, masks), masks)
>>> print(ut3.has_shared_tucker_factors(y, y_masks, (0, 0, 1)))
True
````

### Draft 8. `rank_adjustment_sweep` (ttt:801)

````text
One sweep that drops ranks the structure cannot use; the tensor stays. A truncated :py:func:`t3svd` can leave such ranks.

It reaches minimal ranks if ``x`` is orthogonal in the opposite direction: ``'right_to_left'`` after :py:func:`t3svd`, whose result is left-orthogonal.
In the other direction some may stay. The TT cores of the result are right-orthogonal after ``'right_to_left'`` and left-orthogonal after
``'left_to_right'``; its Tucker cores are orthonormal if those of ``x`` are.

The new ranks are in the masks and the widths stay; :py:meth:`UT3Supercores.narrowed` gives smaller arrays. The boundary legs are kept
(:doc:`/boundary_legs`). With ``sharing``, a group label for each mode, the ranks are those that tied factors can use, and the factors stay tied; they
must be tied within the groups, which is checked in safe mode (:doc:`/sharing`).

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> x, x_masks = ut3.randn((10, 10, 10), 9, (1, 9, 9, 1))
>>> y, y_masks, _, _ = ut3.t3svd(x, x_masks, max_tucker_ranks=[9, 1, 9], max_tt_ranks=[1, 9, 2, 1])
>>> print(ut3.has_minimal_ranks(y, y_masks))
False
>>> z, z_masks = ut3.rank_adjustment_sweep(y, y_masks)
>>> print(ut3.has_minimal_ranks(z, z_masks), ut3.allclose(y, z, y_masks, z_masks))
True True
>>> w, w_masks = ut3.rank_adjustment_sweep(y, y_masks, 'left_to_right')    # WRONG direction after t3svd: the same tensor, not minimal
>>> print(ut3.has_minimal_ranks(w, w_masks), ut3.allclose(y, w, y_masks, w_masks))
False True
````

### Draft 9. `randn` (ttt:397)

````text
A uniform T3 whose core entries are independent standard normal, from numpy's global state, and its masks.

Ranks are one number for all edges, one per edge, or arrays ``(d,)+C`` and ``(d+1,)+C`` that give each element of the stack its own. The padded widths
are the largest ranks. A ragged T3 cannot have ranks that vary over its stack; :py:func:`to_t3` gives a nested tuple of them.

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> x, masks = ut3.randn((5, 6, 7), (3, 4, 2), (1, 3, 2, 1))
>>> print(x)
UT3Supercores(shape=(5, 6, 7), N=7, n=4, r=3)
>>> tucker_ranks = np.array([[2, 4], [3, 5], [2, 3]])                      # (d,)+C, two T3s of different ranks
>>> tt_ranks = np.array([[1, 1], [2, 4], [2, 3], [1, 1]])                  # (d+1,)+C
>>> x, masks = ut3.randn((6, 7, 8), tucker_ranks, tt_ranks, stack_shape=(2,))
>>> print(x.n, x.r, masks.tucker_ranks[:, 0], masks.tucker_ranks[:, 1])
5 4 [2 3 2] [4 5 3]
````

### Draft 10. `UT3Supercores.direct_sum` (ttt:180)

````text
The direct sum of two chains, which is how uniform T3s are added: their bonds and boundary legs joined end to end, ``self``'s slots first. With its
legs closed with ones, the default everywhere, it is the sum of the two tensors. The difference is ``x.direct_sum(-y)``.

The masks: :py:meth:`UT3Masks.direct_sum`. Two legs with one slot in use become a leg with two, and stay so until :py:func:`squash_tails` closes them.

Where ``x`` stands in the environment ``a_x``, ``b_x`` and ``y`` in ``a_y``, ``b_y``, join the closing vectors as the legs are joined: close the sum with
``np.concatenate([a_x, a_y])`` on the left and ``np.concatenate([b_x, b_y])`` on the right (:doc:`/boundary_legs`).

>>> import numpy as np
>>> import t3toolbox.uniform as ut3
>>> np.random.seed(0)
>>> (x, x_masks), (y, y_masks) = (ut3.randn((4, 5, 6), 2, (2, 3, 2, 1)) for _ in range(2))
>>> z, z_masks = x.direct_sum(y), x_masks.direct_sum(y_masks)
>>> print(z_masks.tt_ranks, np.allclose(ut3.to_dense(z, z_masks), ut3.to_dense(x, x_masks) + ut3.to_dense(y, y_masks)))
[4 6 4 2] True
>>> a = np.random.randn(x.r)                                               # both in one environment: a on the left, ones on the right
>>> s, s_masks = ut3.squash_tails(z, z_masks, np.concatenate([a, a]))
>>> print(s_masks.tt_ranks, np.allclose(ut3.to_dense(s, s_masks), ut3.to_dense(x, x_masks, a) + ut3.to_dense(y, y_masks, a)))
[1 6 4 1] True
````
