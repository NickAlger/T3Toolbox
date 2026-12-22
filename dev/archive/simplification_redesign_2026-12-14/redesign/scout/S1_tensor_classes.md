# S1: the tensor classes and their algebra, scouted for the boundary principle

Scope: `t3toolbox/tucker_tensor_train.py`, `t3toolbox/uniform_tucker_tensor_train.py`, and in `t3toolbox/backend/`:
`algebra/t3_*`, `tt_*`, `ut3_*`, `ranks.py`, `stacking.py`, `base/` (boundary-relevant parts), `T3Weights`, `UT3Weights`.
Line numbers are today's (the ragged frontend has moved about 8 lines since `survey/functions.csv`).
Every def is a row of `S1_functions.csv` (405 rows, 350 public); this page gives the findings. Nothing in the
library was changed. "End" below means one of the two boundary legs; `r0`, `rd` are their sizes.

## Two silent wrong answers found on the way (confirmed by running them)

| What | Where | Run | Cause |
|---|---|---|---|
| Uniform `norm()` is wrong whenever `r0 > 1` | `ut3_linalg.py:163-176`, reached from `UniformTuckerTensorTrain.norm` (`uniform_tucker_tensor_train.py:753`) via `ut3_norm` (`:251`) | `UniformTuckerTensorTrain.randn((4,5,6),(2,3,2),(2,3,3,2)).norm()` gives 321.85; the dense norm is 283.67. `use_orthogonalization=False` gives the right 283.67 | it left-orthogonalizes first and squashes after (`:172`), which destroys the orthonormality of the first core. Ragged `t3_norm` squashes first (`t3_linalg.py:240`) and is right |
| Uniform left/right orthogonalization loses content when an end mask is not a prefix | `ut3_orthogonalization.py:117` (step-0 rows built from `prefix_mask(new_bond_ranks[0])`), `:244`, `:259` (all `d+1` bond masks rewritten as prefixes) | `ut3_add` of two `from_t3(..., squash_tails=False)` trains (end masks `[T,T,F,T,T]`), then `.left_orthogonalize_tt_cores().to_dense()` differs from the sum; interior gappy masks are handled correctly (checked) | the end bonds are not re-based by the sweep, yet their masks are replaced by prefixes. Reachable only through the backend `ut3_add`; the frontend `+` squashes first |

Both are cases of one pattern: the uniform layer silently relies on `r0 = rd = 1`, which it maintains by squashing
in `+` (`:727`), `sum_stack` (`:740`) and `from_t3` (default `squash_tails=True`), while `validate` (`:509`)
allows any end width.

## 1. The boundary census

129 public functions or methods have a result that depends on how the ends are treated (CSV column
`boundary_dependent`; 9 private helpers too). Grouped by what the ends do today:

| Group | Today at the ends | Members (frontend / backend) | `None` (open) | array (closing vector) |
|---|---|---|---|---|
| Dense form | `t3_conversions.py:80-84`: `mu_L = ones(r0)`, `mu_R = ones(rd)`, contracted | `to_dense` (ragged `:948`, uniform `:560`); `t3_to_dense`, `t3_to_dense_chain`, `ut3_to_dense` | an axis of the result: `stack+(r0,)+shape+(rd,)`, as ragged `to_dense(squash_tails=False)` already gives for both ends at once. Uniform: select the real slots with the end mask (it may be gappy) | `mu_L`, `mu_R` = the vectors; uniform: scatter the real-length vector into the masked slots |
| Squash | `tt_operations.py:78,83` einsum with `ones((r,1))`; uniform `:105,111` sums the end bond into slot 0 | `squash_tails` (ragged `:1105`, uniform `:605`), `t3_squash_tails`, `tt_squash_tails`, `ut3_squash_tails`; uniform `from_t3` / `t3_to_ut3` (`ut3_conversions.py:56`) | that side untouched | the vector in place of the ones; that end becomes size 1 |
| Zipper (inner products) | `tt_operations.py:190` `Z0 = ones((rA0, rB0))`; `t3_linalg.py:215` `M_sp = ones`, `:226` closes with `ones(rd_x), ones(rd_y)`; `ut3_linalg.py:158,160` | `inner` (ragged `:2398`, uniform `:742`), `t3_inner_product`, `ut3_inner_product`, `ut3_inner`, `tt_zipper_left_to_right/right_to_left`, weighted inners | the leg is contracted between the operands: `Z0 = identity` (needs `r0x == r0y`), close with a trace. Open on one operand only leaves a leg: the result is a vector | `Z0 = outer(bx, by)`, close with the right vectors. One vector per operand per end |
| Norm | squash first (`t3_linalg.py:240`), left-orthogonalize, read the last core (`:243`) | `norm` (both layers), `t3_norm`, `ut3_norm`, weighted norms | skip the squash: left-orthogonalize and take the Frobenius norm of the last core over all its legs; correct as is for open legs | squash with the vector, then as today |
| Full sum over modes | `t3_operations.py:311` `M.sum(axis=(-2,-1))` | `sum` (ragged `:2599`), `t3_sum`; uniform `sum` goes through the sampling engine | the `(r0, rd)` matrix instead of a scalar; partial sums already pass the legs through | `bL^T M bR` |
| Sampling maps | the engine starts every sweep from ones: `backend/sampling/sampling_steps.py:1088` (`start_ones`), `:1124` (`start_node`) | 12 ragged methods (`entries`, `apply`, `probe`, their corewise transposes, tangents, Hessians, `:3448-4283`), 13 uniform (`:760-1098`) | the output gains the leg as an axis | the start vector is the given one. Sampling lane |
| Gradient and Hessian of `<z, Phi(theta)>` | squash `z` (`t3_linalg.py:727, 829, 957`); zippers start from ones; `d = 1` writes the ones by hand (`:741-742`, `:843-844`) | `t3_inner_product_corewise_transpose`, `t3_precompute_inner_product_sweep`, `t3_inner_product_corewise_hessian[_from_sweep]`, and the four `ut3_` twins | identity start between `z`'s and `theta`'s legs | `outer(b_z, b_theta)` |
| SVD of an end core | `t3_orthogonalization.py:250`: at `ii = d-1`, `einsum('...iax,...x,...xb->...iax', U, s, Vt)` sums the end leg into the factor; `:292` the same at `ii = 0` | `left_svd_tt_core` (`:2894`), `right_svd_tt_core` (`:2965`), `t3_left_svd_tt_core`, `t3_right_svd_tt_core` | no meaning (an end leg cannot be re-based inside one core): raise or leave it | `Vt @ b` in place of `Vt @ 1` |
| Truncation tools | squash on entry: `t3_svd.py:100, 222, 341`; `ut3_svd.py:360, 517`, with end masks forced to rank 1 at `:371, 529`; `_t3svd_shared` hard-codes end bonds 1 at `t3_svd.py:280` | `t3svd` (both), `share`, `rank_adjustment_sweep` (both), `t3svd_dense`, `T3Weights.from_t3svd`, `UT3Weights.from_ut3svd`, `t3svd`, `_t3svd_shared`, `t3_rank_adjustment_sweep`, `t3_share_tucker_factors`, `ut3svd`, `ut3svd_supercores`, `ut3_rank_adjustment_sweep`, `dense_ttsvd`, `dense_t3svd` | the sweep runs without the squash; `r0`, `rd` stay as outer legs; the end spectra `ss_tt[0]`, `ss_tt[d]` become real spectra; end caps must not truncate an open leg | squash with the vector, then as today |
| Products | Kronecker at every core including the ends (`t3_mult`); truncating products squash both operands (`t3_linalg.py:362-363, 572-573`), the fused one starts from `ones((1,1,1))` (`:372`) | `__mul__` (T3 operand), `t3m`, `t3_mult`, `t3m_form_then_round`, `t3m_inplace_fused`, `t3m_swap` | `t3_mult`: the end leg is the pair `(a, a')`, sensible. The truncating methods: no meaning | the result's vector is `kron(bx, by)`; truncating methods squash each operand with its own vector |
| Sums | block-diagonal at every core including the ends (`t3_linalg.py:77-87`): `r0 = rx0 + ry0`; `sum_stack` squashes to perform the sum (`:162`); uniform `+`, `sum_stack` squash after | `__add__`, `__sub__`, `allclose` (both layers), `sum_stack` (both), `t3_add`, `t3_sum_stack`, `t3_plus_scalar`, `ut3_add`, `ut3_sum_stack` | see section 3 | see section 3 |
| Rank arithmetic | `ranks.py:133, 141` set `r0 = rd = 1`; also `:260, 281` (oversampled), `:580-581` (raw sweep), `:658-670` (orthogonal representations), `:485-488, 516` (ends never grow); `edge_condition_numbers` gives 1.0 at size-1 ends | `minimal_ranks`, `get_minimal_ranks`, `has_minimal_ranks`, `has_numerically_minimal_ranks`, `oversampled_ranks`, `continuation_ranks` (ragged); three uniform twins; 8 functions of `ranks.py` | `r0`, `rd` held fixed as outer legs (minimal ranks of the open tensor) | same as ones: only open or closed matters, not the vector |
| Constructors | `t3_from_canonical` builds ends of size `cr` with superdiagonal cores; the ones closure performs the CP sum | `from_canonical` | `x[a,...,b] = δ_ab ∏ F_i[a,:]` | `bL * bR` are the CP weights. Document; no keywords |

Where the ones are written by hand: 17 lines in all (`tt_operations.py:78, 83, 105, 111, 190`;
`t3_conversions.py:80-81`; `t3_linalg.py:215, 226, 243, 372, 741-742, 843-844`; `t3_operations.py:311`;
`t3_orthogonalization.py:250, 292`; `ut3_linalg.py:158, 160, 174`; and the engine's `sampling_steps.py:1088, 1124`).
Everything else closes the ends by calling `tt_squash_tails` (24 call sites listed in the CSV column
`ones_site`). So the maintainer's expectation holds: most of the work is giving `tt_squash_tails`, the zipper start,
`to_dense` and the engine start the vectors.

Boundary-neutral (no row in the census, but worth knowing): orthogonalization (`t3_left/right_orthogonalize`,
`tt_left/right_orthogonalize`, down/up, `orthogonalize_relative_to_*`) preserves the open tensor, so it is right for
any closure applied afterwards; `reverse` swaps the ends (its docstring claims `tt_ranks=(1,...,1)`, its example
prints `(4,3,2,1)`); `resize` pads ends with zeros (right for any closing vector) or truncates them (changes the tensor);
`t3_absorb_weights` scales the end legs (`t3_operations.py:356-358`): closing with `b` afterwards is closing with `w∘b`.

## 2. Levels

Of the 350 public defs: 294 algebraic, 55 tools, 1 analytic in the strict sense. The level is in the CSV column
`level`; `property_needed` and `checked_where` are filled where a property matters.

| Function | Property its result needs | Checked today | Rule on data or precondition |
|---|---|---|---|
| `ut3_norm_orthogonalized` (`ut3_linalg.py:163`) | left-orthogonal and `r0 = 1` | no | precondition, unchecked; the `r0 = 1` part is the bug above |
| `_reduce_left_to_right` (`ut3_svd.py:158`), `ut3_rank_adjustment_sweep` (`:129`), uniform `rank_adjustment_sweep` (`:1232`) | input orthogonal in the opposite direction (lossy otherwise: the masks shrink) | no; documented as required | precondition, unchecked |
| `t3svd(assume_orthogonal=True)`, `ut3svd`, `ut3svd_supercores(skip_orthogonalization=True)` | right-orthogonal input | no ("not enforced") | precondition of an option, unchecked |
| `t3svd`, `rank_adjustment_sweep`, `resize` with `sharing=` (both layers) | tied Tucker factors | frontend, safe mode: `tucker_tensor_train.py:1287, 4519, 4792`; `uniform_tucker_tensor_train.py:1193, 1269` | precondition, checked as the guide asks |
| `t3_rank_adjustment_sweep` (ragged) | minimal output only from oppositely orthogonal input | n/a | caveat (lossless either way) |
| `down/left/right/up_svd_*`, `t3m_*` | optimal truncation only at an orthogonal center | n/a | caveat |
| `t3_norm`, `t3_inner_product`, `ut3_inner` | none: exact at any end size (they squash first) | n/a | algebraic; the orthogonalization inside is an implementation detail |
| minimal-rank functions | none, but "minimal" is defined for the ones-closed tensor | n/a | the definition bakes in `r0 = rd = 1` |

Tools: squash, the orthogonalizations, the edge SVDs, `t3svd` and its family, `share`, `rank_adjustment_sweep`,
the truncating products, `from_t3svd` weights. Checkers (`is_left/right_orthogonal`, `*_orthogonality_residual`,
`has_*`) are algebraic; the orthogonality residual checks the end cores as 3-tensors including the end leg, which
is the open meaning (`t3_orthogonalization.py:62-69`), as working-design item 6 wants.

## 3. Sums, products and the ends

| Operation | How the ends are built today | Result's closing vector when the operands are closed with `bx`, `by` | Right for open legs? |
|---|---|---|---|
| `x + y` (`t3_add`, `t3_linalg.py:52`) | block-diagonal at all cores: `r0 = rx0 + ry0` (two `r0=1` trains give `(2, 4, 4, 2)`, checked) | `concat(bx, by)` | No. The standard TT sum (first core `[Gx0 Gy0]` along its right leg, last core stacked along its left, interior block-diagonal) is the open sum when `rx0 = ry0`, and it is also the closed sum for any common closing vector; it keeps `r0` instead of doubling it |
| uniform `+` | `ut3_add` (end masks concatenated, gappy) then squash | squash makes it 1 | no (squashed) |
| `x - y`, `allclose` | via `+` and scale | as `+` | as `+` |
| `s * x`, `-x` | scales the last Tucker core | unchanged | yes, boundary-neutral |
| `x + s` (`t3_plus_scalar`) | `+` with a rank-1 ones train: `r0 = rx0 + 1` | `concat(bx, 1)` | ambiguous: `s` at every `(a, b)` or at one; with a closing vector the added train needs an end core `u` with `b·u = 1` |
| `x * y` (`t3_mult`) | Kronecker at all cores: `r0 = rx0 * ry0` | `kron(bx, by)`, A-major | yes: the leg is the pair `(a, a')` |
| `t3m` with truncation | squashes both operands first, result `r0 = rd = 1` | squash each operand with its own vector first | no meaning: the fused sweep starts from a `1×1×1` carry, the swap method contracts the two right legs at its seam |
| `sum_stack` (`t3_linalg.py:92`) | block-diagonal over the stack `S` at every core, then squash | squash with `1_S ⊗ b` | contract only the stack index at each end with ones (the matrix `1_S ⊗ I`): the result keeps `r0`, `rd` and is then right for every closure, so it needs no keywords |
| `concatenate` (join) | seam ranks must match (`t3_operations.py:168`) | the outer ends of the first and last pieces carry the closing vectors | yes |
| `T3Weights.concatenate` / `.kronecker` | concatenate / Kronecker the end weights too | follows `+` / `*` | follows the construction chosen for `+` |

**Inner products and norms.** The zipper starts from `Z0 = ones((rA0, rB0))`, which equals `outer(1, 1)`, and ends with
ones: it is exact at any end size for the ones closure (checked: `x.inner(y)` matches dense with `r0 = rd = 2`). The
ragged inner and norm also squash first, so the zipper always starts at `1 × 1` there. The ragged norm is exact at any
end size; the uniform norm is not (bug above). For open legs the inner product needs equal end sizes on both operands.

**A finding that simplifies the plan.** With the standard TT sum at the ends, `+`, `-` and `sum_stack` need no
boundary keywords at all: their result is the open sum, and closing it with any vector gives the sum of the operands
closed with that same vector. Only operands closed with *different* vectors need the block construction, and that
case is better served by squashing each operand first. Cost: `+` returns different end ranks (`r0` rather than
`rx0 + ry0`), which changes `T3Weights.concatenate` at the ends and any test that checks the ranks of a sum; the
uniform `+` would stop squashing. The binary operators (`+`, `*`) cannot take keywords anyway.

## 4. Segments

What exists today:

| Thing | Where | Note |
|---|---|---|
| `TuckerTensorTrain.segment(start, stop)` | `tucker_tensor_train.py:1019`; `t3_operations.py:111` | slices both stores; Python slice rules in the backend, `stop > start` required |
| `TuckerTensorTrain.concatenate(xx)` (static) | `:1062`; `t3_operations.py:145` | join; checks seam ranks |
| `reverse` | ragged `:1138`, uniform `:601`; `tt_reverse` (`tt_operations.py:31`), `ut3_reverse` (`ut3_operations.py:118`) | swaps the ends |
| uniform segment or join | none | `ut3_pad_ranks` (`ut3_operations.py:94`) is the only width helper (`n`, `r`; not `N`) |
| `__getitem__` | none on `TuckerTensorTrain`, `UniformTuckerTensorTrain`, `T3Weights`, `UT3Weights` | stack indexing goes through `unstack()`; `has_numerically_minimal_ranks` indexes the stack by hand (`:798-801`) |
| sub-chains inside algorithms | `t3_orthogonalize_relative_to_tucker_core`/`_tt_core` (`t3_orthogonalization.py:367, 399`: split at `ii`, orthogonalize each part, rejoin); `_inner_product_frame_transpose` and `t3_precompute_inner_product_sweep` (zippers over `[:-1]` and `[1:]`, `t3_linalg.py:744-745, 846-847`); `t3m_swap` (joins `x` with reversed `y` into a `2d` chain whose seam contracts their two right ends); `t3_sum` (removes a site, pushes `M` into a neighbour); `tt_left_orthogonalize` (scan over `[1:]`) | |

What `segment` and a join need:

- **Ragged**: exactly today's `t3_segment` / `t3_concatenate`. A segment's ends are interior bonds of the original,
  so its natural reading is open. Under "default ones" its `to_dense()` sums over an interior bond index, which is a
  meaningless tensor. This is a real tension with the default (see the last section).
- **Uniform segment**: `tucker_supercore[start:stop]`, `tt_supercore[start:stop]`, `tucker_edge_mask[start:stop]`,
  `tt_edge_mask[start:stop+1]` (the `d + 1` bonds give `stop - start + 1`), `shape[start:stop]`. The padded `n`, `r`,
  `N` can stay; shrinking them to the segment's maxima is optional.
- **Uniform join**: both pieces at common padded widths (`ut3_pad_ranks` for `n`, `r`; padding `N` has no helper),
  equal stacks, and the two seam masks equal slot by slot (equal counts are not enough: after `+` the masks are
  gappy, and the seam contraction pairs slot with slot). Then drop one seam mask and concatenate along axis 0.
- **Syntax**: `x[i]` is free today. Elsewhere in the library leading axes are stack axes (`W + K + C`), so a reader
  of `x[i]` will expect a stack index; using `x[a:b]` for a segment would give the brackets two meanings. A named
  method (`segment`, as today) avoids that.
- **Naming**: `TuckerTensorTrain.concatenate` is a join along the modes, while `T3Weights.concatenate` and
  `UT3Weights.concatenate` are direct sums for `+`. The word already names two things.

## 5. Analytic requirements living in layouts (or silently assumed)

| Where | What | Kind |
|---|---|---|
| uniform `+` (`uniform_tucker_tensor_train.py:727`), `sum_stack` (`:740`), `from_t3` default (`:566`, `ut3_conversions.py:56`) | squash the ends to 1: an invariant kept by the operations, not by `validate` | the layout is algebraic, the operations keep it analytic |
| `ut3_norm_orthogonalized` (`ut3_linalg.py:163-176`) | assumes `r0 = 1` after orthogonalizing | silent assumption, wrong answer |
| `ut3_left/right_orthogonalize_tt_cores` (`ut3_orthogonalization.py:117, 244, 259`) | assume the end masks are prefixes | silent assumption, wrong answer on gappy ends |
| `compute_minimal_ranks` (`ranks.py:133, 141`) and everything built on it | "minimal" fixes `r0 = rd = 1`; any train with a wider end is never minimal (`(x + y).has_minimal_ranks` is False) | definition tied to the ones closure |
| `T3Weights` docstring (`tucker_tensor_train.py:4917`: TT-bond edges "ends r₀=r_d=1") | documented, not validated; `from_t3svd` returns end weights of size 1, inconsistent with `x` when `r0 > 1` | docstring rule |
| `ut3_operations.py:45` (`UT3WeightsData` comment) | "weights live only on the internal edges", yet the `d + 1` TT weights include the two ends | wording |
| `t3m_*` (`t3_linalg.py:360-363, 569-573`), `docs/t3m_methods.md` | truncating products canonicalize the ends to 1 | a tool inside an algebraic operation |
| `UT3Masks` docstring (`uniform_tucker_tensor_train.py:401`) | masks "canonically a prefix, gappy after +" | layout allows gappy; interior gappy handled, ends not |
| ragged `TuckerTensorTrain.validate` (`:883`) | purely structural | already as the principle wants |
| `t3svd(assume_orthogonal)`, `ut3svd_supercores(skip_orthogonalization)`, uniform rank adjustment | orthogonality preconditions, unchecked | preconditions of functions (right place), unchecked |

## 6. The tools between the levels

| Tool | Signature today | At the ends today | With boundary vectors |
|---|---|---|---|
| `tt_squash_tails(tt_cores)`; `t3_squash_tails(data)`; `ut3_squash_tails(data)`; `x.squash_tails()` | no options | contracts both ends with ones; uniform sums into slot 0 and sets the end masks to `[T,F,...]` | `squash_tails(left_boundary=ones, right_boundary=ones)`: an array is contracted in (that end becomes 1); `None` leaves that end. Uniform takes the real-length vector and scatters it into the masked slots. This is the move from a wide closed end to the analytic level |
| `t3svd(x, max_tt_ranks, max_tucker_ranks, rtol, atol, assume_orthogonal, sharing) -> (x, ss_tucker, ss_tt)`; `ut3svd(data, max_tucker_ranks, max_tt_ranks, assume_orthogonal, sharing)` | squash first; end caps unused; `ss_tt[0]`, `ss_tt[d]` have one entry | `left_boundary=`/`right_boundary=`: an array is squashed in first (today's path); `None` keeps the end as an outer leg: no squash, end spectra are real, an end cap must not truncate it. Output left-orthogonal as today |
| `t3_left/right_orthogonalize(x)`, `tt_left/right_orthogonalize(tt_cores, return_variation_cores, pad_masks)`, down/up, `orthogonalize_relative_to_*` | none | preserve the open tensor; the first or last core is orthonormal as a 3-tensor including its end leg | need no keywords. Orthonormal is then right for open or size-1 ends; for a wide end closed by a vector, squash first. Uniform: keep the input end masks (fix) |
| `left_svd_tt_core(ii, min_rank, max_rank, rtol, atol)`, `right_svd_tt_core(...)` | as above | at the end index they fold the ones into the factor | an array replaces the ones; `None` raises or leaves the end |
| `rank_adjustment_sweep(direction, sharing)` | | squash first; minimal ranks with ends 1 | as `t3svd`; with `None`, minimal ranks keep `r0`, `rd` |
| `t3m(other, method, max_*, rtol, atol, oversample)` | | squash both operands | one vector per operand per end, squashed in first; `None` refused when truncating |

## 7. Size

| Count | What |
|---|---|
| 129 | public functions or methods whose result depends on the ends (ragged frontend 39, uniform frontend 32, backend 58) |
| 39 | mechanical: swap the ones (or the squash) for the given vector; open = skip it |
| 25 | the sampling methods (12 ragged, 13 uniform): mechanical in the engine (`start_ones`, `start_node`), with output-shape thought; sampling lane |
| 63 | need thought, in four groups below |
| 2 | `from_canonical` (both entries): document the reading, no keywords |

The 63 that need thought:

| Group | Count | The question |
|---|---|---|
| Sums and products: `+`, `-`, `allclose`, `sum_stack` (both layers), `*`, `t3m`, `t3_add`, `t3_sum_stack`, `t3_mult`, three `t3m_*`, `t3_plus_scalar`, `ut3_add`, `ut3_sum_stack` | 19 | two operands, so one keyword pair is not enough; `+` and `sum_stack` can become boundary-neutral (section 3); truncating products have no open meaning; `x + s` is ambiguous when open |
| Truncation and SVD tools: `t3svd`, `share`, `rank_adjustment_sweep`, `t3svd_dense`, the two end-core SVDs, `from_t3svd` (both layers) and their backends | 20 | what an open end means in a truncating sweep (kept as an outer leg, never truncated); the end-core SVDs have no open meaning |
| Rank arithmetic: minimal, oversampled, continuation, raw-sweep, orthogonal-representation ranks, manifold dimension, condition numbers, frame minimality | 17 | depends on open or closed only, not on the vector: a per-end flag, not a vector |
| Uniform defects: `norm` and the two orthogonalizations (frontend and backend) | 7 | fixes rather than keywords (squash before orthogonalizing; keep the input end masks) |

Roughly 85 functions would gain the two keywords as stated (the 39, the 25, the 20 tools, `inner`-type and norm-type
wrappers); the binary operations need a per-operand form or none, and the rank functions a flag.

## What the code says about `PRINCIPLES.md`

1. **One keyword pair per function does not fit binary operations.** `inner`, `+`, `*`, `t3m` have two operands with
   two ends each; `x + y` cannot take keywords at all. For `+` and `sum_stack` there is a construction needing none
   (section 3).
2. **Rank functions need open-or-closed, not a vector.** Minimal ranks, manifold dimension and the rest do not
   depend on the values of a closing vector.
3. **Default ones is wrong for segments.** A segment's ends are interior bonds; closing them with ones by default
   gives a tensor with no meaning. Either a segment defaults to open, or the default is per function.
4. **The HS norm and inner product are algebraic, not metric.** Ragged `norm` and `inner` are exact at any end size
   (they squash first). Working-design item 6 ("a metric function given a wide leg closed by a vector raises") can
   only mean the coordinate metric of the analytic level; it should not catch these.
5. **Item 5's open inner product needs equal end sizes**, and an end open on one operand only leaves a leg (a vector
   result). The principle should say which.
6. **Item 4 ("joining is concatenating the stores") is not enough on the uniform layer**: a join needs common padded
   widths and seam masks equal slot by slot.
7. **"The classes hold cores, as now" holds for the ragged class**; the uniform layer in practice keeps `r0 = rd = 1`
   through its operations, and two of its analytic paths silently depend on that (the two wrong answers above).
