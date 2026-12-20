# Writer notes: docs/howdoi/weights.md

## Proposed landing-page entry

**... weight a Tucker tensor train or a tangent vector?** → [Weights](weights.md)

- [see what an edge weight does to a T3](weights.md#what-a-weight-does), and take
  [weighted norms and inner products](weights.md#weighted-norms-and-inner-products)
- [take the reciprocal or square root of weights](weights.md#reciprocal-and-square-root)
- [weight a sum or an elementwise product](weights.md#weights-for-sums-and-products)
- [put a metric on the coordinates of a tangent vector](weights.md#what-the-metric-does)
- weight [stacked objects](weights.md#stacked-weights) or
  [uniform objects](weights.md#uniform-objects), and mind [the padding](weights.md#the-padding)
- do it all with the backend functions, [ragged](weights.md#backend-ragged) or
  [uniform](weights.md#backend-uniform)

(toctree entry: `weights`)

> Revised 2026-12-04 after the maintainer's ruling: singular-value weights are removed from the
> page (see response_r3.md). Notes 3, 4, 6, 7 and 8 below concern singular-value weights and are
> kept as findings for when that material returns.

## Programs and dependencies

All six programs need only numpy and t3toolbox: `weights_t3.py`, `weights_tangent.py`,
`weights_stacked.py`, `weights_uniform.py`, `weights_backend.py`, `weights_backend_uniform.py`.
No jax, scipy or optax. All four check runs print "ok".

## Left out, and why

- Regularizing a fit with weights (Grasedyck–Kramer regularizer): fitting layer, out of scope;
  also not yet packaged.
- `reverse`, `stack` (only `unstack` is used), `allclose`, `corewise_equal` on the weight classes:
  comparison is on the checking page; reversing and stacking weights are rare and mirror the T3
  methods of the same names.
- Converting weights between ragged and uniform: linked to `ragged_uniform.md#weights`, not repeated
  (the table cells for "weights by hand" in the uniform columns name `from_t3weights` /
  `t3weights_to_ut3weights` and link there).
- Sharing (`from_t3svd(x, sharing=...)`, `has_shared_tucker_weights`): one sentence plus a link to
  `sharing.md`.
- Gappy uniform masks from `concatenate` / `kronecker`: not shown; a one-line remark would need
  the masks page to make sense, and the reader with this task does not need it.
- Uniform stacked metrics (`K + C` on `UT3Tangent`): the ragged stacked section shows the rule,
  which is the same; weighting.md shows the uniform version.

## Surprising library behaviour (exact calls)

1. `T3Weights.is_consistent_with` disagrees with the operations on unstacked weights for a stacked
   T3. With `xs` stacked `(2,)` and `w1 = T3Weights.from_t3svd(xs).unstack()[1]`:
   `w1.is_consistent_with(xs)` is `False`, while `t3_weighted_norm(xs, w1)` and
   `t3_absorb_weights(xs, w1)` run and broadcast (the frontend guard
   `_require_t3_weights_consistent` allows stack `()`; the backend predicate
   `t3_weights_consistent` asks for the exact stack). Shown on the page.
2. On the uniform layer, `UT3Weights.concatenate` gives weights that do not fit the frontend sum:
   `uw.concatenate(uwy).is_consistent_with(ux + uy)` is `False`, because `+` squashes the boundary
   TT ranks to 1 and the concatenated weights have boundary ranks 2. They fit the unsquashed backend
   `ut3_linalg.ut3_add(x, y)`. So the frontend `+` / `concatenate` duality holds on ragged but not on
   uniform. Shown on the page.
3. Several places build a singular-value metric on the default frame, which `docs/weighting.md` and
   the `t3svd_orthogonal_representations` docstring say is the wrong gauge: the
   `T3Tangent.absorb_weights` docstring (`t3_orthogonal_representations(x)` with
   `from_t3weights(from_t3svd(x))`), the `UT3FrameWeights` class docstring
   (`ut3_orthogonal_representations(ux)` with `from_ut3svd(ux)`), and
   `docs/howdoi/ragged_uniform.md#weights` (`MANIFOLD.frame(x)` with `from_t3weights(from_t3svd(x))`).
   Those examples only compare norms or check structure, so they are not wrong as computations, but
   they model the pairing the docs warn against. The page shows that the same tangent vector gets a
   different weighted norm on `MANIFOLD.frame(x)` than on the `t3svd` frame, with no error.
4. Dividing uniform weight supercores by hand and absorbing the result: with
   `uwpad = UT3Weights.from_ut3svd(upad, n=8, r=6)` and
   `bad = UT3Weights(1.0 / uwpad.tucker_weight_supercore, 1.0 / uwpad.tt_weight_supercore, uwpad.masks)`,
   `ut3_weighted_norm(upad, bad)` raised `numpy.linalg.LinAlgError: SVD did not converge` (numpy 2.x,
   t3toolbox env), not a `nan`. The page shows only that the hand division makes `inf` and that
   `reciprocal` does not, since the failure mode may differ across BLAS builds.
5. The ragged backend has no reciprocal or square-root function for T3 weights or frame weights
   (the frontend methods are one-line comprehensions), while the uniform backend has
   `ut3_reciprocal_weights` / `ufv_reciprocal_weights` (which must guard the padding). The table
   gives the comprehension in the ragged backend cells.
6. `T3Weights.from_t3svd(x)` on a non-minimal `x` returns weights at the `t3svd` result's ranks,
   which do not fit `x` (documented in its docstring). Shown on the page with `x + y`.

## What the critic should look at first

- The claim in "Singular values as weights" that, without truncation, the Tucker weights are the
  singular values of the mode unfoldings and the TT weights those of the sequential unfoldings, with
  the norm on the boundary edges. I tested it on 4-mode non-minimal inputs over five seeds; the page
  checks one mode and one edge.
- The "Use the frame the singular values belong to" section: whether "the singular values weight the
  coordinates of the `t3svd` frame" is stated accurately and strongly enough.
- The four-column tables: the frontend spellings differ between ragged and uniform here
  (`from_t3svd` / `from_ut3svd`, `t3_` / `ut3_` free functions), so I split the frontend into two
  columns instead of marking exceptions.

## Added after critique r1

7. Pairing `from_t3svd(x)` with an unrounded `x`. The singular values belong to the cores `t3svd`
   returns; a weighted norm on any other representation of the same tensor gives a different number
   with no error (`t3_weighted_norm(x, T3Weights.from_t3svd(x))` vs the same on `x.t3svd()[0]`;
   ratios of 2 to 100 over seeds). On the rounded cores the weighted norm depends only on the tensor
   (checked against random non-orthogonal regaugings, 3 and 4 modes, non-minimal, stacked). These
   places pair `from_t3svd(x)` (or `from_ut3svd(ux)`) with an unrounded `x` and so, by that
   reasoning, model the wrong pairing:
   - `docs/weighting.md`, first example (`W = T3Weights.from_t3svd(x)` then
     `t3_absorb_weights(x, Wp)`, `t3_weighted_norm(x, Wp)` with `x = randn(...)`; the comment
     "a minimal-rank point" suggests minimal ranks suffice, which is not so) and the uniform example
     (`ut3_weighted_norm(ux, gk)` with `ux = from_t3(x)` unrounded);
   - the `T3Weights` class docstring (`t3_absorb_weights(x, from_t3svd(x))`);
   - the `UT3Weights` class docstring (`from_t3weights(T3Weights.from_t3svd(x), ...)` on unrounded
     `x`, then `ut3_weighted_norm(ux, Wr)`);
   - `docs/howdoi/ragged_uniform.md#weights` (`ut3_weighted_norm(ux, uw)` vs
     `t3_weighted_norm(x, weights)` with `weights = from_t3svd(x)` and `x` unrounded).
   The `from_t3svd` docstring itself is correct ("shape-consistent with the t3svd result ... with x
   itself when x has minimal ranks") but says nothing about the gauge for T3 weights, only for the
   tangent metric. Those examples only compare numbers computed the same way, so they print the
   right booleans; the point is what they teach.
8. Item 3 above (the default frame) holds with the singular values as the metric; with the
   reciprocal the gap on the page's example is about 1e-8 relative (the critic measured up to 2e-2
   when only the down family is weighted).
