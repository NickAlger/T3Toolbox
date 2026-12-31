# The backend geometries of a fit, the reduction of a start, and the packing of a batch: report

Tests: `tests/uniform/test_backend_geometries.py`, 44 tests, all passing, none an expected failure. They also pass at six other seeds. The run that matches
arguments and returns against the signatures has no new finding.

**No wrong number was found.** Every member of `UT3ManifoldGeometryOps` and `UT3CorewiseGeometryOps`, plain and shared, `point_objective`, `uniform_minimal` and
`pack_batch` compute what they should on every input tried: stacks, gaps in the masks, junk in every padding, surplus ranks.

`point_objective` stands in `fitting.py`. The objective at a point is on the list of this family, and the classes have no member of that name, so it is tested here.

## Found in the library: wording only

**A. A refusal names the old class, and guesses wrongly.** `UT3ManifoldGeometryOps.curvature_precompute` on a frame with wide boundary legs says

    ValueError UniformManifoldGeometryOps.curvature_precompute: frame_data must be squashed, a limitation of this implementation: its boundary legs have sizes 2 and 2.
        The call fits with centers and misfit_riemannian_gradient exchanged. Were they given in the other order?

The name is written out as `who=` in `_uniform_manifold_curvature_data`, and again for `ufv_lift_factors`, where the other members use `self._who(...)`. The question comes from the
matcher: centers and a gradient have the same shapes, so an exchange "fits" as well as the call did. The refusal itself is right, and tested. The old name has to go with the old class.

**B. Texts that hold for the old classes only.**

- `uniform_minimal`: "A uniform manifold fit needs this: its geometry holds the masks of the start fixed", with a link to `UniformManifoldGeometryOps.from_point`. The docstring of
  `UT3ManifoldGeometryOps` says the opposite of that geometry: "The start need not have minimal ranks".
- The module docstring of `uniform_fitting.py`: "`from_point`", and "minimal ranks, which the uniform manifold geometry requires".
- The return comment of `UT3CorewiseGeometryOps.base_point`: "this geometry's shape and masks". It holds no masks; they are the point's.

**C. `uniform_minimal`: "x itself if already minimal"** is not so where the real slots have gaps: the slots are then moved to the front. The docstring's body says that they are moved. The
tests hold what matters, the tensor and the ranks.

**D. `UT3CorewiseGeometryOps.retract`: "zero in the padding".** A docstring that promises something of the padding. Not tested.

**E. The companion `aux` is asked for by one member and made by two others.** With sharing, `riesz` refuses `aux=None`, while `retract` and `curvature_precompute` compute it where it is
left out. The reason given for `riesz` (it has no centers to make it from) is sound, so this is an observation, not a fault.

## Results that stand only in the tests

None that is a new bound. The order of the retraction is that of `docs/retraction_order.md`. Three identities, each with its argument:

- **The Riesz map** is tested by what defines it: `<W, V> = g . v` for a random gauged `v` (tied, with sharing), and `w` gauged (and tied). As `v` is generic, an error of the map shows with
  probability one. That it is the orthogonal projection onto the tangent space follows.
- **`retract` is exact for a vector with one TT coordinate `H[i]`:** `X + V` is then the chain with `Hc[i] + H[i]` in place of `Hc[i]`, which has the ranks of the point. With
  sharing such a vector is tied, since no factor moves.
- **`tangential_curvature`** is compared with `<Z, D^2 X[a, b]>`. The tensor is linear in each of its `2d` cores, so `D^2 X[a, b]` is the sum, over the ordered pairs of
  different cores, of the chains with one replaced by its change in `a` and the other by its change in `b`.

## The checklist

Seventeen rows. Everything they ask for on the new classes is held. Added after reading it: the points' members refuse a frame given in place of a point, and the retracted point is
left-orthogonal. Left out, with the reason:

| Row | Left out |
|---|---|
| `TestSharedManifoldGeometry::test_uniform` | that a retracted point has *minimal* ranks. The signature states no more ranks than the point, left-orthogonal cores and tied factors, and those are held |
| `TestTheCorewiseFrameIsThePoint::test_a_frame_of_another_form_raises` | the regularizer. It reaches a frame through `point_tangent` and `inner`, and each member is held to refuse a frame of another form, the old six-part corewise frame `(B, G, G, G, shape, masks)` among them |
| `TestUniformGeometryOps::test_ops_match_frontend` | agreement with the frontend: each member is compared with its definition |
| `TestPackSampleAndData::test_the_forms`, `test_the_width_and_the_packed_members` | equal bits and zeros in the padding. The zero coefficients of a jet are data, and are held |

## Not tested, and why

- **Which frame the zero tensor gets:** by the brief. Held: orthonormal, the ranks of the frame given, zero centers, tied with sharing. A frame with gaps is refused there today (prefix masks, a
  stated limitation), and that is not held either.
- **Stored widths of the frame:** a Tucker width `min(n, N)` is allowed, so no width of `base_point` is asserted.
- **jax and `use_jit`** (`_member`, `_member_program`): by the brief.
- **The fields of the curvature data**, but for `eps` and `sigma_min`: the others are tested by what `lift`, `lift_transpose` and `tangential_curvature` make of them.

## Timings

The machine was busy with other runs (load about 11 on 4 cores), and single runs varied from 6 to 17 s. Of the two below the tests themselves take about 5 s; the rest is imports and collection. No test
dominates. The longest, `test_exact_where_the_ranks_suffice`, tries each mode of the retraction, plain and shared, with and without stacks.

| | as run | one thread |
|---|---|---|
| **the file, as pytest reports it** | 8.32 s | 9.47 s |
| `TestManifoldRetract::test_exact_where_the_ranks_suffice` | 1.45 s | 1.48 s |
| `TestManifoldMetric::test_riesz` | 0.59 s | 0.51 s |
| `TestPointObjective::test_definition` | 0.46 s | 0.44 s |
| `TestManifoldRetract::test_first_order` | 0.36 s | 0.55 s |
| `TestManifoldCurvature::test_lift_transpose` | 0.35 s | 0.16 s |
| `TestManifoldCurvature::test_tangential_curvature` | 0.28 s | 0.25 s |
| `TestManifoldCurvature::test_damping` | 0.27 s | 0.50 s |
| `TestManifoldMetric::test_inner` | 0.22 s | 0.18 s |
| `TestManifoldCurvature::test_lift` | 0.21 s | 0.23 s |
| `TestUniformMinimal::test_definition` | 0.18 s | 0.15 s |
| `TestManifoldRetract::test_the_new_point` | 0.17 s | 0.29 s |
| `TestManifoldBasePoint::test_definition` | 0.12 s | 0.35 s |
| `TestFramesOfAnotherForm::test_refusals` | 0.12 s | below the 15 slowest |
| `TestManifoldMetric::test_pair` | 0.11 s | 0.23 s |
| `TestManifoldCurvature::test_sigma_min` | 0.09 s | below the 15 slowest |

## The guidance page, the brief and the reference module

- The reference module has no point (a frame with consistent centers) with gaps and junk, and no gauged or tied vector. `random_point` here is the third copy of the helper in
  `test_backend_corewise_lift.py` and `test_shared_retract_project_transport.py`. It makes the point with the member `base_point`, which has a test of its own, and then moves the slots.
  A `random_point` in the reference module would remove all three.
- `real_slots` gives the slots over `C`; for a stack `K` there is only the private `_over_K`. `over_K` here is two lines (the report on `COREWISE` has the same remark).
- `tools/planted_faults.py` does not reach raw pairs `(cores, masks)`: its change `junk` fills the padding of `UT3Supercores` only, so for the whole backend it has "nothing to change".

## The fault script

Four lines are not seen, and none asks for a test:

| Line | Why |
|---|---|
| `ignore:aux` of the corewise `riesz` and `retract` | `None` is the only value the signature allows |
| `ignore:aux` of the manifold `retract` | the companion is a precomputation: left out, it is made again, and the numbers are the same. Both forms are tried |
| `ignore:plan` of `point_objective` | a plan changes memory and time, and numbers only by rounding. That the objective is right under one is tested |

The script plants no fault in a member without a default, which is most of them. So 18 wrong versions were planted by hand: padding read by `inner` or `pair`; the sharing dropped in `riesz`
(both geometries), in `retract` and in the curvature data; the sign of a vector, or its `V`, lost in `retract`; the norm read off the last core; the centers returned as the point's vector; a factor in
`lift_transpose` and in `tangential_curvature`; another default damping; centers at zero that are not zero; no check of the legs; groups left out of `==`; no reduction in `uniform_minimal`; and
its sharing left out of the check for minimal ranks. The groups in `==` were not seen at first, since a set compares hashes before it compares objects: the test now compares each pair.
The last is still not seen, and is no fault: it only sends a start that is minimal already through the reduction.

The tables are of the run before two small additions (`test_refuses_wide_legs` of the metric, and the pairs in `test_different`).

```
target: geometry._UniformManifoldMembers.with_sharing
tests:  -k Manifold or Parameters
  unchanged                            green   12.9 s
  nudge                                green   11.6 s   wanted green  nothing to change
  junk                                 green   12.2 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.with_sharing
tests:  -k Corewise or Parameters
  unchanged                            green    6.7 s
  nudge                                green    5.9 s   wanted green  nothing to change
  junk                                 green    5.3 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.point_cores
tests:  -k Manifold or Parameters
  unchanged                            green   11.3 s
  nudge                                green    8.8 s   wanted green  ok
  junk                                 green    8.1 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.point_cores
tests:  -k Corewise or Parameters
  unchanged                            green    5.1 s
  nudge                                green    4.2 s   wanted green  nothing to change
  junk                                 green    4.0 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.precompute
tests:  -k Manifold or Parameters
  unchanged                            green    9.8 s
  nudge                                green   10.6 s   wanted green  ok
  junk                                 green   10.0 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.precompute
tests:  -k Corewise or Parameters
  unchanged                            green    5.0 s
  nudge                                green    4.6 s   wanted green  nothing to change
  junk                                 green    4.2 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.riesz
tests:  -k Manifold or Parameters
  unchanged                            green   10.0 s
  ignore:aux                           red      9.0 s   wanted red    seen
  nudge                                green    8.5 s   wanted green  ok
  junk                                 green    9.7 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.riesz
tests:  -k Corewise or Parameters
  unchanged                            green    6.2 s
  ignore:aux                           green    4.8 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  nudge                                green    5.0 s   wanted green  ok
  junk                                 green    5.6 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.inner
tests:  -k Manifold or Parameters
  unchanged                            green   12.7 s
  nudge                                green   11.1 s   wanted green  ok
  junk                                 green   11.2 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.inner
tests:  -k Corewise or Parameters
  unchanged                            green    5.8 s
  nudge                                green    4.4 s   wanted green  ok
  junk                                 green    4.3 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.pair
tests:  -k Manifold or Parameters
  unchanged                            green    9.3 s
  nudge                                green    9.3 s   wanted green  ok
  junk                                 green    8.9 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.pair
tests:  -k Corewise or Parameters
  unchanged                            green    4.7 s
  nudge                                green    5.6 s   wanted green  ok
  junk                                 green    4.9 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.point_tangent
tests:  -k Manifold or Parameters
  unchanged                            green    9.1 s
  nudge                                green    8.1 s   wanted green  ok
  junk                                 green    8.3 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.point_tangent
tests:  -k Corewise or Parameters
  unchanged                            green    4.3 s
  nudge                                green    3.8 s   wanted green  nothing to change
  junk                                 green    3.9 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.zero_base_point
tests:  -k Manifold or Parameters
  unchanged                            green    8.3 s
  nudge                                green    7.9 s   wanted green  ok
  junk                                 green    7.6 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.zero_base_point
tests:  -k Corewise or Parameters
  unchanged                            green    4.5 s
  nudge                                green    3.8 s   wanted green  nothing to change
  junk                                 green    4.1 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.curvature_precompute
tests:  -k Manifold or Parameters
  unchanged                            green    8.4 s
  nudge                                green    7.9 s   wanted green  ok
  junk                                 green    8.0 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.curvature_precompute
tests:  -k Corewise or Parameters
  unchanged                            green    4.3 s
  nudge                                green    3.9 s   wanted green  nothing to change
  junk                                 green    3.9 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.lift
tests:  -k Manifold or Parameters
  unchanged                            green    8.5 s
  nudge                                green    8.2 s   wanted green  ok
  junk                                 green    7.2 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.lift
tests:  -k Corewise or Parameters
  unchanged                            green    4.0 s
  nudge                                green    3.6 s   wanted green  nothing to change
  junk                                 green    2.8 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.lift_transpose
tests:  -k Manifold or Parameters
  unchanged                            green    5.1 s
  nudge                                green    6.5 s   wanted green  ok
  junk                                 green    6.8 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.lift_transpose
tests:  -k Corewise or Parameters
  unchanged                            green    3.1 s
  nudge                                green    3.3 s   wanted green  nothing to change
  junk                                 green    3.5 s   wanted green  nothing to change
target: geometry._UniformManifoldMembers.tangential_curvature
tests:  -k Manifold or Parameters
  unchanged                            green    7.5 s
  nudge                                green    5.4 s   wanted green  ok
  junk                                 green    5.4 s   wanted green  nothing to change
target: geometry._UniformCorewiseMembers.tangential_curvature
tests:  -k Corewise or Parameters
  unchanged                            green    2.9 s
  nudge                                green    3.1 s   wanted green  nothing to change
  junk                                 green    3.2 s   wanted green  nothing to change
target: geometry.UT3ManifoldGeometryOps.base_point
tests:  -k Manifold or Points or PointObjective
  unchanged                            green    6.7 s
  nudge                                green    6.1 s   wanted green  ok
  junk                                 green    5.7 s   wanted green  nothing to change
target: geometry.UT3CorewiseGeometryOps.base_point
tests:  -k Corewise or Points or PointObjective
  unchanged                            green    3.5 s
  nudge                                green    3.3 s   wanted green  nothing to change
  junk                                 green    3.3 s   wanted green  nothing to change
target: geometry.UT3ManifoldGeometryOps.stack_shape
tests:  -k Manifold or Points or PointObjective
  unchanged                            green    6.3 s
  nudge                                green    5.8 s   wanted green  nothing to change
  junk                                 green    5.8 s   wanted green  nothing to change
target: geometry.UT3CorewiseGeometryOps.stack_shape
tests:  -k Corewise or Points or PointObjective
  unchanged                            green    3.9 s
  nudge                                green    3.1 s   wanted green  nothing to change
  junk                                 green    2.8 s   wanted green  nothing to change
target: geometry.UT3ManifoldGeometryOps.retract
tests:  -k Manifold or Points or PointObjective
  unchanged                            green    6.3 s
  ignore:aux                           green    5.0 s   wanted red    NOT SEEN (it changed an argument in 2 calls)
  nudge                                green    5.5 s   wanted green  ok
  junk                                 green    4.9 s   wanted green  nothing to change
target: geometry.UT3CorewiseGeometryOps.retract
tests:  -k Corewise or Points or PointObjective
  unchanged                            green    3.7 s
  ignore:aux                           green    3.2 s   wanted red    NOT SEEN (it changed an argument in 0 calls)
  nudge                                green    2.6 s   wanted green  ok
  junk                                 green    2.8 s   wanted green  nothing to change
target: geometry.UT3ManifoldGeometryOps.point_norm_sq
tests:  -k Manifold or Points or PointObjective
  unchanged                            green    5.2 s
  nudge                                green    4.8 s   wanted green  ok
  junk                                 green    4.7 s   wanted green  nothing to change
target: geometry.UT3CorewiseGeometryOps.point_norm_sq
tests:  -k Corewise or Points or PointObjective
  unchanged                            green    2.8 s
  nudge                                green    2.9 s   wanted green  ok
  junk                                 green    3.4 s   wanted green  nothing to change
target: geometry.UT3ManifoldGeometryOps.point_data
tests:  -k Manifold or Points or PointObjective
  unchanged                            green    5.3 s
  nudge                                green    6.3 s   wanted green  nothing to change
  junk                                 green    8.0 s   wanted green  nothing to change
target: geometry.UT3CorewiseGeometryOps.point_data
tests:  -k Corewise or Points or PointObjective
  unchanged                            green    4.3 s
  nudge                                green    4.2 s   wanted green  nothing to change
  junk                                 green    4.5 s   wanted green  nothing to change
target: geometry.UT3ManifoldGeometryOps.require_frame_structure
tests:  -k ManifoldPoint
  unchanged                            green    3.9 s
  nudge                                green    3.6 s   wanted green  nothing to change
  junk                                 green    3.8 s   wanted green  nothing to change
target: fitting.point_objective
tests:  -k PointObjective
  unchanged                            green    4.7 s
  ignore:regularizer                   red      5.0 s   wanted red    seen
  ignore:plan                          green    4.4 s   wanted red    NOT SEEN (it changed an argument in 12 calls)
  nudge                                green    3.2 s   wanted green  ok
  junk                                 green    4.4 s   wanted green  nothing to change
target: fitting.uniform_minimal
tests:  -k UniformMinimal
  unchanged                            green    3.8 s
  ignore:sharing                       red      4.3 s   wanted red    seen
  nudge                                green    3.1 s   wanted green  ok
  junk                                 green    3.5 s   wanted green  nothing to change
target: uniform_fitting.pack_batch
tests:  -k PackBatch
  unchanged                            green    3.9 s
  ignore:N                             red      3.7 s   wanted red    seen
  nudge                                green    4.9 s   wanted green  ok
  junk                                 green    3.0 s   wanted green  nothing to change
```
