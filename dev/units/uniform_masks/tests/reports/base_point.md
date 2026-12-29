# The point of a T3: `orthogonal_representations`, `t3svd_orthogonal_representations`, `MANIFOLD.base_point`, `base_point_to_ut3`

Tests: `tests/uniform/test_base_point.py` (14) and `tests/uniform/test_backend_base_point.py` (11), about 3 s together. All pass; no function gave a wrong
tensor or a frame that is not orthonormal. They also passed at eight other sets of seeds. In the mode that checks signatures there is one finding, already on
the committed list.

## Findings about the library

**1. With `already_left_orthogonal=True` the widths are not those the signature states.** `orthogonal_representations` says "at the widths nD = min(n, N),
nU = min(nD, r r)", and `ut3_orthogonal_representations` says the same. With the option the Tucker cores are passed through, so `nD` is `n`. The same holds of
the point of `t3svd_orthogonal_representations`. The masks fit the arrays, so the numbers are right. Not tested; either the comment or the code should change.

```python
x, m = random_t3(np.random.default_rng(0), (3, 2), n=6, N=3, tucker_ranks=np.array([3, 2]))
ut3.orthogonal_representations(x, m)[0].frame.nD                                                        # 3
ut3.orthogonal_representations(orthogonal_t3(x, m, 1), m, already_left_orthogonal=True)[0].frame.nD     # 6
```

**2. `t3svd_orthogonal_representations` does not say how to read its singular values.** The signature gives their real slots as "mm, mq the masks of its T3", and
that T3 is not returned. They can be read through what is returned: `ss_tucker` through `masks.down_mask`, and `ss_tt` through `masks.frame_left_mask` at
bonds `0 .. d-1` and `masks.frame_right_mask` at bond `d` (the masks of `base_point_to_ut3`). The tests read them so. A line in the docstring would do.

**3. Docstring of `orthogonal_representations`: "comes out smaller on one side of its edge".** That is so when the right side of the network cannot fill the rank.
When the left side cannot, both ranks fall: in `test_ranks`, bond 1 of the second element has rank 5 with 1 * 2 to its left, and left and right both come out 2.

**4. What the end cores of the frame are is not stated on the uniform layer.** The tests ask that the whole left chain, with `L[d-1]`, spans the tensor as seen from its
right leg, and the right chain, with `R[0]`, the tensor as seen from its left leg. The docstring of the backend's `t3_orthogonal_representations`, which does the work, says how
the two cores are made; `orthogonal_representations` and `ut3_orthogonal_representations` promise only an orthonormal frame. A sentence there would do.

**5. The doctest of `ufv_point_cores` uses the old `UniformTuckerTensorTrain`,** which is to be removed.

## Results that stand only in the tests

- **The ranks of the frame, for random cores** (backend `test_ranks`), with `T` the tensor, legs open: `down[i]` is the rank of the Tucker core; `left[k]`, for
  `0 < k < d`, that of the cores of `x` left of bond `k`, as a matrix onto the bond; `right[k]`, for `k < d`, that of `T` unfolded at bond `k`; `up[i]` that of `T` at
  mode `i`; `left[d]` that of `T` at the right leg. Argument: the left sweep factors the left part, so its rank stands at the bond. What the right sweep then
  factors differs from the unfolding of `T` by an orthonormal factor on the left, and the matrix of `Hc[i]` from its Tucker edge differs from that of `T` by
  orthonormal factors on both sides. That each rank equals the size in the recurrence holds for almost all cores, not for all; I did not prove it, and it held at every seed tried.
- **The two whole chains.** The left chain with `L[d-1]` is an orthonormal basis whose span holds the columns of `T` unfolded at the right leg, and likewise the
  right chain with `R[0]` at the left leg. `T` there is an isometry times the matrix of `Hc[d-1]`, and `L[d-1]` is an orthonormal basis for the range of that
  matrix. The centers do not see these two cores.
- **Singular bases.** With `Q` the singular basis at an edge and `M` the matrix of `T` there, `Q^T M M^T Q = diag(s^2)`.
- **One capped edge** gives the truncated SVD at that edge (Eckart-Young; the guidance page states it).

## What the older tests check and these do not

| Older test | Why not |
|---|---|
| ranks, down spaces and tensors equal to the ragged ones (`TestNonMinimalUniformFrame`, `TestPadSafeFrame`, `TestUt3OrthogonalRepresentations`) | the other layer; the ranks and tensors are compared with dense ones |
| `test_deterministic`; singular values equal bit by bit to those of `t3svd` | bits; the singular values are compared with those of the dense tensor |
| `x` and `2x` have one frame; `x` and `-x` differ in the sign of the end cores; closed chains are `x / norm(x)` | a gauge; what the end cores mean is tested as their span |
| single precision, and compiling with jax (`test_norms_whose_square_is_not_representable`) | not a subject here. Norms of 1e-160 and 1e160 in double precision are tested |
| copy, repr, conversion to jax, `is_consistent`, `allclose`, squashing the legs of a point, ranks of a frame | other families |
| `test_point_from_centers.py` beyond `ufv_point_cores`: retraction, lift, factors, residual | other families. That `ufv_point_cores` does not read `L[d-1]` follows from its definition on random cores |

Added after reading them: cores that have not the rank of their size under the T3-SVD, tied factors included; the very small and very large norms; the span of the end cores.

## The fault script

One fault is not seen: `ignore:already_left_orthogonal` on the backend. It is another right answer: the option says what the caller knows about `x`, and a function that
swept anyway would return another orthonormal frame at the same point. No allowed change turns a test red.
By hand, on the frontend file: `L[d-1]` or `R[0]` with its slots in another order, the real slots of the left leg moved to the front, one `Vc` with its sign turned, and
the gaps not closed before the skipped sweep. Each was seen.

```
target: t3toolbox.uniform.tangent_vectors.orthogonal_representations
tests:  tests/uniform/test_base_point.py
  unchanged                            green    4.5 s
  forget:masks                         red      6.2 s   wanted red    seen
  ignore:already_left_orthogonal       red      4.5 s   wanted red    seen
  force:already_left_orthogonal=True   red      5.0 s   wanted red    seen
  nudge                                green    3.8 s   wanted green  ok
  junk                                 green    3.5 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_vectors.t3svd_orthogonal_representations
tests:  tests/uniform/test_base_point.py
  unchanged                            green    4.2 s
  forget:masks                         red      5.2 s   wanted red    seen
  nudge                                green    3.7 s   wanted green  ok
  junk                                 green    3.5 s   wanted green  nothing to change
target: t3toolbox.uniform.tangent_vectors.base_point_to_ut3
tests:  tests/uniform/test_base_point.py
  unchanged                            green    4.0 s
  forget:masks                         red      4.1 s   wanted red    seen
  nudge                                green    3.4 s   wanted green  ok
  junk                                 green    4.3 s   wanted green  ok
target: t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point
tests:  tests/uniform/test_base_point.py
  unchanged                            green    3.3 s
  forget:masks                         red      3.3 s   wanted red    seen
  nudge                                green    3.7 s   wanted green  ok
  junk                                 green    4.0 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations
tests:  tests/uniform/test_backend_base_point.py
  unchanged                            green    3.1 s
  forget:masks                         red     11.9 s   wanted red    seen
  ignore:already_left_orthogonal       green    3.5 s   wanted red    NOT SEEN (it changed an argument in 3 calls)
  force:already_left_orthogonal=True   red      3.9 s   wanted red    seen
  nudge                                green    3.6 s   wanted green  ok
  junk                                 green    3.4 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ufv_operations.ufv_point_cores
tests:  tests/uniform/test_backend_base_point.py
  unchanged                            green    4.0 s
  nudge                                green    3.4 s   wanted green  ok
  junk                                 green    3.7 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ufv_masking.ufv_point_cores_masks
tests:  tests/uniform/test_backend_base_point.py
  unchanged                            green    4.1 s
  forget:masks                         red      5.5 s   wanted red    seen
  nudge                                green    3.1 s   wanted green  nothing to change
  junk                                 green    3.2 s   wanted green  nothing to change
```

## The guidance page and the reference module

Neither was in the way. An orthonormality check for a frame's four cores and the "each center gives the tensor" check are written in both files; if a later family
needs them too, they could go beside `assert_orthogonal`.

## After the check (`base_point_check.md`)

The checker's 44 planted copies of the package were run again: each is now seen by at least one of the two files, the five of which no test had seen among them.

**Changed**

| Item | Change |
|---|---|
| f38, r02 | `test_one_edge_capped` has a cap for each stack element as well, and compares the singular values returned at the capped edge |
| f36, T1 | `TestBasePoint` has two inputs in place of all those of `orthogonal_representations`; one of them is left-orthogonal already |
| r01, I1 | the check of left-orthogonality is tried on each core in each stack element, and the free last core is a line of its own |
| r03, I3 | the very small and very large norms also with legs of rank one |
| f22 | `base_point_to_ut3` with `rL = rR` |
| C2 | the comparison of the frame's cores with those of `x` is gone: a gauge that nothing promises. That the T3-SVD's point is in the singular bases is tested by its definition |
| I2 | the comment on the ranks is corrected, and a leg wider than the rest can fill has a case of its own |
| S | `assume_orthogonal` is two tests, the result and the refusal |
| H1 | `assert_exact` says its claim once for a mode and once for a bond, without the slice through two masks and without `of_group` |
| H2 | `with_zero_slots` is replaced by cores of ones, one line |

**Not taken**

| Item | Why |
|---|---|
| f08, a rank of zero on the frontend | the ranks are computed in the backend function, whose tests see it |
| refusal of misfitting masks by `t3svd_orthogonal_representations` and `MANIFOLD.base_point` | they hand the masks on to `t3svd` and `orthogonal_representations`, whose refusals are tested |
| C1, the span of the end cores | kept, since a docstring of the backend says how they are made; finding 4 asks for the sentence |
| S on the other tests | each is one object with its parts: a T3 and its masks, the bases and the singular values, one precondition from its sides |
| B3, the argument for the ranks in the docstring | it stands in this report, "Results that stand only in the tests" |
| T2, two helpers in both files | they would have to go to the reference module, which is not mine to change; I would put them there |
