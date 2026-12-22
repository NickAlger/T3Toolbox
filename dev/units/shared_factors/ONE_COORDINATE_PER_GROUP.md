# One Tucker coordinate for each sharing group

**Agreed with the maintainer on 2026-12-22 as a piece of work of its own, later** ("Ok, please note this down for another piece of work later"). It came from his remark that "tied" should mean equal down cores **and equal Tucker
coordinates**, as in an implementation with one Tucker factor for each group.

**What it is, and is not.** Today's implementation is right at ordinary points: it optimizes over the correct tangent space (checked against the definition, below). This is a change of
coordinates for the same vectors, which makes the code simpler and "tied" readable. It is a repair at one kind of point only, where the stacked `M` below is singular, as after zero-padding:
`V = M Ddot` then loses directions that a free `Z` keeps.

**Today.** Tied T3s of fixed ranks form a submanifold. Moving the shared factor `D` by `Ddot` (gauged: `Ddot D^T = 0`) moves every mode `i` of the group. In a frame whose
up cores `U_i` are each orthonormal, that motion has the coordinates `V_i = S_i^T Ddot`, with `S_i` the center's factor (`Hc_i = U_i S_i^T`).
So the `V_i` of a tied tangent differ, and may differ in shape (`nU_i` rows). "Tied" cannot be read off the coordinates.

**The other frame.** Stack the `S_i^T` of the group's `k` modes, `M = Q diag(s) Y^T` (the thin SVD that `SharedFrameData` holds). Take the up cores
`U'_i = sqrt(k) U_i Q_i`, `Q_i` the block of `Q` at mode `i`. Then the same motion has the coordinates `Z = diag(s) Y^T Ddot / sqrt(k)` at **every** mode of the group. Measured
(`one_coordinate_per_group.py`; groups of 2 and 3 modes, `nU_i` equal and not):

| | Error |
|---|---|
| the tangent's dense tensor is the same | 1e-16 |
| the coordinate dot over all modes is still the Hilbert-Schmidt metric | 1e-16 |
| the projection onto the shared tangent space is the group mean of the coordinates, as on the corewise geometry | 3e-16 |
| the T3 of a tied tangent (doubled ranks) has tied factors (item 3) | exact |

**What changes.** The up cores are orthonormal together, `sum_i U'_i^T U'_i = k I`, and not one by one: "orthonormal frame" of a shared frame says that instead. An untied vector
cannot be handled isometrically in such a frame, so `MANIFOLD` and `shared(MANIFOLD, ...)` would use different frames for one point. The Tucker width is `min(sum nU_i, nD)`, one for the group.
The projection no longer divides by `s`. The retraction and the exact Hessian's lift still need `Ddot`, so `s` and `Y` stay with the point.

## Does a shared fit optimize on the right manifold? (2026-12-22, a question of the maintainer's)

**At ordinary points, yes.** `shared_manifold_from_the_definition.py` differentiates the tensor with respect to one shared factor and compares: dimension equal, projection and
Riemannian gradient 1e-13, retraction exact to first order (it stays on the manifold), exact Hessian agrees with a second difference. Projection and retraction pass in v2026.1.0 too.

**At the zero-padded start of a new rank level it lacks directions.** There `s` has zeros, so `V_i = S_i^T Ddot` cannot move along the new levels. Sizes (6,6,6,4), ranks 2 -> 3: the
geometry offers 81 directions of 84, the unshared one all its 102. The missing `N - n` for each new rank turn the new shared basis vector; without them the first step uses it as the frame's
completion chose it. In the frame above `Z` is free there, and the retraction can round the doubled T3 of the tangent, whose factors are tied, so it need not divide by `s` either
(this corrects the last sentence of "What changes" for the retraction; not built).

**What it costs, in a small prototype** (`shared_continuation_prototype.py`: dense Gauss-Newton, sizes (9,9,9,3), a target symmetric in three modes, ranks 1 to 4, 14 to 16 problems for each row;
geometric mean of the ratio new frame / today, tensor error at rank 4):

| Data | Newton steps a level | Ratio | Standard error, a factor of |
|---|---|---|---|
| 250 | 3 | 1.01 | 1.11 |
| 250 | 10 | 0.82 | 1.12 |
| 1000 | 3 | 0.98 | 1.07 |
| 1000 | 10 | 0.98 | 1.02 |

So a handicap at the start of each level, and no clear effect on the final error at this size. Not tested: mode sizes of 50 to 100, where the completion is a random direction among many.
