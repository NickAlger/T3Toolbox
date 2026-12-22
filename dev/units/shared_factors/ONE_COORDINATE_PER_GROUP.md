# One Tucker coordinate for each sharing group

An idea, 2026-12-22; put to the maintainer, not decided. It came from his remark that "tied" should mean equal down cores **and equal Tucker
coordinates**, as in an implementation with one Tucker factor for each group.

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
