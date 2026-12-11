# Design specification: frame, base point, coordinates, tangent, cotangent, geometry

_Revision 4, 2026-12-11: the design as decided, written out in one piece. Nothing here is built. The plan and the
build order are in `PLAN.html`. How each decision was reached, with the checks behind it, is in
`../design_point_frame_tangent.md`; six reports that applied an earlier revision to the code member by member are in
`lanes/`. **(D)** marks a decision of the maintainer's, **(O)** a call of the orchestrating session's that he has not
ruled on._

## 1. The mathematics

- `E`: the dense tensors. The sampling map `S: E → Y*` is linear. The data metric is `M: Y* → Y`.
- A **point** `x` is a tensor of fixed ranks, written as a T3 with cores `(B, G)`.
- A **frame** at `x` is, for each internal edge of the network, a pair of cores, one on each side; in an orthonormal
  frame each is an isometry towards the hole. It fixes a linear map `Φ_F` from **coordinates** onto the tangent space
  `T_x ⊂ E`: a coordinate array sits in a slot (a hole), and its term is the frame's network with that hole filled.
- Coordinates are redundant: `Φ_F` has a kernel `N`, the gauge directions. The **gauge conditions** pick the gauged
  subspace `G`, a complement of `N` in which the `2d` slot terms are mutually orthogonal. On `G`, at an orthonormal
  frame, the coordinate dot is the inner product of tensors. `G` is not the orthogonal complement of `N`.
- Two projections of coordinate arrays onto `G`: `Π`, orthogonal (kernel `G⊥`), and `P`, oblique (kernel `N`).
- A **tangent vector** is a frame with coordinates. Any array is the coordinates of a vector; two arrays give the same
  vector when they differ by a gauge direction. `P` is well defined on vectors and is the identity map on them.
- A **cotangent vector** is a frame with coordinates `γ`, read as the functional `v ↦ γ · (the gauged coordinates
  of v)` **(D)**. Any array is the coordinates of a covector; two arrays give the same covector when they differ by
  something orthogonal to `G`. `Π` is well defined on covectors and is the **Riesz map** `T* → T`.
- The **centers** of `x` at a frame are the `2d` arrays each of which, alone in its slot, is a coordinate vector of
  `x`. All `2d` at once give `2d·x`. Exactly one, the last TT center, is gauged.
- A **geometry** is three choices: how a frame is put at a point, the metric (inner product, norm, Riesz map), and
  the retraction. The manifold of T3s with tied Tucker factors (**sharing**) is a different manifold: its tangent
  space at `x` is the subspace `{V_i = S_iᵀ Ḋ_g, one Ḋ_g per group}`, `S_iᵀ = ⟨U_i, Hc_i⟩`, which depends on the
  point and not only on the frame.
- The **corewise** geometry is the flat geometry of the core space: points are cores, vectors are core-shaped arrays
  with no frame and no base point, the metric is Euclidean, the Riesz map the identity, the retraction addition.

## 2. The nouns and their data (ragged layer)

Sizes. `d` sites `0 … d−1`; mode sizes `N[i]`; Tucker edge `i` has sizes `nD[i]` (`D` basis) and `nU[i]` (`U`
basis). **Ranks are indexed by site (D):** `left_ranks[i]` is the size of the left leg of the hole at site `i`, and
`right_ranks[i]` of its right leg. Both tuples have length `d`. Internal edge `e` (`e = 0 … d−2`, between sites `e`
and `e + 1`) has size `left_ranks[e+1]` in the `L` basis and `right_ranks[e]` in the `R` basis.

| Noun | Class | Data | Shapes (after the stack) |
|---|---|---|---|
| frame | `T3Frame` | `(D, U, L, R)` | `D[i]: (nD[i], N[i])` and `U[i]: (left_ranks[i], nU[i], right_ranks[i])`, `i = 0…d−1`. `L[e]: (left_ranks[e], nD[e], left_ranks[e+1])`, `e = 0…d−2`: the left core at site `e`. `R[e]: (right_ranks[e], nD[e+1], right_ranks[e+1])`, `e = 0…d−2`: the right core at site `e + 1`. Stack `C`. **(D)** |
| centers | none: plain arrays **(D)** | `(Vc, Hc)` | `Vc[i]: (nU[i], N[i])`; `Hc[i]: (left_ranks[i], nD[i], right_ranks[i])`. Stack `C`. |
| base point | `T3BasePoint` **(D, a lean)** | `(frame, centers)` | the point with its frame |
| coordinates | none: plain arrays **(D)** | `(V, H)` | as the centers; leading axes `K + C` |
| tangent | `T3Tangent` | `(frame, coordinates)` | a vector |
| cotangent | `T3Cotangent` **(D)** | `(frame, coordinates)` | a covector |
| corewise vector, covector | `T3CorewiseTangent`, `T3CorewiseCotangent` **(D, a lean)** | `(dB, dG)` | core-shaped; no frame, no base point |
| geometry | `ManifoldGeometry`, `SharedManifoldGeometry`, `CorewiseGeometry` | section 3.5 | each serves both layers **(D)** |

Rules:

- A frame holds no part of the point **(D)**. The left and right stores hold `d − 1` cores, paired by edge: `L[e]` is
  just left of edge `e`, `R[e]` just right of it. Against today's frame, the old `L[d−1]` and `R[0]` (which were
  `Hc[d−1]` and `Hc[0]`, bitwise) are gone, and the new `R[e]` is the old `R[e+1]`.
- **The boundary (D).** `left_ranks[0]` and `right_ranks[d−1]` are the two boundary legs. They may have any size; as
  in a T3, the network closes them with ones vectors. Operations that use the metric or the gauge need boundary size
  1 and say so (section 3.7). No rule on the data.
- A frame need not be orthonormal to be constructed. A tangent's or a cotangent's coordinates may be any arrays
  **(D)**. Preconditions belong to functions.
- `.data` is plain arrays in the backend's order: `T3Frame.data = (D, U, L, R)`; `T3BasePoint.data = (frame.data,
  (Vc, Hc))`; `T3Tangent.data = T3Cotangent.data = (frame.data, (V, H))`.
- A tangent does not carry its base point **(D)**. Coordinates combine when their frames are equal: the guard of
  today (`safety.frames_equal_or_skip`, identity first), plus a structural comparison that runs in every mode.
- `C` is the frame's stack; `K` is what precedes it on the coordinates. The `K` stack stays **(O)**.
- `d = 1` is supported: the left and right stores are empty, and each rank tuple has one entry. Leg sizes are read
  off `U`, which has both legs at every site.

## 3. Where each operation lives

Principle **(D)**: what the data determines belongs on the data; what is a choice of structure belongs to the
geometry. A function asks for no more than its mathematics needs **(D)**.

### 3.1 `T3Frame`

| Member | Note |
|---|---|
| `d`, `shape`, `down_ranks`, `up_ranks`, `left_ranks`, `right_ranks`, `stack_shape`, `structure`, `coordinate_shapes`, `size`, `data_size` | `coordinate_shapes` is today's `variation_shapes` |
| `data`, `to_jax`, `to_numpy`, `copy`, `contains_jax`, `__repr__`, `validate`, `save`, `load` | |
| `orthogonality_residual`, `is_orthogonal` | every core of every store, as the network sees it: the boundary legs closed with ones. Right at any boundary size **(D)** |
| `minimal_ranks`, `has_minimal_ranks`, `has_numerically_minimal_ranks`, `tangent_space_dimension` | a frame determines its tangent space |
| `stack`, `unstack`, `reverse` | |
| `squash_tails()` | the same frame with boundary legs of size 1: the end cores summed over their boundary leg |
| `allclose(other)` | the same cores **(D)**. Today it asks "the same point in any gauge", which becomes `x.to_t3().allclose(y.to_t3())` on base points |
| `probe_transpose(ww, c)`, `apply_transpose(ww, c)`, `entries_transpose(index, c)` → `T3Cotangent` | `Jᵀ: Y → T*`. Their coordinates annihilate the gauge directions. Today on `T3Tangent`, returning a `T3Tangent` |
| `random_orthogonal(…)`, `random_orthogonal_like(frame)` | a random orthonormal frame |

### 3.2 `T3BasePoint`

| Member | Note |
|---|---|
| `frame`, `centers`, `tucker_centers`, `tt_centers`, `d`, `shape`, `stack_shape`, `data`, housekeeping | |
| `to_t3()` → `TuckerTensorTrain` | Tucker cores `D`; TT cores `L[0], …, L[d−2], Hc[d−1]`: the point in left-canonical form |
| `as_tangent()` → `T3Tangent` | the point as a vector of its own tangent space: zero except `Hc[d−1]` in the last TT slot, which is gauged **(O)** |
| `consistency_residual()`, `is_consistent()` | how far the `2d` centers are from being coordinate vectors of one point: `2d − 1` differences against `to_t3()` |
| `stack`, `unstack`, `reverse`, `squash_tails()`, `allclose` | `allclose`: frames and centers |
| `padded(…)` | today `T3Frame.padded`; the centers are zero-padded |

Made by `t3_orthogonal_representations(x)`, `t3svd_orthogonal_representations(x)` (with the singular values),
`geometry.base_point(x)`, and the padded and aligned constructors. These return boundary size 1: squashing is the
first step of the orthogonalizing sweep.

### 3.3 `T3Tangent`

| Member | Note |
|---|---|
| `frame`, `coordinates`, `tucker_coordinates`, `tt_coordinates`, `d`, `shape`, `stack_shape` (`K + C`), `frame_stack_shape`, `tangent_stack_shape`, `data`, housekeeping | |
| `+`, `−`, scalar `*`, `/`, unary `−`, `normalized()` | same frame |
| `to_t3()`, `to_dense()` | no `include_shift`: the shifted tensor is `(x.as_tangent() + v).to_t3()` |
| `gauged()` | the same vector in gauged coordinates (the oblique projection `P`); today `MANIFOLD.project_oblique` **(D)** |
| `gauge_residual()`, `is_gauged()` | no recorded scale |
| `squash_tails()` | the same vector at the squashed frame: the end coordinates summed over their boundary leg |
| `coordinate_dot(other)`, `coordinate_norm()` | bare; today `corewise_inner`, `corewise_norm` |
| `allclose(other)` | compares the vectors: gauges both **(D)** |
| `probe(ww)`, `apply(ww)`, `entries(index)` | `J: T → Y*` |
| `zeros`, `unit`, `zeros_like`, `from_vector`, `to_vector` | today partly on `T3Variations`; argument orders as today |
| `stack_tangents`, `unstack_tangents`, `stack_frame`, `unstack_frame`, `sum_tangents`, `reverse`, `save`, `load`, `align_padded` | as today |

### 3.4 `T3Cotangent`

The same data members, arithmetic, constructors, stacking (under the same names **(O)**) and persistence. In place of
the vector members:

| Member | Note |
|---|---|
| `pair(v: T3Tangent)` | the covector applied to the vector: gauges `v`, then the coordinate dot **(D)**. Same frame |
| `coordinate_dot(v)` | the bare dot. Equal to `pair` when `v` is gauged or the covector came from a transpose |
| `allclose(other)` | compares the covectors, through their Riesz images **(O)** |
| `squash_tails()` | averages over the boundary leg where a vector's sums, so that the pairing is kept |

No `to_t3`, `to_dense`, `gauged`.

### 3.5 The geometries

A geometry gets a class of its own when its functions need different inputs **(D, a lean)**. On the unshared
manifold a frame determines the tangent space; on the shared one the point does. Tied corewise vectors form a
subspace that does not depend on the point, so there one class with an optional `sharing` field serves **(O)**.

| Class | Instances | Field |
|---|---|---|
| `ManifoldGeometry` | `MANIFOLD` | none |
| `SharedManifoldGeometry` | `shared(MANIFOLD, sharing)` | `sharing`, the partition of the modes into groups |
| `CorewiseGeometry` | `COREWISE`, `shared(COREWISE, sharing)` | `sharing`, default none |

The nouns are common to both manifold geometries: a tied tangent vector is an ordinary `T3Tangent` in a subspace, and
tiedness is a numerical property like gaugedness, checked where a function needs it.

| Member | `MANIFOLD` | `shared(MANIFOLD, s)` | `COREWISE` |
|---|---|---|---|
| `base_point(x)` | `TuckerTensorTrain` → `T3BasePoint` | the same, after tying `x` | → the same `TuckerTensorTrain` (tied when shared) |
| `riesz` | `riesz(g: T3Cotangent)` → `T3Tangent` | `riesz(x, g)` → tied `T3Tangent` | `riesz(g: T3CorewiseCotangent)` → `T3CorewiseTangent` (identity; group mean when shared) |
| `inner(u, v)`, `norm(v)` | gauges, then the coordinate dot; no precondition on the gauge **(D)** | the same | the coordinate dot |
| `retract(x, v)` | `T3BasePoint`, `T3Tangent` → `TuckerTensorTrain` | the same; gauges `v` first | `TuckerTensorTrain`, `T3CorewiseTangent` → `TuckerTensorTrain` |
| `project_ambient` | `(frame, z)` → `T3Tangent` | `(x, z)` | none |
| `transport` | `(v, frame)` → `T3Tangent` | `(v, x_new)` | none |
| `randn` | `(frame, K, entrywise=False)` | `(x, K)`: the tied standard Gaussian | `(x, K)`: Gaussian core-shaped arrays |
| `project_tied(x, v)` **(D, a lean)** | | `T3Tangent` → the nearest tied `T3Tangent`: the orthogonal projection `T → T_tied` | |
| `shared_frame_data(x)`, the `shared_data=` keyword | | the companion and its group spectrum, as today | |

The shared functions take the base point **(D, a lean)**, with the companion as an optional precomputed argument.
`retract`, and the shared `riesz`, `project_ambient` and `transport`, check that the vector's frame is the point's.

**`randn` (D).** `MANIFOLD.randn(frame, K)` is the standard Gaussian on the tangent space. Entrywise N(0, 1)
coordinates at a frame are the standard Gaussian covector, and the default draw is its Riesz image. `entrywise=True`
returns the same arrays read as a tangent: not gauged, and not the standard Gaussian once gauged (the option's name
**(O)**). The random constructors are five: a random point (`TuckerTensorTrain.randn`), a random frame
(`T3Frame.random_orthogonal`, `_like`), and `randn` on each geometry.

**What the orthogonal projection `Π` is, by type (D).** One array operation, several typed roles; the frontend offers
each only where it is sound.

| Typed operation | Domain → range | Array operation | Home |
|---|---|---|---|
| Riesz map | `T* → T` | `Π` on a covector's coordinates | `riesz` |
| ambient projection | `E → T` | restrict to a covector, then `Π` | `project_ambient` |
| standard normal tangent | `→ T` | `Π` of white noise | `randn` |
| the same vector, gauged | `T → T`, the identity | `P`, not `Π` | `T3Tangent.gauged()` |
| nearest tied vector | `T → T_tied` | gauge, then the tied least-squares pass | `project_tied` |
| "project a tangent" with `Π` | `T → T` | `Π` on a vector's coordinates | not offered: another vector unless already gauged |
| nearest gauged coordinates | arrays → arrays | `Π` | backend `tv_orthogonal_gauge_projection` |

`project_tied` needs no new algorithm: on gauged coordinates it is the existing `sharing.fv_share_tucker_variations`
(one clipped least-squares solve per group against the companion's SVD), recorded in its docstring as verified
against the dense orthogonal projection onto the tied tangent space.

**One layer per call (D).** Each geometry serves ragged and uniform data: it is the same mathematical operation on
the represented tensors. Every argument of one call is of one layer and the result is of that layer. A mixed call
raises in every mode, with a message that names the conversion. No promotion. Each method states the rule with an
overload pair, and a test exercises the refusal, since nothing checks the stubs:

    @typ.overload
    def retract(self, x: T3BasePoint,  v: T3Tangent)  -> TuckerTensorTrain: ...
    @typ.overload
    def retract(self, x: UT3BasePoint, v: UT3Tangent) -> UniformTuckerTensorTrain: ...

`inner` takes two tangents; a tangent against an ambient tensor is `inner(v, project_ambient(frame, Z))`. Two
arguments exist on one layer only (`zero_padding=` on the uniform `randn`, `method=` on the ragged
`project_ambient`); passing one on the other layer raises **(O)**.

### 3.6 Corewise classes and the tensor class

`T3CorewiseTangent`, `T3CorewiseCotangent`: arrays `(dB, dG)` with leading axes; elementwise arithmetic;
`coordinate_dot`, `coordinate_norm` (vector), `pair` (covector); `allclose`; `zeros`, `to_vector`, `from_vector`;
stack and unstack on the leading axis; `data`. As with tangents, `C` is read at the pairing with a point.

`TuckerTensorTrain`: the nine corewise sampling methods take a `T3CorewiseTangent` and return a
`T3CorewiseCotangent` where they take and return raw tuples today. New: `x.pushforward(v)` → `TuckerTensorTrain`, the
sum of the `2d` one-core-switched T3s **(D, a lean, for the name)**. It works at any boundary ranks.

No `(B, G, G, G)` frame in the library's own paths **(D)**. `t3_corewise_frame` stays a backend function returning
`(B, G, G[:d−1], G[1:])`: a frame that is not orthonormal, with the point's tails as its boundary legs.

### 3.7 What needs boundary size 1 (D)

A structural precondition: it raises in every mode, and the message names `squash_tails()`. The table is by
reasoning from the session's checks (with tails the coordinate dot is not the inner product, and the gauge no longer
picks one representative); each entry is confirmed by a dense test in the first slice.

| Works at any boundary size | Needs boundary size 1 |
|---|---|
| `+`, `−`, scaling; `to_t3`, `to_dense`; `retract`; `probe`, `apply`, `entries` and their transposes; `coordinate_dot`; stacking, `reverse`, persistence; `squash_tails`; `orthogonality_residual`, `is_orthogonal` | `inner`, `norm`, `riesz`, `project_ambient`, `transport` (at the new frame), `randn`, `project_tied`; `pair`; `gauged`, `gauge_residual`, `is_gauged`; `allclose` on tangents and cotangents; the lift and the curvature |

Confirmed by the anchor tests of slice 1 (`tests/test_anchor_tangent_geometry.py`), on today's library, both layers,
`d = 1, 2, 4`. On a tailed frame: `to_dense`, `to_t3`, the retraction and the sampling maps with their transposes are
dense-correct on the ragged layer; `inner` and the lift are wrong; the oblique projection still keeps the tensor but
its result is not gauged; the orthogonal projection is still idempotent but its result is not gauged. In the uniform
layer the shifted tangent, the retraction and the orthogonal representation are wrong on a tailed frame: these are
the wrong answers recorded in the README, to be fixed, not properties of tails. A frame from
`squash_tails=False` is orthonormal core by core and not as the network sees it; slice 4 builds its tailed frames
another way.

## 4. The backend

Plain data. `fv_*` on a frame, or a frame and centers; `tv_*` on a frame and coordinates.

| Change | Where |
|---|---|
| `t3_orthogonal_representations(x)` returns `((D, U, L[:d−1], R[1:]), (Vc, Hc))`, with boundary size 1 | `squash_tails=` goes (an orthonormal frame cannot keep a tail); `already_left_orthogonal=True` requires boundary rank 1 (structural) |
| The point is passed as centers | `tv_retract(frame, centers, variations)`; `fv_center_factors`, `fv_lift_factors`; `fv_shared_frame_data`; the centers residual (`Hc` required, `Vc` optional) |
| Center and lift factors are local contractions | `S_iᵀ = ⟨U_i, Hc_i⟩`, `T_e = ⟨L_e, Hc_e⟩`: no zipper |
| New: the point's cores from `(frame, centers)` | one function per layer; used by `T3BasePoint.to_t3`, the retraction, the engine, the regularizer, the curvature |
| `tv_to_t3` has no `include_shift`; `tv_gauge_residual` no `scale=` | |
| `fv_frame_consistency_residual` goes | it was the `Hc[0]` term of the centers residual |
| `fv_base_point_tangent(frame)` → `fv_point_coordinates(centers)` | |
| The padded centers become public functions | today private in `backend/optimization` |
| Rank arithmetic by site | `compute_orthogonal_representation_ranks` returns `left_ranks`, `right_ranks` of length `d` |
| Squash functions for frames, centers and coordinates (vector and covector) | new |
| Uniform: coordinates are bare `(V_sc, H_sc)`; masks come from the frame | about 20 `utv_*` / `ufv_*` signatures |

Backend geometry classes stay four (manifold and corewise, ragged and uniform), since the optimizer's state is raw
arrays. Members: `base_point(x)` → `(frame, centers)` (today `frame`); `riesz(frame, coordinates, aux)` (today
`project`); `inner`; `retract(frame, centers, coordinates, aux)`; `precompute(frame, centers)`;
`point_tangent(frame, centers)`; `point_cores(frame, centers)` (new; replaces `base_point(frame)`); `point_data`,
`stack_shape`, `point_norm_sq` (stay); the exact-Hessian members (the curvature data stores the point's cores); the
rank-continuation members (return `(frame, centers, …)`).

**The local model states the Newton system and needs no metric (D).** With `J: T → Y*`, `M: Y* → Y` and
`Jᵀ: Y → T*`:

    H p = −g,    H = Jᵀ M J : T → T*  (symmetric),    g = Jᵀ M r ∈ T*

`gradient` returns the covector `g`; `hessian(p)` takes a vector and returns the covector `H p`; the exact mode's
operator has the same type. The model applies no projection: `J p` does not depend on the representative of `p`.
The solver is conjugate gradients with the geometry's Riesz map in the preconditioner slot:

    r = −g − H p   (covector);    z = riesz(r)   (vector);    α = ⟨r, z⟩ / ⟨H p, p⟩;    p ← z + β p

One Riesz map per iteration. It computes the iterates of today's vanilla CG on the sandwiched system
`Π H Π p = −Π g`, which is this system split-preconditioned by `Π = Q Qᵀ` (`Q` an orthonormal basis of the gauged
subspace) and lifted back to arrays; checked on a dense model to 7e-16 at every iterate
(`lanes/orch/check_cg_typing.py`). CG with no `Π` anywhere converges to the same tangent vector by another path: it
is CG in another metric. The other optimizers apply `riesz` to the gradient where they need a direction.

The regularizer's terms become covectors. With a cotangent's coordinates acting on gauged coordinates, the covector
`u ↦ λ⟨p, u⟩` of a gauged `p` has the coordinates `λ p`, so the lowering map is the identity on gauged arrays. The
regularizer is experimental and is otherwise handled with that item. A model on the shared manifold needs tied input,
which CG's own iterates are. Whether the exact-Hessian path needs gauged input is not yet checked.

A given start is a base point: `local_model(frame=, centers=)` requires both on a manifold geometry **(O)**.

## 5. The sampling engine

The engine contracts networks; nothing in it requires orthogonality.

**Environments are indexed by site, on a T3 and on a frame alike (D).** `mu[i]` is the left environment of site
`i`, `nu[i]` its right environment, and so for every chain variable of both graphs: `d` entries each, sizes
`left_ranks[i]` and `right_ranks[i]`. No variable means two things: the network differs between the kinds of call,
the definition does not. The full contraction of a chain is a site contraction and is never called `mu`.

**What each sweep reads.**

| Call | Left sweep | Right sweep | Site rows |
|---|---|---|---|
| a T3 with TT cores `G` | `G[0], …, G[d−2]` | `G[1], …, G[d−1]` | `G` at every site |
| a tangent at a frame | `L[0], …, L[d−2]` | `R[0], …, R[d−2]` | `U`, `D` and the coordinates at every site |
| the base point treated as a T3 | `L[0], …, L[d−2]`: the frame's own | `L[1], …, L[d−2], Hc[d−1]` | `L[0], …, L[d−2], Hc[d−1]` |

The last row is not a new store. The base point as a T3, `x.to_t3()`, has TT cores `G = (L[0], …, L[d−2], Hc[d−1])`,
and the engine slices it as it slices any T3. In the engine's tables the T3 graph is derived from the manifold graph
(the rows with an `L` or `D` basis in their name, renamed), so those rows of a manifold call are the T3 graph on the
base point. They serve the exact Hessian, whose curvature term differentiates the left-canonical parametrization
along raw core directions. Whether that query should become a T3 call of its own is left for later **(D)**.

**Definitions.** A sweep starts from the ones vector of its boundary leg, written `1`, on every kind of call.

| Variable | Definition | Sweep |
|---|---|---|
| `mu[i]` | `mu[0] = 1`; `mu[i+1] = mu[i] · L[i] · xi[i]` | over the `d − 1` left cores |
| `nu[i]` | `nu[d−1] = 1`; `nu[i−1] = R[i−1] · xi[i] · nu[i]` (the right core at site `i`) | over the `d − 1` right cores |
| `eta[i]` | `mu[i] · U[i] · nu[i]` | one per site; no offset |
| `nu_L[i]`: right environment of site `i` of the base point as a T3 | `nu_L[d−1] = 1`; `nu_L[i−1] = G[i] · xi[i] · nu_L[i]` | over `G[1], …, G[d−1]` |
| `eta_D[i]` | `mu[i] · G[i] · nu_L[i]` | one per site |
| `mu_tilde`, `nu_tilde`, `nu_L_tilde` | as the plain ones, with a source term at each step | the same stores |
| `mu_R_dot[i]`: left environment of site `i` holding one switched core | `mu_R_dot[0] = 0`; `mu_R_dot[1] = s[0]`; `mu_R_dot[i+1] = mu_R_dot[i] · R[i−1] · xi[i] + s[i]`, with `s[i] = mu[i] · (H[i] · xi[i] + U[i] · xi_U_dot[i])` | the first step has no core: site 0 has no right core |
| `nu_L_dot[i]` (frame form) | the mirror image | |
| `eta_D_dot[i]` (frame form) | a right-core term at sites `1 … d−1`, a left-core term at sites `0 … d−2`, and the slot's own term | the end sites have one term fewer |

**The point's value.** For the probe kind, `z[i] = eta[i] · Vc[i]`. For the apply and entries kinds,
`z = mu[d−1] · Hc[d−1] · xi[d−1]`: a center in its slot. Their `Jp` is the dot sweep's closing step at site
`d − 1`, which reads `R[d−2]`.

**What needs `centers`.** `centers=` replaces `Vc=`. `z`, `r`, `f`, `g` and the tilde rows of every kind, and every
row that treats the base point as a T3, need them; asking for one without centers raises with the chain. `mu`, `nu`,
`eta`, `Jp`, `JtJp` and the frame dot rows need the frame only.

Today `mu` and `nu` have `d + 1` entries indexed by bond; the entries that go are `mu` at bond `d` and `nu` at bond
0, each the whole point contracted through a carrier, and the dot sweeps multiply a carrier by zero.

**Order of work.** The graph table (rows, reads, definitions, starts) is written out for the maintainer before the
engine is changed: it is the declared language of an interpreter, and public variables change type. The dense
reference is rewritten to the same definitions. The zero point is a base point with zero centers.

## 6. The uniform layer

The same nouns: `UT3Frame`, `UT3BasePoint`, `UT3Tangent`, `UT3Cotangent`, `UT3CorewiseTangent`,
`UT3CorewiseCotangent`.

- `UT3Frame.data = (D_sc, U_sc, L_sc, R_sc, shape, masks)`; `L_sc`, `R_sc` have `d − 1` slices.
- The masks are indexed by site, as the ranks are: `left` and `right` have `d` rows, the masks of the left and right
  leg of each hole. The masks of the coordinates are `(down, up, left, right)` as stored, with no slicing.
- `L_sc[e]` is masked by `left[e]`, `down[e]`, `left[e + 1]`; `R_sc[e]` by `right[e]`, `down[e + 1]`,
  `right[e + 1]`.
- A boundary row (`left[0]`, `right[d − 1]`) may have any number of real slots. A function that needs boundary size
  1 checks the host mask for exactly one real slot, in every mode; code may not assume it is the first.
- Coordinates are bare supercores; `UT3VariationsMasks` goes. "Constant along `K`" then holds by construction.
- The uniform corewise classes carry `(shape, masks)` as a `UniformTuckerTensorTrain` does.
- `UT3Tangent`, `UT3Cotangent` gain `save`, `load`; `UT3BasePoint`, `UT3Cotangent` get the cross-layer converters.
- `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE` go: the geometries serve uniform data, one layer per call.

## 7. Modules (O)

| Module | Holds |
|---|---|
| `frame_variations_format.py` | `T3Frame`, `T3BasePoint`, `T3Tangent`, `T3Cotangent` |
| `uniform_frame_variations_format.py` | the uniform four |
| a new small module | the corewise vector classes, imported by the tensor modules |
| `manifold.py` | the three geometry classes, `MANIFOLD`, `COREWISE`, `shared`, `manifold_dim` |
| `uniform_manifold.py`, `shared_geometry.py` | go |

Module names are settled in the rename slice.

## 8. Names

| Concept | Name | Today |
|---|---|---|
| arrays in a frame's slots | coordinates **(D)** | variations |
| the tensor's input coordinates | `rescale_modes`, `unscale_modes` **(D)** | `rescale_coordinates`, `unscale_coordinates` |
| the point with its frame | `T3BasePoint`, `base_point(x)` | the frame with carriers; `frame(x)` |
| covector → vector | `riesz` | `project` |
| the same vector, gauged | `gauged()` | `project_oblique` |
| nearest tied vector | `project_tied` | part of the shared `project` |
| bare dot, norm | `coordinate_dot`, `coordinate_norm` | `corewise_inner`, `corewise_norm` |
| covector on vector | `pair` | (none) |
| boundary legs to size 1 | `squash_tails()` | `squash_tails` on a T3; an option of the orthogonal representations |
| the tensor of a corewise vector | `pushforward` | `tv_to_t3` at the corewise frame |

## 9. What leaves the public surface

| Leaves | Reason | Replacement |
|---|---|---|
| `T3Variations`, `UT3Variations`, `UT3VariationsMasks` | coordinates are plain arrays | the tangent and cotangent classes |
| `SharedGeometry`, `shared_manifold`, `shared_corewise`, `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE` | a geometry serves both layers; the shared wrapper becomes `SharedManifoldGeometry` and a field of `CorewiseGeometry` | `shared(MANIFOLD, s)`, `shared(COREWISE, s)`, `MANIFOLD`, `COREWISE` |
| `MANIFOLD.project`, `.project_oblique`, `.frame`, `T3Frame.from_t3` | retyped | `riesz`, `T3Tangent.gauged`, `base_point`, `t3_orthogonal_representations` |
| `T3Frame.to_t3`, `.to_dense`, `.orthogonalize`, `.consistency_residual`, `.is_consistent`, `.padded` | they concern the point | on `T3BasePoint` |
| `include_shift=`; `squash_tails=` on the orthogonal representations | the frame holds no point; an orthonormal frame cannot keep a tail | `(x.as_tangent() + v).to_t3()` |
| `corewise_equal` on these classes | bitwise | `allclose`; `np.array_equal` on `.data` |
| the recorded gauge scale | no gauge precondition | |
| the tangent's delegating copies of frame members; the three `randn_like` forms; `MANIFOLD.random_orthogonal` **(D)** | aliases | `v.frame.…`; `geom.randn(v.frame, v.tangent_stack_shape)`; `MANIFOLD.randn(T3Frame.random_orthogonal(…))` |
| `fv_to_t3`, `check_fv_pair`, `check_fw_pair`, `fv_absorb_weights` at the frontend | backend helpers | the backend functions |

The edge-weights classes (`T3FrameWeights`, `UT3FrameWeights`, `absorb_weights`, `weighted_inner`, `weighted_norm`)
are experimental by the maintainer's ruling. This design adapts them in place to plain coordinates; moving them is
their own item **(O)**.
