# Design specification: frame, base point, coordinates, tangent, cotangent, geometry

_Revision 2, 2026-12-09. Written by the orchestrating session on the maintainer's delegation. Revision 1 was mapped
onto the code by six lanes (`lanes/M1 … M6`); this revision takes in what they found. Nothing here is built. **(D)**
marks a decision the maintainer made in the design session (`../design_point_frame_tangent.md`); **(O)** marks one of
the orchestrating session's, for his review; **(L)** marks one forced by a lane's finding, with the lane and gap
named. The plan and the decisions for the maintainer are in `PLAN.html`._

## 1. The mathematics

- `E`: the dense tensors. The sampling map `S: E → Y*` is linear.
- A **point** `x` is a tensor of fixed ranks, written as a T3 (cores `(B, G)`).
- A **frame** at `x` is, for each internal edge of the network, a pair of orthonormal cores, one on each side. It
  fixes a linear map `Φ_F` from **coordinates** onto the tangent space `T_x ⊂ E`: a coordinate array sits in a slot,
  and its term is the frame's network with that slot filled.
- Coordinates are redundant: `Φ_F` has a kernel (the gauge directions). The **gauge conditions** pick one
  representative, in which the `2d` slot terms are mutually orthogonal.
- A **tangent vector** is a frame with coordinates, read as an element of `T_x`. A **cotangent vector** is a frame with
  coordinates read as a linear functional on coordinates that vanishes on the gauge directions.
- The **centers** of `x` at a frame are the `2d` arrays each of which, alone in its slot, is a coordinate vector of
  `x`. All `2d` at once give `2d·x`. Exactly one, the last TT center, is gauged.
- A **geometry** is three choices: which coordinates (how a frame is put at a point), which metric (inner product,
  norm, Riesz map `T* → T`), which retraction. With **sharing** (tied Tucker factors) the manifold is a submanifold,
  and its tangent space at `x` is a subspace of coordinates that depends on the point, not only on the frame:
  `{V_i = S_iᵀ Ḋ_g, one Ḋ_g per group}` with `S_iᵀ = ⟨U_i, Hc_i⟩` **(L: M1.G1, M4.G1)**.
- The **corewise** geometry is the flat geometry of the core space: points are cores, vectors are core-shaped arrays
  with no frame and no base point, the metric is Euclidean, the Riesz map the identity, the retraction addition.

## 2. The nouns and their data (ragged layer)

Sizes. `d` sites `0 … d−1`; mode sizes `N[i]`; Tucker edge `i` has sizes `nD[i]` (`D` basis) and `nU[i]` (`U`
basis). Bonds are numbered `0 … d` as everywhere in the library; bond `b` has sizes `rL[b]` and `rR[b]`. **The
boundary bonds have size 1 (D):** `rL[0] = rR[0] = rL[d] = rR[d] = 1`. Internal edge `e = 0 … d−2` is bond `e + 1`.

| Noun | Class | Data | Shapes (after the stack) |
|---|---|---|---|
| frame | `T3Frame` | `(D, U, L, R)` | `D[i]: (nD[i], N[i])` and `U[i]: (rL[i], nU[i], rR[i+1])`, `i = 0…d−1`. **`L[e]: (rL[e], nD[e], rL[e+1])`, `e = 0…d−2`: the left core at site `e` (D). `R[e]: (rR[e+1], nD[e+1], rR[e+2])`, `e = 0…d−2`: the right core at site `e + 1` (D).** Stack `C`. |
| centers | none: plain arrays **(D)** | `(Vc, Hc)` | `Vc[i]: (nU[i], N[i])`; `Hc[i]: (rL[i], nD[i], rR[i+1])`. Stack `C`. |
| base point | `T3BasePoint` **(O: name)** | `(frame, centers)` | the point with its frame |
| coordinates | none: plain arrays **(D)** | `(V, H)` | as the centers; leading axes `K + C` |
| tangent | `T3Tangent` | `(frame, coordinates)` | a vector |
| cotangent | `T3Cotangent` **(D)** | `(frame, coordinates)` | a covector |
| corewise vector, covector | `T3CorewiseTangent`, `T3CorewiseCotangent` **(O: names; D-weak: classes)** | `(dB, dG)` | core-shaped; no frame, no base point |
| geometry | `ManifoldGeometry`, `CorewiseGeometry`; `MANIFOLD`, `COREWISE` | field `sharing` | one per geometry, serving both layers **(D, 2026-12-09)** |

Compared with today, only one index moves: **the new `R[e]` is the old `R[e+1]`**, and the old `L[d−1]`, `R[0]`
(which were `Hc[d−1]`, `Hc[0]`, bitwise: M3) are gone from the frame. The rank tuples `left_ranks`, `right_ranks`
stay bond-indexed, length `d + 1`, with 1 at both ends **(L: M1.G14, M4.G11)**, so every shape formula above is
today's.

Rules:

- A frame holds no part of the point **(D)**. It need not be orthonormal to be constructed.
- `.data` is plain arrays in the backend's order: `T3Frame.data = (D, U, L, R)`; `T3BasePoint.data = (frame.data,
  (Vc, Hc))`; `T3Tangent.data = T3Cotangent.data = (frame.data, (V, H))`.
- A tangent does not carry its base point **(D)**. Coordinates combine when their frames are equal: the same guard as
  today (`safety.frames_equal_or_skip`, identity first), plus a structural comparison that runs in every mode.
- A tangent's coordinates need not be gauged, and no frontend operation requires it **(D)**.
- The `K` stack stays **(O)**.
- `d = 1` is supported: the left and right stores are empty. Bond sizes are read off `U`, which has both legs at every
  site **(L: M1.G15, M3.G1, M3.G8)**.

## 3. Where each operation lives

Principle **(D)**: what the data determines belongs on the data; what is a choice of structure belongs to the
geometry. A geometry method takes the base point where the answer depends on the point **(L)**.

### 3.1 `T3Frame`

| Member | Note |
|---|---|
| `d`, `shape`, `down_ranks`, `up_ranks`, `left_ranks`, `right_ranks`, `stack_shape`, `structure`, `coordinate_shapes`, `size`, `data_size` | `coordinate_shapes` is today's `variation_shapes` |
| `data`, `to_jax`, `to_numpy`, `copy`, `contains_jax`, `__repr__`, `validate`, `save`, `load` | `validate` adds: boundary legs of size 1 |
| `orthogonality_residual`, `is_orthogonal` | every core of every store |
| `minimal_ranks`, `has_minimal_ranks`, `tangent_space_dimension` | a frame determines its tangent space **(L: M2.G6)** |
| `stack`, `unstack`, `reverse` | reverse: new `L[e]` is the old `R[d−2−e]` reversed, and conversely |
| `allclose(other)` | the same cores. **Changes meaning**: today it asks "the same point in any gauge", which becomes `x.to_t3().allclose(y.to_t3())` |
| `probe_transpose(ww, c)`, `apply_transpose(ww, c)`, `entries_transpose(index, c)` → `T3Cotangent` | `Jᵀ: Y → T*`. Today static-style on `T3Tangent`, returning a `T3Tangent` |

### 3.2 `T3BasePoint`

| Member | Note |
|---|---|
| `frame`, `centers`, `tucker_centers`, `tt_centers`, `d`, `shape`, `stack_shape`, `data`, housekeeping | |
| `to_t3()` → `TuckerTensorTrain` | Tucker cores `D`; TT cores `L[0], …, L[d−2], Hc[d−1]` |
| `as_tangent()` → `T3Tangent` | the point as a vector of its own tangent space, gauged: zero except `Hc[d−1]` in the last TT slot **(O)** |
| `consistency_residual()`, `is_consistent()` | how far the `2d` centers are from being coordinate vectors of one point: `2d − 1` differences against `to_t3()` |
| `stack`, `unstack`, `reverse`, `allclose` | `allclose`: frames and centers |
| `padded(…)` | today `T3Frame.padded`; centers zero-padded |

Made by `t3_orthogonal_representations(x)`, `t3svd_orthogonal_representations(x)` (with the singular values),
`geometry.base_point(x)`, and the padded and aligned constructors.

### 3.3 `T3Tangent`

| Member | Note |
|---|---|
| `frame`, `coordinates`, `tucker_coordinates`, `tt_coordinates`, `d`, `shape`, `stack_shape` (`K + C`), `frame_stack_shape`, `tangent_stack_shape`, `data`, housekeeping | |
| `+`, `−`, scalar `*`, `/`, unary `−`, `normalized()` | same frame |
| `to_t3()`, `to_dense()` | no `include_shift`: the shifted tensor is `(x.as_tangent() + v).to_t3()` |
| `gauged()` | the same vector in gauged coordinates; today `MANIFOLD.project_oblique` **(D: here; O: name)** |
| `gauge_residual()`, `is_gauged()` | no recorded scale |
| `coordinate_dot(other)`, `coordinate_norm()` | bare; today `corewise_inner`, `corewise_norm` |
| `allclose(other)` | compares the vectors **(D)** |
| `probe(ww)`, `apply(ww)`, `entries(index)` | `J: T → Y*` |
| `zeros`, `unit`, `randn` (standard normal coordinates, not gauged), `from_vector`, `to_vector` | today on `T3Variations`; argument orders as today |
| `stack_tangents`, `unstack_tangents`, `stack_frame`, `unstack_frame`, `sum_tangents`, `reverse`, `save`, `load`, `align_padded` | as today |

### 3.4 `T3Cotangent`

The same data members, arithmetic, constructors, stacking (under the same names) and persistence. In place of the
vector members: `pair(v: T3Tangent)` (the coordinate dot; same frame; no gauge needed) and `allclose` on coordinates.
No `to_t3`, `to_dense`, `gauged`.

### 3.5 The geometries

Frozen dataclasses with one field, `sharing` (the canonical partition of the modes; default none). `shared(geometry,
sharing)` sets it and refuses an already shared geometry. Each method reads the layer from its arguments, unpacks,
calls one backend function and wraps.

| Member | `MANIFOLD` | `COREWISE` |
|---|---|---|
| `base_point(x)` | `TuckerTensorTrain` → `T3BasePoint`; ties `x` first when shared | → the same `TuckerTensorTrain`, tied when shared |
| `riesz(x, g)` | `T3BasePoint`, `T3Cotangent` → `T3Tangent` | `TuckerTensorTrain`, `T3CorewiseCotangent` → `T3CorewiseTangent` (identity; group mean when shared) |
| `inner(u, v)`, `norm(v)` | gauges, then the coordinate dot | the coordinate dot |
| `retract(x, v)` | `T3BasePoint`, `T3Tangent` → `TuckerTensorTrain`; shared: gauges `v` first | `TuckerTensorTrain`, `T3CorewiseTangent` → `TuckerTensorTrain` |
| `project_ambient(x, z)` | a T3 or dense array → `T3Tangent` | none |
| `transport(v, x_new)` | → `T3Tangent` at `x_new` | none |
| `randn(x, K)` | a Gaussian tangent in the metric | Gaussian core-shaped arrays |
| `shared_frame_data(x)` and the `shared_data=` keyword | the companion and its group spectrum, as today | |

`riesz`, `retract`, `project_ambient`, `transport` check that the vector's frame is the point's.

**One layer per call (D, 2026-12-09).** `MANIFOLD` and `COREWISE` serve ragged and uniform data: it is the same
mathematical operation on the represented tensors. Every argument of one call is of one layer, and the result is of
that layer. A mixed call raises in every mode, with a message that names the conversion (the classes' own converters, such as
`UT3Tangent.from_t3tangent` and `.to_t3tangent`). No promotion: it can be added later without breaking anyone. Each method states the rule in its
signature with an overload pair, and a test exercises the refusal, since nothing checks the stubs:

    @typ.overload
    def retract(self, x: T3BasePoint,  v: T3Tangent)  -> TuckerTensorTrain: ...
    @typ.overload
    def retract(self, x: UT3BasePoint, v: UT3Tangent) -> UniformTuckerTensorTrain: ...

`inner` is the metric on the tangent space and takes two tangents; pairing a tangent with an ambient tensor is
`inner(v, project_ambient(x, Z))`. Two arguments exist on one layer only (`zero_padding=` on the uniform `randn`,
`method=` on the ragged `project_ambient`); passing one on the other layer raises **(O)**.

### 3.6 Corewise classes and the tensor class

`T3CorewiseTangent`, `T3CorewiseCotangent`: arrays `(dB, dG)` with leading axes; elementwise arithmetic;
`coordinate_dot`, `coordinate_norm` (vector), `pair` (covector); `allclose`; `zeros`, `randn`, `to_vector`,
`from_vector`; stack and unstack on the leading axis; `data`. As with tangents, `C` is read at the pairing with a
point.

`TuckerTensorTrain`: the nine corewise sampling methods take a `T3CorewiseTangent` and return a
`T3CorewiseCotangent` where they take and return raw tuples today. New: `x.pushforward(v)` → `TuckerTensorTrain`, the
sum of the `2d` one-core-switched T3s **(O: name)**. It works at any boundary ranks.

No `(B, G, G, G)` frame in the library's own paths **(D)**. `t3_corewise_frame` stays a backend function returning
`(B, G, G[:d−1], G[1:])`: a four-store tuple for the tangent formulas, which is not a frame when the point has tails.

## 4. The backend

Plain data. `fv_*` on a frame, or a frame and centers; `tv_*` on a frame and coordinates.

| Change | Where |
|---|---|
| `t3_orthogonal_representations(x)` returns `((D, U, L[:d−1], R[1:]), (Vc, Hc))`; squashes tails always | `squash_tails=` goes; `already_left_orthogonal=True` requires boundary rank 1 (structural) |
| The point is passed as centers | `tv_retract(frame, centers, variations)`; `fv_center_factors`, `fv_lift_factors`; `fv_shared_frame_data`; the centers residual (`Hc` required, `Vc` optional) |
| Center and lift factors are local contractions | `S_iᵀ = ⟨U_i, Hc_i⟩`, `T_e = ⟨L_e, Hc_e⟩`: no zipper |
| New: the point's cores from `(frame, centers)` | one function per layer; used by `T3BasePoint.to_t3`, the retraction, the engine, the regularizer, the curvature |
| `tv_to_t3` has no `include_shift`; `tv_gauge_residual` no `scale=` | |
| `fv_frame_consistency_residual` goes | it was the `Hc[0]` term of the centers residual |
| `fv_base_point_tangent(frame)` → `fv_point_coordinates(centers)` | |
| The padded centers become public functions | today private in `backend/optimization` |
| Uniform: coordinates are bare `(V_sc, H_sc)`; masks come from the frame | about 20 `utv_*` / `ufv_*` signatures |

Backend geometry classes stay four. Members: `base_point(x)` → `(frame, centers)` (today `frame`); `riesz(frame,
coordinates, aux)` (today `project`); `gauged(frame, coordinates, aux)` (new: the oblique projection, then the tied
pass); `inner`; `retract(frame, centers, coordinates, aux)`; `precompute(frame, centers)`; `point_tangent(frame,
centers)`; `point_cores(frame, centers)` (new; replaces `base_point(frame)`); `point_data`, `stack_shape`,
`point_norm_sq` (stay: M4.G6); the exact-Hessian members (the curvature data stores the point's cores); the
rank-continuation members (return `(frame, centers, …)`).

The local model's inputs go through `gauged`, not through the Riesz map **(L: M4.G2)**. Its outputs are vectors, as
today. A given start is a base point: `local_model(frame=, centers=)` requires both on a manifold geometry.

## 5. The sampling engine

_Revised 2026-12-09 on the maintainer's question. Revision 2 first kept the engine on chains of `d` cores assembled
at its entry (the frame's left cores followed by `Hc[d−1]`; `Hc[0]` followed by the right cores). That preserved
three things that have no mathematical meaning: an end entry of `mu` and of `nu`, a core multiplied by zero in the dot
sweeps, and one store standing for two objects. This section replaces it._

**Stores of a manifold call.**

| Store | Cores | What it is | Needs |
|---|---|---|---|
| `D`, `U` | `d` | the frame's | frame |
| `L` | `d − 1` | the frame's left cores, sites `0 … d−2` | frame |
| `R` | `d − 1` | the frame's right cores, sites `1 … d−1` | frame |
| `Vc`, `Hc` | `d` each | the centers | `centers=` (replaces `Vc=`) |
| the point's TT cores (**name for the maintainer; proposed `G`**) | `d` | `L[0], …, L[d−2], Hc[d−1]`: the point in left-canonical form | `centers=`; formed at entry by the same backend function as `T3BasePoint.to_t3` |

Today the last two rows' content sits inside `L`: about 20 rows (`nu_L`, `eta_D`, their tilde forms, the raw dot
rows, the curvature rows) read `L` meaning the point's cores. Under the design they read the point's store, so that
"this row needs the point" is visible in the graph.

**Environment variables are indexed by the site they are the environment of (O; the maintainer's call).** Every one
has `d` entries.

| Variable | Definition | Sweep |
|---|---|---|
| `mu[i]`: left environment of site `i` | `mu[0] = 1`; `mu[i+1] = mu[i] · L[i] · xi[i]` | over the `d − 1` left cores |
| `nu[i]`: right environment of site `i` | `nu[d−1] = 1`; `nu[i−1] = R[i−1] · xi[i] · nu[i]` (the right core at site `i`) | over the `d − 1` right cores |
| `eta[i]` | `mu[i] · U[i] · nu[i]` | one per site; no offset |
| `nu_L[i]`: right environment of site `i` of the point, in the `L` basis | `nu_L[d−1] = 1`; `nu_L[i−1] = G[i] · xi[i] · nu_L[i]` | over the point's cores at sites `1 … d−1` |
| `eta_D[i]` | `mu[i] · G[i] · nu_L[i]` | one per site |
| `mu_tilde`, `nu_tilde`, `nu_L_tilde` | as the plain ones, with a source term at each step | the same stores |
| `mu_R_dot[i]`: left environment of site `i` holding one switched core, `R` basis | `mu_R_dot[0] = 0`; `mu_R_dot[1] = s[0]`; `mu_R_dot[i+1] = mu_R_dot[i] · R[i−1] · xi[i] + s[i]`, with the source `s[i] = mu[i] · (H[i] · xi[i] + U[i] · xi_U_dot[i])` | the first step has no core: site 0 has no right core |
| `nu_L_dot[i]` (frame form) | the mirror image: zero at `i = d−1`, first step a source alone, then over the left cores | |
| `eta_D_dot[i]` (frame form) | a right-core term at sites `1 … d−1`, a left-core term at sites `0 … d−2`, and the slot's own term | the end sites have one term fewer |

Today `mu` and `nu` have `d + 1` entries indexed by bond. The entries that go are `mu` at bond `d` and `nu` at bond 0:
each is the whole point contracted, computed through the carrier. No row reads `nu` at bond 0; `mu` at bond `d` is
read only as the apply kind's `z`.

**The point's value.** For the apply and entries kinds, `z = mu[d−1] · Hc[d−1] · xi[d−1]`: the last center in its
slot, closed. (Any center in its slot gives the same value; the last needs only `mu`.) Their `Jp` is the dot sweep's
closing step at site `d − 1`, which reads `R[d−2]`, a genuine right core.

**Corewise calls** have the same shape: left store `G[:d−1]`, right store `G[1:]`, closing core `G[d−1]`, and the
point's tails as the sweeps' start values in place of 1. Arbitrary boundary ranks stay.

**What needs `centers`.** `z`, `r`, `f`, `g` and the tilde rows of every kind (through `Vc` or `Hc[d−1]`), and every
row that reads the point's store. Asking for one without centers raises with the chain. `mu`, `nu`, `eta`, `Jp`,
`JtJp`, the frame dot rows need the frame only.

**Order of work.** The graph table (rows, reads, definitions, starts) is written out and shown to the maintainer
before the engine is changed: it is the declared language of an interpreter, and four public variables change type.
The dense reference is rewritten to the same definitions. The zero point is a base point with zero centers.

## 6. The uniform layer

The same nouns: `UT3Frame`, `UT3BasePoint`, `UT3Tangent`, `UT3Cotangent`, `UT3CorewiseTangent`,
`UT3CorewiseCotangent`.

- `UT3Frame.data = (D_sc, U_sc, L_sc, R_sc, shape, masks)`; `L_sc`, `R_sc` have `d − 1` slices.
- The masks stay bond-indexed: `left`, `right` have `d + 1` rows, and **a boundary row has exactly one real slot, the
  first (D)**; `validate` checks it. The slot masks of the coordinates are `(down, up, left[:d], right[1:])`, as today.
- The mode leg of `L_sc[e]` is masked by `down[e]`, that of `R_sc[e]` by `down[e + 1]` **(L: M2.G5)**.
- Coordinates are bare supercores; `UT3VariationsMasks` goes. "Constant along `K`" then holds by construction.
- The uniform corewise classes carry `(shape, masks)` as a `UniformTuckerTensorTrain` does.
- `UT3Tangent`, `UT3Cotangent` gain `save`, `load`; `UT3BasePoint`, `UT3Cotangent` get the cross-layer converters.
- `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE` go: `MANIFOLD`, `COREWISE` serve uniform data, one layer per call (section 3.5).

## 7. Modules

| Module | Holds |
|---|---|
| `frame_variations_format.py` | `T3Frame`, `T3BasePoint`, `T3Tangent`, `T3Cotangent` |
| `uniform_frame_variations_format.py` | the uniform four |
| a new small module | the corewise vector classes, imported by the tensor modules |
| `manifold.py` | the two geometry classes, `MANIFOLD`, `COREWISE`, `shared`, `manifold_dim` |
| `uniform_manifold.py`, `shared_geometry.py` | go |

Module names are settled in the rename slice.

## 8. Names

| Concept | Here | Today |
|---|---|---|
| arrays in a frame's slots | coordinates | variations |
| the tensor's input coordinates | to be renamed (proposed `rescale_modes`, `unscale_modes`) | `rescale_coordinates`, `unscale_coordinates` |
| the point with its frame | `T3BasePoint`, `base_point(x)` | the frame with carriers; `frame(x)` |
| covector → vector | `riesz` | `project` |
| the same vector, gauged | `gauged()` | `project_oblique` |
| bare dot, norm | `coordinate_dot`, `coordinate_norm` | `corewise_inner`, `corewise_norm` |
| covector on vector | `pair` | (none) |
| the tensor of a corewise vector | `pushforward` | `tv_to_t3` at the corewise frame |

## 9. What leaves the public surface

| Leaves | Reason | Replacement |
|---|---|---|
| `T3Variations`, `UT3Variations`, `UT3VariationsMasks` | coordinates are plain arrays | the tangent and cotangent classes |
| `SharedGeometry`, `shared_manifold`, `shared_corewise`, `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE` | one object per geometry | `shared(MANIFOLD, s)`, `MANIFOLD`, `COREWISE` |
| `MANIFOLD.project`, `.project_oblique`, `.frame`, `T3Frame.from_t3` | retyped | `riesz`, `T3Tangent.gauged`, `base_point`, `t3_orthogonal_representations` |
| `T3Frame.to_t3`, `.to_dense`, `.orthogonalize`, `.consistency_residual`, `.is_consistent`, `.padded` | they concern the point | on `T3BasePoint` |
| `include_shift=`, `squash_tails=` on the orthogonal representations | the frame holds no point; a frame's boundary has rank 1 | `(x.as_tangent() + v).to_t3()` |
| `corewise_equal` on these classes | bitwise | `allclose`; `np.array_equal` on `.data` |
| the recorded gauge scale | no gauge precondition | |
| `fv_to_t3`, `check_fv_pair`, `check_fw_pair`, `fv_absorb_weights` at the frontend | backend helpers | the backend functions |

For the maintainer to strike or keep (aliases of other public members; listed in `PLAN.html`): the tangent's
delegating copies of frame members, the `*_like` constructors, `T3Frame.has_numerically_minimal_ranks`,
`.random_orthogonal_like`, `MANIFOLD.random_orthogonal`, `.randn_like`.

The edge-weights classes (`T3FrameWeights`, `UT3FrameWeights`, `absorb_weights`, `weighted_inner`, `weighted_norm`)
are experimental by the maintainer's ruling. This design adapts them in place to plain coordinates; moving them is
their own item.
