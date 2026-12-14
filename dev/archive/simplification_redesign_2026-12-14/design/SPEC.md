# Design specification: T3, frame, base point, coordinates, tangent, cotangent, geometry

_Revision 5, 2026-12-12: one document. It merges revision 4 (the typed design, decided 2026-12-09 to 2026-12-11) with
the redesign (layouts, boundary arguments, segments; twelve decisions of 2026-12-12). Of this design only slice 1 is
built (a guard and anchor tests). The plan and the build order are in `PLAN.html`. Everything here is decided or
accepted by the maintainer, including the calls made while merging the two (the first table of `PLAN.html`,
confirmed 2026-12-12)._

_Where things came from: revision 4 is this file at commit `522c7002`. The redesign proposal and its twelve decisions
are `../redesign/REDESIGN.md` and `../redesign/REPORT.html`. How each decision was reached is in
`../design_point_frame_tangent.md`. Evidence: `../redesign/scout/` (numerical checks `K`, censuses `S1` to `S3`);
`lanes/` and `engine_graph/` are maps of the code written for a replaced layout._

## 1. The principle

Layouts are algebraic and general: a data structure asks for nothing beyond self-consistent shapes. A requirement is
added where it is needed: at the function that would give a wrong result without it.

| Kind of function | What it is | Examples |
|---|---|---|
| algebraic | right for any cores of consistent shapes, any boundary legs, any piece of a chain | sums, products, `to_dense`, the tensor of a tangent, sampling and its transposes, the bare coordinate dot, cut and join, stacking; also the inner product and norm of T3s, which the zipper computes exactly at any boundary |
| analytic | right only with a property | the coordinate metric (`inner`, `norm`, `riesz`, `project_ambient`, `randn`, `project_tied`), `gauged`, `is_gauged`, `pair`, vector and covector `allclose`, the lift and the curvature, rank arithmetic for minimal ranks |
| tool | establishes a property | closing a boundary (`squash_tails`), orthogonalization, `t3svd` and truncation, the oblique gauge projection |

Consequences that run through the whole document:

- The classes hold cores. How a boundary leg is treated is an argument of a function (section 4).
- Every chain can be cut and joined (section 5).
- Problems are of two kinds, as in the project guide. Structural ones (shapes, leg sizes) raise in every mode.
  Numerical properties (orthonormal, gauged, tied) are checked in safe mode, in the frontend, where the result would
  be wrong without them. Minimal rank is a caveat.

## 2. The mathematics

- `E`: the dense tensors. The sampling map `S: E → Y*` is linear. The data metric is `M: Y* → Y`.
- A **chain** is cores at sites `0 … d−1`. Its tensor has a leg for each mode and two **boundary legs**, at bonds `0`
  and `d`. A boundary leg is **closed** by contracting it with a vector, or left **open**, a leg of the tensor.
- A **point** `x` is a tensor of fixed ranks, written as a T3 with cores `(B, G)`.
- A **frame** is four stores of cores `(D, U, L, R)`, one core of each per site. It fixes a linear map `Φ_F` from
  **coordinates** `(V, H)` to tensors, the **block chain**:

      Φ_F(V, H) = [1 0] · C[0] · C[1] ⋯ C[d−1] · [0 1]ᵀ,      C[i] = [ L[i]  S[i] ]
                                                                      [  0    R[i] ]

  where `L[i]`, `R[i]` carry the Tucker core `D[i]` on their mode leg, and the slot `S[i]` is `H[i]` with `D[i]`,
  plus `U[i]` with `V[i]`. The tensor's own boundary legs are the left leg of `L[0]` and the right leg of `R[d−1]`.
  A product of consecutive `C[i]` is a segment. With `L = R = G` and `U = G`, `D = B` it is the first-order jet of a
  T3: the corewise tangent.
- A frame is **orthonormal** when every core, as a 3-tensor, is an isometry on the leg that faces the hole: `D[i]`
  has orthonormal rows; `L[i]` contracted with itself over its left and mode legs is the identity on its right leg;
  `R[i]`, over its mode and right legs, the identity on its left leg; `U[i]`, over its two bond legs, the identity
  on its mode leg. No boundary vector enters. It is a frame **at `x`** when the image of `Φ_F` is the tangent space
  `T_x`.
- Coordinates are redundant: `Φ_F` has a kernel `N`, the gauge directions. The **gauge conditions** pick the gauged
  subspace `G`, a complement of `N` in which the `2d` slot terms are mutually orthogonal. On `G`, at an orthonormal
  frame, the coordinate dot is the inner product of the tensors **with their boundary legs open**. `G` is not the
  orthogonal complement of `N`.
- Two projections of coordinate arrays onto `G`: `Π`, orthogonal (kernel `G⊥`), and `P`, oblique (kernel `N`).
- A **tangent vector** is a frame with coordinates. Any array is the coordinates of a vector; two arrays give the
  same vector when they differ by a gauge direction. `P` is well defined on vectors and is the identity map on them.
- A **cotangent vector** is a frame with coordinates `γ`, read as the functional `v ↦ γ · (the gauged coordinates of
  v)`. Any array is the coordinates of a covector; two arrays give the same covector when they differ by something
  orthogonal to `G`. `Π` is well defined on covectors and is the **Riesz map** `T* → T`.
- The **centers** of `x` at a frame are the `2d` arrays `(Vc, Hc)` each of which, alone in its slot, is a coordinate
  vector of `x`. All `2d` at once give `2d·x`. Exactly one, the last TT center `Hc[d−1]`, is gauged.
- A **geometry** is three choices: how a frame is put at a point, the metric (inner product, norm, Riesz map), and
  the retraction. The manifold of T3s with tied Tucker factors (**sharing**) is a different manifold: its tangent
  space at `x` is the subspace `{V_i = S_iᵀ Ḋ_g, one Ḋ_g per group}`, `S_iᵀ = ⟨U_i, Hc_i⟩`, which depends on the
  point and not only on the frame.
- The **corewise** geometry is the flat geometry of the core space: points are cores, vectors are core-shaped arrays
  with no frame and no base point, the metric is Euclidean, the Riesz map the identity, the retraction addition.

## 3. Layouts (ragged layer)

Every chain store has one core per site. Sizes of a basis are given at every one of the `d + 1` bonds. These are
today's shapes.

    site          0         1         2      ...     d-1
    bond      0        1         2         3    ...  d-1       d

    T3        G[0]      G[1]      G[2]     ...     G[d-1]        r[0..d]
    frame     L[0]      L[1]      L[2]     ...     L[d-1]        rL[0..d]: the L basis at every bond
              R[0]      R[1]      R[2]     ...     R[d-1]        rR[0..d]: the R basis at every bond
              U[i], D[i], and the slots V[i], H[i]: one per site

| Noun | Class | Data | Shapes (after the stack) |
|---|---|---|---|
| T3 | `TuckerTensorTrain` | `(B, G)` | `B[i]: (n[i], N[i])`; `G[i]: (r[i], n[i], r[i+1])`. Stack `C`. |
| frame | `T3Frame` | `(D, U, L, R)`, `d` cores each | `D[i]: (nD[i], N[i])`; `U[i]: (rL[i], nU[i], rR[i+1])`; `L[i]: (rL[i], nD[i], rL[i+1])`; `R[i]: (rR[i], nD[i], rR[i+1])`. Stack `C`. |
| centers | none: plain arrays | `(Vc, Hc)` | `Vc[i]: (nU[i], N[i])`; `Hc[i]: (rL[i], nD[i], rR[i+1])`. Stack `C`. |
| base point | `T3BasePoint` (a lean) | `(frame, centers)` | the point with its frame |
| coordinates | none: plain arrays | `(V, H)` | as the centers; leading axes `K + C` |
| tangent | `T3Tangent` | `(frame, coordinates)` | a vector |
| cotangent | `T3Cotangent` | `(frame, coordinates)` | a covector |
| corewise vector, covector | `T3CorewiseTangent`, `T3CorewiseCotangent` (a lean) | `(dB, dG)` | core-shaped; no frame, no base point |
| geometry | `ManifoldGeometry`, `SharedManifoldGeometry`, `CorewiseGeometry` | section 7.5 | each serves both layers |

Rules:

- **Ranks.** `left_ranks = rL` and `right_ranks = rR`, each of length `d + 1`, by bond: the size of each basis at
  every bond.
- **Each end has two sizes.** A tangent's own boundary legs are `rL[0]` and `rR[d]`. The other two, `rR[0]` and
  `rL[d]`, are the outer legs of the first right core and the last left core. With a wide open leg the two bases at
  a boundary bond differ in size (`rL[d] = min(rL[d−1]·nD[d−1], rR[d])`, and the mirror image at bond 0). At boundary
  size 1 both are 1, or 0 at rank 0.
- **A frame holds no centers.** No core of a frame is scaled by the point. Today the last left core and the first
  right core are carriers: an orthonormal core times a center in one array (`L[d−1]` is `Hc[d−1]` and `R[0]` is
  `Hc[0]`, bitwise). In this design they are cores like the others, and the centers are separate data.
- **The two end cores of a frame made by orthogonalization are genuine**: one more step of each sweep. At boundary
  size 1 that step is a normalization, `L[d−1] = Hc[d−1] / ‖Hc[d−1]‖` and `R[0] = Hc[0] / ‖Hc[0]‖`, which also fixes
  the sign. It is always defined; the only freedom is at `x = 0`, where a fixed unit core is used. Padded and aligned
  starts from the zero tensor need the same completion.
- **What reads the end cores.** No output of a whole-chain call: in the block chain they meet the zeros of
  `[1 0]` and `[0 1]`. They exist so that every site is computed alike and so that a chain can be cut and joined.
  With genuine end cores the left chain of a frame, closed, is `x / ‖x‖`; the tangent space of a closed chain does not
  read the cores that make it so.
- **The base point's datum is the centers.** Noted, not acted on: with genuine end cores the `2d` centers follow from
  the frame and one boundary center (the norm, at boundary size 1). That is what `consistency_residual` measures and
  a possible later saving.
- A frame need not be orthonormal to be constructed. A tangent's or a cotangent's coordinates may be any arrays.
- `.data` is plain arrays in the backend's order: `T3Frame.data = (D, U, L, R)`; `T3BasePoint.data = (frame.data,
  (Vc, Hc))`; `T3Tangent.data = T3Cotangent.data = (frame.data, (V, H))`.
- A tangent does not carry its base point. Coordinates combine when their frames are equal: the guard of today
  (`safety.frames_equal_or_skip`, identity first), plus a structural comparison that runs in every mode. The
  comparison is of every core, so tangents at `x` and `2x` combine (their frames are equal), and tangents at `x` and
  `−x` do not without a transport (their end cores differ in sign).
- `C` is the frame's stack; `K` is what precedes it on the coordinates. The `K` stack stays.
- `d = 1` is the general case: one core per store.

## 4. Boundary legs are arguments

A function whose result depends on how a boundary leg is treated takes `left_boundary=` and `right_boundary=`.

| Value | Meaning |
|---|---|
| `'ones'`, the default | the leg is closed with the ones vector, as everywhere today |
| an array of the leg's size | the leg is closed with that vector |
| `None` | the leg is open: a leg of the tensor |

    x.tt_ranks                                                    -> (2, 5, 5, 1)
    x.to_dense().shape                                            -> (10, 11, 12)
    x.to_dense(left_boundary=None, right_boundary=None).shape     -> (2, 10, 11, 12, 1)
    x.to_dense(left_boundary=b, right_boundary=None).shape        -> (10, 11, 12, 1)

**What open means for each kind of result.** `to_dense` keeps the leg: the left leg first, the right leg last. An
inner product contracts it between its operands, which must agree in its size. A sampling map carries it to its
output, around the value's own axes: left leg before, right leg after. So an output's shape depends on whether an
argument is `None`.

| Family | What the arguments do |
|---|---|
| closing a T3: `to_dense`, entries, apply, probe, the norm and inner product, about 85 public functions | the given vector takes the place of the ones. Today the ones are written by hand on 17 lines; the rest goes through `tt_squash_tails` (24 call sites), which takes the two vectors. `to_dense(squash_tails=False)` becomes `to_dense(left_boundary=None, right_boundary=None)` |
| `+`, `−`, scaling, elementwise product, `sum_stack` | no arguments: they are operations on chains. A sum is a direct sum of chains. Closed, the sum needs the operands' closing vectors joined end to end, and a product their Kronecker product; with ones for all, that is ones. Open, a sum's legs are a direct sum |
| a function that returns or compares chains: `to_t3` of a tangent or a base point, `retract`, `pushforward`, `consistency_residual`, `is_orthogonal`, the bare `coordinate_dot`, stacking, `reverse`, cut and join | no arguments: the result keeps its legs, and the caller closes it |
| rank arithmetic (`compute_minimal_ranks` and 16 others; `minimal_ranks`, `tangent_space_dimension` of a frame) | only whether an end is open matters: the same two arguments, read for `None` |
| truncation and orthogonalization (20 functions; the orthogonal representations) | a closed leg is squashed with its vector first, so the result has boundary size 1; an open leg is kept as a free leg |
| a tangent's `to_dense`, and the sampling maps on a tangent | as for a T3, on the legs `rL[0]` and `rR[d]` |
| the coordinate metric and the gauge (below) | each boundary leg must be open or of size 1 |
| the sampling engine (section 9) | the boundary vectors are the sweeps' start values |

### 4.1 The metric and the gauge need each boundary leg open or of size 1

A frame whose cores are orthonormal is right for an open leg of any size: the coordinate dot of gauged coordinates
is the inner product of the tensors with their legs open (27.446 on a test frame with legs 3 and 2, against 70.67
for the tensors closed with ones), and the Riesz map and the oblique projection are right for the open tensor.
Closing a wide leg with a vector is algebraic, and the coordinate metric cannot see through it.

**The rule.** A structural precondition, raised in every mode:

| Argument | On a leg of size 1 | On a wider leg |
|---|---|---|
| `'ones'` (default) | right | raises; the message names `None` and the way to close (section 4.2) |
| `None` | right | right: the metric of the open tensor |
| an array | raises: close the point first | raises: close the point first |

With two operands (`project_ambient(frame, z)`, `transport(v, frame)`, `inner(u, v)`): with `'ones'` the
frame's leg must have size 1, and a T3 operand's leg of any size is closed with ones, as it is everywhere; with
`None` the leg is open on every operand and the sizes must agree.

**The functions under the rule:** `inner`, `norm`, `riesz`, `project_ambient`, `transport` (at the new frame),
`randn`, `project_tied`; `pair`; `gauged`, `gauge_residual`, `is_gauged`; `allclose` on tangents and cotangents;
`minimal_ranks`, `has_minimal_ranks`, `tangent_space_dimension` of a frame; the lift and the curvature.

**The optimizers and the local model** take no boundary arguments and require boundary legs of size 1 at their
start, as today, where the first step of making a base point closes the legs. Optimization may ask a lot of its
input.

### 4.2 Squashing is the contraction; closing a point takes a second step

The product of a frame's block cores shows which boundary legs belong to what:

    C[0] · C[1] ⋯ C[d−1]  =  [ Lc   T  ]      Lc: the L chain           legs rL[0], rL[d]
                             [ 0    Rc ]      Rc: the R chain           legs rR[0], rR[d]
                                              T:  the tangent's tensor  legs rL[0], rR[d]

A tangent is `[1 0] · (the product) · [0 1]ᵀ = T`: it has the legs `rL[0]` and `rR[d]` only. The far legs `rR[0]`
and `rL[d]` are the interface a piece offers its neighbour in a join; at a closed end nothing joins, and the zeros
of `[1 0]` and `[0 1]` meet them.

**`squash_tails(left_boundary=, right_boundary=)` contracts the two vectors into every core that carries `rL[0]` or
`rR[d]`** (decided 2026-12-12, replacing decision 5 of the redesign). It is algebraic and means the same on every
class: the closed tensor is unchanged, for the T3, and for every tangent at the frame. The far legs are untouched.
With `None` a leg is left as it is.

| On | Cores contracted |
|---|---|
| a T3 | `G[0]`; `G[d−1]`. As today with ones |
| a frame | `L[0]`, `U[0]`; `R[d−1]`, `U[d−1]` |
| a tangent | the frame's, and `H[0]`; `H[d−1]` |
| a base point | the frame's, and `Hc[0]`; `Hc[d−1]`. The centers stay the centers of the closed point |
| a cotangent | not offered. Closing is a linear map of vectors, from the open tangent space to the closed one; covectors go the other way, by its transpose |

**Orthonormality and the gauge do not survive a squash**, as they do not survive a join: on a wide leg the squashed
end cores are not orthonormal, and the coordinate dot is then off by 14% to a factor of 35. The functions that need
those properties say so. Coming back to an orthonormal frame at the closed point is a second step, with tools that
exist:

    xc = MANIFOLD.base_point(x.to_t3(), left_boundary=a, right_boundary=b)     # the closed point, orthonormal frame
    vc = MANIFOLD.transport(v.squash_tails(left_boundary=a, right_boundary=b), xc.frame)

The transport is exact here: the closed vector lies in the tangent space at the closed point. `transport` reads its
vector through `to_t3`, which asks nothing of the vector's frame.

## 5. Segments

- **Cut is slicing the stores; join is concatenating them.** Both are exact for the stores of a T3, a frame, a base
  point, a tangent and a cotangent. A piece is an object of the same class.
- **Names.** `segment(start, stop)`, for the sites `start … stop − 1`, and `concatenate`. Both exist on
  `TuckerTensorTrain` today and are added to the other four classes and their uniform twins.
- **Properties do not survive a join.** Two pieces of a tangent gauged separately join into a tangent that is not
  gauged: `gauged()` after joining. The centers of two base points made separately are not the centers of the joined
  point: `is_consistent` says so, and `base_point` of the joined T3 makes them. Each piece of a base point contains
  the bond center, so the pieces' tensors overlap there. A sharing group that spans the cut becomes two groups.
- **A piece's ends are interior bonds**, so its natural boundary is open; the default of ones is a convention there.
- **Uniform.** A join needs a common padded width and masks that agree slot by slot at the seam.
- Sampling a piece, with incoming data as inputs and outgoing data as outputs, is a separate capability (section 9).

## 6. Requirements, at the functions that need them

| Requirement | Kind | Needed by |
|---|---|---|
| orthonormal frame: every core of every store (section 2) | numerical | the coordinate metric, the Riesz map, `gauged`. The exemption of the two end slots goes |
| each boundary leg open or of size 1 | structural | the functions of section 4.1 |
| gauged coordinates | numerical | nothing in the frontend (`inner` and `pair` gauge); a caveat of the bare `coordinate_dot` |
| the vector's frame is the point's | numerical, with a structural part | `retract`; the shared `riesz`, `project_tied` (a transport's vector is at the old point by definition) |
| tied Tucker factors | numerical | the shared geometry |
| minimal ranks | caveat | what a result means |

## 7. Where each operation lives

What the data determines belongs on the data; what is a choice of structure belongs to the geometry. A function asks
for no more than its mathematics needs. In the tables, `(b)` marks a member that takes the two boundary arguments.

### 7.1 `T3Frame`

| Member | Note |
|---|---|
| `d`, `shape`, `down_ranks`, `up_ranks`, `left_ranks`, `right_ranks`, `stack_shape`, `structure`, `coordinate_shapes`, `size`, `data_size` | `coordinate_shapes` is today's `variation_shapes` |
| `data`, `to_jax`, `to_numpy`, `copy`, `contains_jax`, `__repr__`, `validate`, `save`, `load` | |
| `orthogonality_residual`, `is_orthogonal` | every core of every store, each as section 2 defines; no boundary arguments. This is what the code checks today, minus the exemption of the end slots. Decided 2026-12-12, replacing the ruling of 2026-12-10 that it answers for the network closed with ones |
| `minimal_ranks`, `has_minimal_ranks`, `has_numerically_minimal_ranks`, `tangent_space_dimension` `(b)` | a frame determines its tangent space, for open legs or legs of size 1 |
| `stack`, `unstack`, `reverse`, `segment`, `concatenate` | |
| `squash_tails` `(b)` | section 4.2: the contraction; the result is in general not orthonormal |
| `allclose(other)` | the same cores. Today it asks "the same point in any gauge", which becomes `x.to_t3().allclose(y.to_t3())` on base points |
| `probe_transpose(ww, c)`, `apply_transpose(ww, c)`, `entries_transpose(index, c)` `(b)` → `T3Cotangent` | `Jᵀ: Y → T*`. Their coordinates annihilate the gauge directions. Today on `T3Tangent`, returning a `T3Tangent` |
| `random_orthogonal(…)`, `random_orthogonal_like(frame)` | a random orthonormal frame |

### 7.2 `T3BasePoint`

| Member | Note |
|---|---|
| `frame`, `centers`, `tucker_centers`, `tt_centers`, `d`, `shape`, `stack_shape`, `data`, housekeeping | |
| `to_t3()` → `TuckerTensorTrain` | Tucker cores `D`; TT cores `L[0], …, L[d−2], Hc[d−1]`: the point in left-canonical form, with its boundary legs |
| `as_tangent()` → `T3Tangent` | the point as a vector of its own tangent space: zero except `Hc[d−1]` in the last TT slot, which is gauged |
| `consistency_residual()`, `is_consistent()` | how far the `2d` centers are from being coordinate vectors of one point: `2d − 1` differences against `to_t3()`, as tensors with their legs |
| `squash_tails` `(b)` | section 4.2 |
| `stack`, `unstack`, `reverse`, `segment`, `concatenate`, `allclose` | `allclose`: frames and centers |
| `padded(…)` | today `T3Frame.padded`; the centers are zero-padded. Padded frames are built at boundary size 1 only, as today |

Made by `t3_orthogonal_representations(x)`, `t3svd_orthogonal_representations(x)` (with the singular values),
`geometry.base_point(x)`, and the padded and aligned constructors. The first three take the two boundary arguments:
with the default the legs are closed first and the result has boundary size 1 (today's behaviour); with `None` a leg
is kept and the cores are orthonormal as section 2 defines (today's `squash_tails=False`, plus the end step).

### 7.3 `T3Tangent`

| Member | Note |
|---|---|
| `frame`, `coordinates`, `tucker_coordinates`, `tt_coordinates`, `d`, `shape`, `stack_shape` (`K + C`), `frame_stack_shape`, `tangent_stack_shape`, `data`, housekeeping | |
| `+`, `−`, scalar `*`, `/`, unary `−`, `normalized()` | same frame |
| `to_t3()`; `to_dense` `(b)` | `to_t3` keeps the legs `rL[0]`, `rR[d]`. No `include_shift`: the shifted tensor is `(x.as_tangent() + v).to_t3()` |
| `gauged` `(b)` | the same vector in gauged coordinates (the oblique projection `P`); today `MANIFOLD.project_oblique` |
| `gauge_residual`, `is_gauged` `(b)` | no recorded scale |
| `squash_tails` `(b)` | section 4.2: the frame's squash, and the end slots |
| `coordinate_dot(other)`, `coordinate_norm()` | bare; today `corewise_inner`, `corewise_norm` |
| `allclose(other)` `(b)` | compares the vectors: gauges both |
| `probe(ww)`, `apply(ww)`, `entries(index)` `(b)` | `J: T → Y*` |
| `zeros`, `unit`, `zeros_like`, `from_vector`, `to_vector` | today partly on `T3Variations`; argument orders as today |
| `stack_tangents`, `unstack_tangents`, `stack_frame`, `unstack_frame`, `sum_tangents`, `reverse`, `segment`, `concatenate`, `save`, `load`, `align_padded` | |

### 7.4 `T3Cotangent`

The same data members, arithmetic, constructors, stacking (under the same names), cut and join, and persistence. In
place of the vector members:

| Member | Note |
|---|---|
| `pair(v: T3Tangent)` `(b)` | the covector applied to the vector: gauges `v`, then the coordinate dot. Same frame |
| `coordinate_dot(v)` | the bare dot. Equal to `pair` when `v` is gauged or the covector came from a transpose |
| `allclose(other)` `(b)` | compares the covectors, through their Riesz images |

No `to_t3`, `to_dense`, `gauged`; no `squash_tails` (section 4.2).

### 7.5 The geometries

A geometry gets a class of its own when its functions need different inputs (a lean). On the unshared manifold a
frame determines the tangent space; on the shared one the point does. Tied corewise vectors form a subspace that
does not depend on the point, so there one class with an optional `sharing` field serves.

| Class | Instances | Field |
|---|---|---|
| `ManifoldGeometry` | `MANIFOLD` | none |
| `SharedManifoldGeometry` | `shared(MANIFOLD, sharing)` | `sharing`, the partition of the modes into groups |
| `CorewiseGeometry` | `COREWISE`, `shared(COREWISE, sharing)` | `sharing`, default none |

The nouns are common to both manifold geometries: a tied tangent vector is an ordinary `T3Tangent` in a subspace, and
tiedness is a numerical property like gaugedness, checked where a function needs it.

| Member | `MANIFOLD` | `shared(MANIFOLD, s)` | `COREWISE` |
|---|---|---|---|
| `base_point(x)` `(b)` | `TuckerTensorTrain` → `T3BasePoint` | the same, after tying `x` | → the same `TuckerTensorTrain` (tied when shared); no boundary arguments |
| `riesz` `(b)` | `riesz(g: T3Cotangent)` → `T3Tangent` | `riesz(x, g)` → tied `T3Tangent` | `riesz(g: T3CorewiseCotangent)` → `T3CorewiseTangent` (identity; group mean when shared) |
| `inner(u, v)`, `norm(v)` `(b)` | gauges, then the coordinate dot; no precondition on the gauge | the same | the coordinate dot |
| `retract(x, v)` | `T3BasePoint`, `T3Tangent` → `TuckerTensorTrain`, with the point's legs | the same; gauges `v` first | `TuckerTensorTrain`, `T3CorewiseTangent` → `TuckerTensorTrain` |
| `project_ambient` `(b)` | `(frame, z)` → `T3Tangent` | `(x, z)` | none |
| `transport` `(b)` | `(v, frame)` → `T3Tangent` | `(v, x_new)` | none |
| `randn` `(b)` | `(frame, K, entrywise=False)` | `(x, K)`: the tied standard Gaussian | `(x, K)`: Gaussian core-shaped arrays |
| `project_tied(x, v)` `(b)` (a lean) | | `T3Tangent` → the nearest tied `T3Tangent`: the orthogonal projection `T → T_tied` | |
| `shared_frame_data(x)`, the `shared_data=` keyword | | the companion and its group spectrum, as today | |

The corewise geometry's members take no boundary arguments: its metric is the Euclidean one of the cores. The shared
functions take the base point (a lean), with the companion as an optional precomputed argument. `retract`, and the
shared `riesz`, `project_ambient` and `transport`, check that the vector's frame is the point's.

**`project_ambient` with `method='dense'`.** With `None` the dense input has the leg as an axis, first for the left
leg and last for the right, as `to_dense` returns it. Today the function assumes leg size 1 and returns a core of
the wrong shape otherwise.

**`randn`.** `MANIFOLD.randn(frame, K)` is the standard Gaussian on the tangent space. Entrywise N(0, 1) coordinates
at a frame are the standard Gaussian covector, and the default draw is its Riesz image. `entrywise=True` returns the
same arrays read as a tangent: not gauged, and not the standard Gaussian once gauged. The random constructors are
five: a random point (`TuckerTensorTrain.randn`), a random frame (`T3Frame.random_orthogonal`, `_like`), and `randn`
on each geometry.

**What the orthogonal projection `Π` is, by type.** One array operation, several typed roles; the frontend offers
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

**One layer per call.** Each geometry serves ragged and uniform data: it is the same mathematical operation on the
represented tensors. Every argument of one call is of one layer and the result is of that layer. A mixed call raises
in every mode, with a message that names the conversion. No promotion. Each method states the rule with an overload
pair, and a test exercises the refusal, since nothing checks the stubs:

    @typ.overload
    def retract(self, x: T3BasePoint,  v: T3Tangent)  -> TuckerTensorTrain: ...
    @typ.overload
    def retract(self, x: UT3BasePoint, v: UT3Tangent) -> UniformTuckerTensorTrain: ...

`inner` takes two tangents; a tangent against an ambient tensor is `inner(v, project_ambient(frame, Z))`. Two
arguments exist on one layer only (`zero_padding=` on the uniform `randn`, `method=` on the ragged
`project_ambient`); passing one on the other layer raises.

### 7.6 The tensor class and the corewise classes

`TuckerTensorTrain`: the boundary arguments of section 4 on its closing functions; `segment` and `concatenate` as
today. The nine corewise sampling methods take a `T3CorewiseTangent` and return a `T3CorewiseCotangent` where they
take and return raw tuples today. New: `x.pushforward(v)` → `TuckerTensorTrain`, the sum of the `2d`
one-core-switched T3s (a lean, for the name); it keeps the point's legs.

`T3CorewiseTangent`, `T3CorewiseCotangent`: arrays `(dB, dG)` with leading axes; elementwise arithmetic;
`coordinate_dot`, `coordinate_norm` (vector), `pair` (covector); `allclose`; `zeros`, `to_vector`, `from_vector`;
stack and unstack on the leading axis; `data`. As with tangents, `C` is read at the pairing with a point.

No `(B, G, G, G)` frame in the library's own paths. `t3_corewise_frame` stays a backend function returning
`(B, G, G, G)`: a frame that is not orthonormal, with the point's boundary legs.

## 8. The backend

Plain data. `fv_*` on a frame, or a frame and centers; `tv_*` on a frame and coordinates. A backend function takes
the boundary arguments wherever its frontend method does, and raises the structural errors itself.

| Change | Where |
|---|---|
| `tt_squash_tails(cores, left_boundary, right_boundary)`; the 17 hand-written ones lines; the two arguments on the T3 functions of section 4 | `t3_*`, `tt_*`, `ut3_*` |
| The uniform layer stops squashing inside `+`, `sum_stack` and `from_t3` | `ut3_*` |
| Rank arithmetic reads the two arguments for `None`: an open end keeps its leg, a closed end is 1. `compute_orthogonal_representation_ranks` returns `left_ranks`, `right_ranks` of length `d + 1`, with the far sizes of section 3. One recurrence, where today two copies disagree on the tails | `ranks` |
| `t3_orthogonal_representations(x, left_boundary=, right_boundary=)` returns `((D, U, L, R), (Vc, Hc))` with genuine end cores. `squash_tails=` goes. `already_left_orthogonal=True` follows the rule of section 4.1 | both layers |
| The point is passed as centers | `tv_retract(frame, centers, coordinates)`; `fv_center_factors`, `fv_lift_factors`; `fv_shared_frame_data`; the centers residual (`Hc` required, `Vc` optional) |
| Center and lift factors are local contractions: `S_iᵀ = ⟨U_i, Hc_i⟩`; the bond factor `T_b = ⟨L[b−1], Hc[b−1]⟩`, of shape `(rL[b], rR[b])` | no zipper, so no ones matrix at the boundary |
| New: the point's cores from `(frame, centers)`, `(D, (L[0], …, L[d−2], Hc[d−1]))` | one function per layer; used by `T3BasePoint.to_t3`, the retraction, the engine, the regularizer, the curvature |
| `tv_to_t3` has no `include_shift`; `tv_gauge_residual` no `scale=` | |
| `fv_frame_consistency_residual` goes | it was the `Hc[0]` term of the centers residual |
| `fv_base_point_tangent(frame)` → `fv_point_coordinates(centers)` | |
| The padded centers become public functions | today private in `backend/optimization` |
| The orthogonality residuals cover every core | `fv_frame_orthogonality_residual`, `ufv_…`; `fv_zero_point_frame` has unit end cores |
| The end cores of a padded or aligned start from the zero tensor are completed to unit cores | `padded_frames`, `uniform_padded_frames` |
| `tv_project_dense_onto_tangent_space` takes a dense input with leg axes when a leg is open | |
| Squash functions for frames, centers and coordinates: the contraction of section 4.2 | new. They are also how a tangent's `to_dense` and sampling maps take a closing vector |
| Cut and join for frames, centers and coordinates | new: slices and concatenations |
| Uniform: coordinates are bare `(V_sc, H_sc)`; masks come from the frame | about 20 `utv_*` / `ufv_*` signatures |

Backend geometry classes stay four (manifold and corewise, ragged and uniform), since the optimizer's state is raw
arrays. Members: `base_point(x)` → `(frame, centers)` (today `frame`); `riesz(frame, coordinates, aux)` (today
`project`); `inner`; `retract(frame, centers, coordinates, aux)`; `precompute(frame, centers)`;
`point_tangent(frame, centers)`; `point_cores(frame, centers)` (new; replaces `base_point(frame)`); `point_data`,
`stack_shape`, `point_norm_sq` (stay); the exact-Hessian members (the curvature data stores the point's cores); the
rank-continuation members (return `(frame, centers, …)`).

**The local model states the Newton system and needs no metric.** With `J: T → Y*`, `M: Y* → Y` and `Jᵀ: Y → T*`:

    H p = −g,    H = Jᵀ M J : T → T*  (symmetric),    g = Jᵀ M r ∈ T*

`gradient` returns the covector `g`; `hessian(p)` takes a vector and returns the covector `H p`; the exact mode's
operator has the same type. The model applies no projection: `J p` does not depend on the representative of `p`.
The solver is preconditioned conjugate gradients, and the preconditioner is `Π`, applied as the geometry's Riesz map.
Today's CG has no preconditioner argument and gains one:

    r = −g − H p   (covector);    z = riesz(r)   (vector);    α = ⟨r, z⟩ / ⟨H p, p⟩;    p ← z + β p

One `Π` per iteration, where today's CG applies two. Today's CG is unpreconditioned and runs on the sandwiched system
`Π H Π p = −Π g`; the preconditioned form computes the same iterates, so the trust-region test on `‖p‖` is unchanged.
The sandwiched system is this system split-preconditioned by `Π = Q Qᵀ` (`Q` an orthonormal basis of the gauged
subspace) and lifted back to arrays; checked on a dense model to 7e-16 at every iterate
(`lanes/orch/check_cg_typing.py`). CG with no `Π` anywhere converges to the same tangent vector by another path: it
is CG in another metric. The other optimizers apply `riesz` to the gradient where they need a direction.

The regularizer's terms become covectors. With a cotangent's coordinates acting on gauged coordinates, the covector
`u ↦ λ⟨p, u⟩` of a gauged `p` has the coordinates `λ p`, so the lowering map is the identity on gauged arrays. The
regularizer is experimental and is otherwise handled with that item. A model on the shared manifold needs tied input,
which CG's own iterates are. Whether the exact-Hessian path needs gauged input is not yet checked.

A given start is a base point: `local_model(frame=, centers=)` requires both on a manifold geometry.

## 9. The sampling engine

Algebraic throughout: the engine contracts networks, and nothing in it requires orthogonality. Today's graph,
drivers, counts and index meanings stay: stores of `d` cores, environments with `d + 1` entries by bond.

**Environments live on bonds.** `mu[i]` is the left environment of site `i` for `i < d`, and `nu[i+1]` its right
environment. The entry at the end a sweep starts from is incoming boundary data. `mu[d]` and `nu[0]` are outgoing
boundary data: a piece's output to its neighbour.

**The point reaches the engine as a store `G`**, the base point's TT cores, made at entry from the frame and the
centers: `G = (L[0], …, L[d−2], Hc[d−1])`. The rows that treat the base point as a T3 read `G` where they read `L`
today (about 18 rows), and the raw direction's second element is `G_dot`. On a T3 call `G` is the T3's cores. `mu`
keeps reading `L`: it is held across queries at one frame and may not depend on the centers.

| Call | Left sweep | Right sweep | Site rows |
|---|---|---|---|
| a T3 with TT cores `G` | `G[0], …, G[d−1]` | the same | `G` at every site |
| a tangent at a frame | `L[0], …, L[d−1]` | `R[0], …, R[d−1]` | `U`, `D` and the coordinates at every site |
| the base point treated as a T3 (the exact Hessian's rows) | `L`, the frame's own, for `mu`; `G` for the dot sweeps | `G` | `G` |

**Definitions.** `b_left`, `b_right` are the boundary vectors; `xi[i]` is the sample's input at site `i` through the
Tucker core.

| Variable | Definition | Size at bond `i` |
|---|---|---|
| `mu` | `mu[0] = b_left`; `mu[i+1] = mu[i] · L[i] · xi[i]` | `rL[i]` |
| `nu` | `nu[d] = b_right`; `nu[i] = R[i] · xi[i] · nu[i+1]` | `rR[i]` |
| `eta[i]` | `mu[i] · U[i] · nu[i+1]` | one per site |
| `nu_L` | `nu_L[d] = b_right`; `nu_L[i] = G[i] · xi[i] · nu_L[i+1]` | `rL[i]` for `i < d`; `rR[d]` at `i = d` |
| `eta_D[i]` | `mu[i] · G[i] · nu_L[i+1]` | one per site |
| `mu_tilde`, `nu_tilde`, `nu_L_tilde` | as the plain ones, with a source term at each step | the same |
| `mu_R_dot` | `mu_R_dot[0] = 0`; `mu_R_dot[i+1] = mu_R_dot[i] · R[i] · xi[i] + s[i]`, with `s[i] = mu[i] · (H[i] · xi[i] + U[i] · xi_U_dot[i])` | `rR[i]` |
| `nu_L_dot` (frame form), `eta_D_dot` (frame form) | the mirror image; the site term with a left-core part, a right-core part and the slot's own | `rL[i]` |

- **The pairs are the block chain's environments.** `[mu, mu_R_dot]` is one left environment of the block chain,
  started from `[b_left, 0]`; `[nu_L_dot, nu]` (frame form) one right environment, started from `[0, b_right]`. Every
  step has the same form: the first right core and the last left core are multiplied by the zero start.
- **The point's value.** Probe kind: `z[i] = eta[i] · Vc[i]`. Apply and entries kinds:
  `z = mu[d−1] · Hc[d−1] · xi[d−1] · b_right`, a step of its own through the last center. Their `Jp` is
  `mu_R_dot[d] · b_right`.
- **What needs `centers`.** `centers=` replaces `Vc=`. `z`, `r`, `f`, `g` and the tilde rows of every kind, and every
  row that reads `G`, need them; asking for one without centers raises with the chain. `mu`, `nu`, `eta`, `Jp`,
  `JtJp` and the frame dot rows need the frame only.
- **Sizes that differ from today's.** The point's chains end in the other basis: entry `d` of `nu_L`, `nu_L_tilde`,
  the raw `nu_L_dot`, `nu_L_tilde_dot`, `mu_dot` and `mu_tilde_dot` has size `rR[d]`. Today the two sizes at bond `d`
  coincide because the last left core is a carrier.
- **Unused on a closed call:** the outgoing entries `mu[d]`, `nu[0]`, and the two end cores. The drivers do not skip
  them: one step in `d`, for a computation that is the same at every site.
- **Open legs.** Nothing is ill-defined. A plain sweep starts from the identity on the leg and carries it as an axis.
  Values (`z`, `r`, `Jp`, the seeds) gain the legs, left before and right after the value's own axes. The blocks of
  `g`, `JtJp`, `Kp`, and `f`, contract them. The ambient transposes return a T3 whose legs are open; since openness
  is an argument and not data, the caller carries it.
- **Sampling a piece: a chain is a segment in an environment (the maintainer, 2026-12-13).** The boundary data of
  a sampling call is what the rest of the network contributes: the incoming messages at the two boundary bonds, of
  the grades the engine's chains have (plain, dot, tilde, tilde-dot); the far entry of each chain is the outgoing
  message. Slice 9 builds the open form, which is universal (any environment's answer is a contraction of the open
  result), and the plain messages: closing vectors with stack `C` or `W + C`. The partners at the engine's entry
  ("tier 3") are the intended end state, a design of its own after this arc. The caller supplies environment data;
  the engine derives every sweep's start. `SEGMENTS_AND_ENVIRONMENTS.md` holds the reasoning, what tier 3 has to
  work out, and the assumptions that must not be built in meanwhile.

The dense reference is rewritten to the same definitions and takes the boundary vectors. The zero point is a base
point with zero centers; its frame's end cores are unit.

## 10. The uniform layer

The same nouns: `UT3Frame`, `UT3BasePoint`, `UT3Tangent`, `UT3Cotangent`, `UT3CorewiseTangent`,
`UT3CorewiseCotangent`.

- `UT3Frame.data = (D_sc, U_sc, L_sc, R_sc, shape, masks)`; every supercore has `d` slices. Today's shapes.
- The bond masks `left` and `right` have `d + 1` rows. `L_sc[i]` is masked by `left[i]`, `down[i]`, `left[i+1]`;
  `R_sc[i]` by `right[i]`, `down[i]`, `right[i+1]`; a slot at site `i` by `left[i]` and `right[i+1]`.
- A boundary row may have any number of real slots. A function under the rule of section 4.1 checks the host mask
  for exactly one real slot, in every mode; code may not assume it is the first, nor that a mask is a prefix.
- The layer no longer keeps boundary size 1 on its own: `+`, `sum_stack` and `from_t3` stop squashing, and a uniform
  T3 may have wide boundary legs, as a ragged one may.
- Coordinates are bare supercores; `UT3VariationsMasks` goes. "Constant along `K`" then holds by construction.
- The uniform corewise classes carry `(shape, masks)` as a `UniformTuckerTensorTrain` does.
- `UT3Tangent`, `UT3Cotangent` gain `save`, `load`; `UT3BasePoint`, `UT3Cotangent` get the cross-layer converters.
- `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE` go: the geometries serve uniform data, one layer per call.

## 11. Modules

| Module | Holds |
|---|---|
| `frame_variations_format.py` | `T3Frame`, `T3BasePoint`, `T3Tangent`, `T3Cotangent` |
| `uniform_frame_variations_format.py` | the uniform four |
| a new small module | the corewise vector classes, imported by the tensor modules |
| `manifold.py` | the three geometry classes, `MANIFOLD`, `COREWISE`, `shared`, `manifold_dim` |
| `uniform_manifold.py`, `shared_geometry.py` | go |

Module names are settled in the rename slice. `backend/algebra/` is not split by level (decided 2026-12-12; the
record is in `../redesign/REDESIGN.md`, section 10).

## 12. Names

| Concept | Name | Today |
|---|---|---|
| arrays in a frame's slots | coordinates | variations |
| the tensor's input coordinates | `rescale_modes`, `unscale_modes` | `rescale_coordinates`, `unscale_coordinates` |
| the point with its frame | `T3BasePoint`, `base_point(x)` | the frame with carriers; `frame(x)` |
| covector → vector | `riesz` | `project` |
| the same vector, gauged | `gauged()` | `project_oblique` |
| nearest tied vector | `project_tied` | part of the shared `project` |
| bare dot, norm | `coordinate_dot`, `coordinate_norm` | `corewise_inner`, `corewise_norm` |
| covector on vector | `pair` | (none) |
| how a boundary leg is treated | `left_boundary=`, `right_boundary=` | `squash_tails: bool` on `to_dense` and the orthogonal representations; ones elsewhere |
| contracting a closing vector into the end cores | `squash_tails(…)` on a T3, a frame, a base point, a tangent | `squash_tails()` on a T3 |
| cut, join | `segment(start, stop)`, `concatenate` | on `TuckerTensorTrain` only |
| the tensor of a corewise vector | `pushforward` | `tv_to_t3` at the corewise frame |

## 13. What leaves the public surface

| Leaves | Reason | Replacement |
|---|---|---|
| `T3Variations`, `UT3Variations`, `UT3VariationsMasks` | coordinates are plain arrays | the tangent and cotangent classes |
| `SharedGeometry`, `shared_manifold`, `shared_corewise`, `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE` | a geometry serves both layers; the shared wrapper becomes `SharedManifoldGeometry` and a field of `CorewiseGeometry` | `shared(MANIFOLD, s)`, `shared(COREWISE, s)`, `MANIFOLD`, `COREWISE` |
| `MANIFOLD.project`, `.project_oblique`, `.frame`, `T3Frame.from_t3` | retyped | `riesz`, `T3Tangent.gauged`, `base_point`, `t3_orthogonal_representations` |
| `T3Frame.to_t3`, `.to_dense`, `.orthogonalize`, `.consistency_residual`, `.is_consistent`, `.padded` | they concern the point; kept on the frame they would return `± x / ‖x‖` | on `T3BasePoint` |
| `include_shift=` | the frame holds no centers | `(x.as_tangent() + v).to_t3()` |
| `squash_tails: bool` on `to_dense` and on the orthogonal representations | the boundary arguments say it | `left_boundary=`, `right_boundary=` |
| `corewise_equal` on these classes | bitwise | `allclose`; `np.array_equal` on `.data` |
| the recorded gauge scale | no gauge precondition | |
| the tangent's delegating copies of frame members; the three `randn_like` forms; `MANIFOLD.random_orthogonal` | aliases | `v.frame.…`; `geom.randn(v.frame, v.tangent_stack_shape)`; `MANIFOLD.randn(T3Frame.random_orthogonal(…))` |
| `fv_to_t3`, `check_fv_pair`, `check_fw_pair`, `fv_absorb_weights` at the frontend | backend helpers | the backend functions |

The edge-weights classes (`T3FrameWeights`, `UT3FrameWeights`, `absorb_weights`, `weighted_inner`, `weighted_norm`)
are experimental by the maintainer's ruling. This design adapts them in place to plain coordinates; moving them is
their own item.

## 14. Wrong answers this design fixes

Each assumes a closed boundary of size 1, or reads the point through a carrier, without saying so. The slice is the
one of `PLAN.html`.

| What | Where | Slice |
|---|---|---|
| Uniform `norm()` is wrong when the left boundary rank is above 1: 172.64 against a dense norm of 157.56. Reachable by a user today | `ut3_linalg.py:172`: orthogonalizes first, squashes after | 2 |
| Uniform orthogonalization drops content when an end mask has gaps | `ut3_orthogonalization.py:117, 244, 259`; reachable through the backend's `ut3_add` | 2 |
| Center factors, lift factors and the sharing companion are wrong on a frame with boundary legs above 1, by 27% to 160% | the zipper in `fv_center_factors` starts from a ones matrix | 3 |
| The uniform lift's pass-through for the last slot is a single 1 at `(0, 0)` | `ufv_operations.py`, the lift factors | 3 |
| The uniform shifted tangent adds only column 0 of the last left core; the uniform retraction inherits it | `utv_operations.py`, `utv_to_ut3(include_shift=True)` | 3 |
| `ut3_orthogonal_representations(squash_tails=False)` returns a frame whose base point is not the tensor; the rank recurrence exists twice and the copies disagree | `fv_conversions.py` against `ranks.py` | 4 |
| The same-frame guard refuses to add tangents at `x` and `2x` | the frames-equal check on carriers | 4 |
| The dense ambient projection returns a core of the wrong shape on a wide leg | `tv_operations.py:411, 427` | 5 |

## 15. Not yet worked out

| What | Where it is settled |
|---|---|
| Uniform widths: the last core of `G` has its right leg in the `R` basis's padded width and the others in the `L` basis's; and a boundary leg may be wider than the other basis's padded width | slice 3, for `G`; slice 4, for open frames |
| How open legs are written in the engine: in every step's string, or in the drivers; and the data space with legs (`packing`, `data_preparation`, `fitting`) | slice 9, which starts with a table of the public shapes for the maintainer |
| Whether the exact-Hessian path needs gauged input | slice 7 |
| Tier 3 of the segment view: graded partners at the engine's entry, the point in a piece, held variables and the boundary, the rounds driver | `SEGMENTS_AND_ENVIRONMENTS.md`, section 4; after this arc |
| A frame of rank 0: its left basis at the last bond has size 0. The layout covers it; whether a rank-0 edge is legal everywhere is an open question of the arc | not in this design |
