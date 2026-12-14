# Design session: point, frame, tangent, geometry

_Starting notes, 2026-12-08. Nothing here is decided. This is the first topic of the simplification arc's
discussion (`README.md`). The facts about today's code are in `survey2/R11_frames_tangents_geometry_inventory.md`._

## Why this comes first

The maintainer: "the cluster of architectural issues around variations, tangents, geometries, and to some extent
fitting where it connects to these. This whole aspect of the library needs a new look from first principles." And,
of his own early decision to store the base point's centers as the last left and first right frame cores: "really
an incorrect grouping of things from a mathematical perspective, and also technically gauge-incorrect. It also
forces some awkward downstream architecture regarding how tangents and geometries work."

## The idea on the table: type the objects by tangent spaces

The maintainer's observation (2026-12-08): the Jacobian is a map between tangent spaces, not `J: X → Y*`. He asked
how much of the design trouble would dissolve if the objects were thought through with that typing. What follows
is the orchestrating session's answer, given in conversation and not yet discussed.

The sampling map is linear on the ambient space of dense tensors; all the nonlinearity is in how the point is
parametrized. So what the docs call `X` is three spaces:

| Space | What it is |
|---|---|
| `E` | dense tensors; `S: E → Y*` is linear |
| the core space | raw cores `(B, G)`; flat; `π` maps cores to the tensor |
| `T_x` | the tangent space of the fixed-rank manifold at `x`, a subspace of `E` |
| the coordinates of a frame `F` | the variations `(V, H)`; `Φ_F` maps them onto `T_x` |

The library's sampling operations are compositions of a few maps between these:

| Operation | Composition |
|---|---|
| the value at a point | `S ∘ π` |
| the Jacobian in a frame, and its transpose | `S ∘ Φ_F`; `Φ_Fᵀ ∘ Sᵀ`, into the dual of the frame's coordinates |
| the corewise Jacobian, and its transpose | `S ∘ dπ`; `dπᵀ ∘ Sᵀ`, into the dual of the core space |
| the ambient transpose | `Sᵀ: Y → E*` |
| the lift (exact Hessian) | the map from a frame's coordinates to raw core directions with `dπ ∘ lift = Φ_F` |

### What it would dissolve

| Conflation in the code today | Under the typing | What it explains |
|---|---|---|
| The point is stored in the frame | A frame is a parametrization `Φ_F` of a subspace; the point is a separate thing. At a degenerate point the frame is not a function of the point: any completion will do | the carriers and what follows from them (R11 threads 1 and 8) |
| `T3Tangent` holds both vectors and covectors | A tangent vector is coordinates modulo gauge: many representatives, one of them gauged. A cotangent vector is a block that annihilates the gauge directions: one representative, no gauge to fix | a transpose's result documented as "an element of `X*`, carried in a `T3Tangent`" |
| "Project" does two jobs | The oblique projection re-gauges a vector: same vector, gauged coordinates. The orthogonal projection is the Riesz map `T_x* → T_x` in an orthonormal frame, and never takes a vector | the warning that `project` "represents a DIFFERENT tangent vector than `v`" |
| Inner product and pairing are one function | Pairing a covector with a vector is the coordinate dot and needs no gauge. An inner product of two vectors needs the metric | `inner` demanding gauged operands, and the scale-recording machinery |

And three consequences:

- **Manifold versus corewise** becomes three independent choices over the same set: which coordinates (`Φ_F` or
  `dπ`), which metric (the Riesz map), which retraction. The corewise frame `(B, G, G, G)` is `dπ` written as a
  frame, which is why the backend can take the point `(B, G)` in its place.
- **The local model needs no metric.** `m(c) = f + ⟨g, c⟩ + ½⟨c, Hc⟩` uses only pairings, with `H: T_x → T_x*`. The
  Gauss-Newton `Jᵀ M J` composes with no Riesz map on the point's side. The metric enters in three places: CG's
  inner products, the trust-region norm, the stopping test. That Riesz map is the slot a preconditioner goes in
  (what the experimental tangent metric, `T3FrameWeights`, was reaching for).
- **`K` and `C` are different in type.** A `K` stack is several vectors in one fibre: they share a frame and can be
  added. A `C` stack is several base points, each with its own fibre.

On the data side nothing dissolves (`Y*` is flat), but one statement gets simpler: with `ℓ` the loss on `Y*`, `M r`
is `dℓ` and the `M` in Gauss-Newton is `d²ℓ`, so the sampling layer has the chain rule and no Riesz map, and a
general loss has an obvious slot. (The orchestrating session's reading; not in the code or the notes.)

### What it would not dissolve

Representation (masks, padding, the uniform layer, jit keys); the readability problems of the Newton loop and the
engine's entry function; the reference gradient norm at the zero tensor (the typing explains why it is
gauge-dependent, since there is a cone there and no tangent space, but gives no cheap canonical replacement).

## Questions for the session

1. Where does the point live once a frame holds only orthonormal cores? As a T3, or as coordinates in the frame
   (the base point is the tangent at its own frame whose only nonzero coordinate is the last TT variation), or both?
2. What does the optimizer carry between steps: the point, or the pair (frame, coordinates)?
3. Is a covector a class of its own, or a plain tuple of blocks?
4. Are "a point given in a frame" and "a tangent vector" one type?
5. What are a geometry's members, and what does each take? (Today: 87 members across four backend classes, about a
   third mathematics; R11 thread 6.)
6. The corewise frame: one form.
7. `T3Variations` beside `T3Tangent`.
8. The arrows of plain T3 cores (open; the two exceptions in the maintainer's lean are the carriers).
9. The `K` stack: keep, by the argument above, or not.
10. `PackedVectors` (T5 of the briefing) if it comes up.

## Constraints a redesign must respect

Listed with the code sites that impose them in R11's last section: the engine's inputs; jit compile keys; the
uniform masks; sharing; rank continuation at degenerate points (warm start, no jitter); the exact Hessian; the
`W + K + C` batch order.

## Notation

`T_p` on every symbol would be a burden. What has to be kept apart is four kinds of object: a point, a frame, a
vector in a frame's coordinates, and a covector on them. The maps table of `docs/sampling_variables.md`
(`J: X → Y*`, `Jᵀ: Y → X*`, the core Riesz map `X* → X`) is the coarse version, with `X` standing for all three
spaces; it would be restated once this is settled.

## Session log

### 2026-12-09: how the point is held beside a frame

Facts checked numerically (random T3, `d = 4`):

- Each of the `2d` centers `(Vc, Hc)`, alone in its slot, is a coordinate vector of the point. All at once, read as
  one tangent, they give `2d·x`. Exactly one, the last TT center, satisfies the gauge conditions; every other
  center lies wholly in the part the gauge forbids.
- `c/2d` (all centers, divided by `2d`) is a coordinate vector of the point. Its oblique (vector-preserving) gauge
  projection is exactly the base-point tangent: zero except `Hc[d-1]` in the last TT slot.
- `to_t3(c/2d + v)` is the same tensor as the conventional shift `to_t3(v, include_shift=True)`.
- At the corewise frame `(B, G, G, G)` the centers are the cores themselves: each core alone in its slot gives `x`,
  and the cores as coordinates give `2d·x`. This is Euler's theorem: the tensor is homogeneous of degree `2d` in its
  cores, so `dπ(p) = 2d·π(p)`.

Where the discussion stands:

- The maintainer: holding the point as a second T3 beside the frame is the worst option. He will give up the
  storage saving of one core in favour of keeping all centers at hand, and observed that `c/2d` is then a
  legitimate tangent vector from which any center is recovered by scaling.
- Three nouns proposed by the orchestrating session, not yet agreed: a frame (orthonormal cores only); a point at a
  frame (the frame with the point's centers, the library's "orthogonal representation"); a vector (the frame with
  coordinates). A tangent vector in the full sense includes its base point, which is why the carriers ended up in
  the frame.
- Open: whether the stored datum is the centers, typed as centers, with `centers / 2d` as the explicit map to a
  tangent vector; or `c/2d` typed as a tangent vector. And how the operations that need the point take it.

### 2026-12-09: agreed so far

| Decision | The maintainer |
|---|---|
| The stored datum for the point is the centers, typed as centers; `centers / 2d` is the explicit map to a tangent vector. (Not `c/2d` held as a tangent: "each slot alone is the point" is not a property a tangent vector has; most consumers want the centers unscaled; `c/2d` is ungauged.) | "Yes, ideal. I agree with your three refinements." |
| A tangent is a frame with coordinates; it does not carry its base point. The point is passed to the operations that need it (retraction, the shift, lift and curvature). Matching frames is the exact condition for adding vectors; matching base points would refuse legitimate sums (`x` and `2x`). | agreed |
| A cotangent is its own thin class, not a flag on the tangent. There is no coframe: a covector's components are taken against the same frame's coordinates. The Riesz map from cotangent to tangent is explicit and belongs to the geometry's metric. | agreed |

Checked numerically for the cotangent decision: a raw transpose block `g` differs from its orthogonal gauge
projection `Πg` by 74% of its norm; the pairing `⟨g, c⟩` is the same in gauged and ungauged coordinates of `c`;
`⟨Πg, w⟩` as vectors equals the pairing `⟨g, w⟩`; reading the raw block as a vector gives a different number; the
coordinate dot of a vector with itself is right only in gauged coordinates.

Under discussion: the maintainer proposes one name for the arrays that sit in a frame's slots, "coordinates" in
place of "variations" (and no separate word "blocks" for a covector's), on the ground that they have no geometric
meaning until paired with a frame. This matches how the `K` stack is read off only when variations meet a frame,
an asymmetry he wants revisited.

| Decision | The maintainer |
|---|---|
| The coordinates are plain arrays held by the tangent and the cotangent; they have no class of their own. `C` is the frame's, and `K` is read at the pairing as the leading axes the arrays have beyond it. The centers are plain arrays too, under their own name (all `2d` together are not one coordinate vector). | yes |
| "Coordinates" is the concept's name (in place of "variations", with no separate word "blocks" for a covector's). How far the rename reaches in the code is decided when the plan is written. | yes |

**Not to forget when the rename is planned: the naming collision.** "coordinates" is already used in the library for
the tensor's input coordinates: `rescale_coordinates`, `unscale_coordinates` and their `probe_` and `apply_` forms
(about 75 identifier uses), beside its use in docstrings in the new sense ("coordinate inner product"). One of the
two needs a qualifier ("frame coordinates" against "input coordinates") or another word. Size of the rename, for
reference: "variation" occurs about 2,400 times in the library, 1,550 in the tests and 1,200 in the docs.

### 2026-12-09: where operations live

**Decided** (the maintainer: "I agree with the organization in the table, and reaffirmed the value of the singletons.
Thinking about the placement of the inner product has convinced me."):

- What is determined by the data belongs on the data; what is a choice of structure belongs to the geometry.
- A geometry is three choices: which coordinates (how a frame is put at a point), which metric (inner product, norm,
  and the Riesz map from cotangent to tangent), which retraction. The geometry objects stay as the owners of those
  operations, with the point passed explicitly, in the manner of Manopt's `M.retr(x, v)` and `M.inner(x, u, v)`.
- On the data: sums and multiples, the pairing of a cotangent with a tangent, `to_t3` and `to_dense`, the gauge
  predicates; the point as a T3 and as a tangent (`centers / 2d`) on the point at a frame.
- Not yet verified: that one geometry object can serve ragged and uniform data under `jit` once frames and tangents
  carry their own masks (today the uniform geometry holds them because the optimizer's state is bare supercores).

### 2026-12-09: the oblique projection, and whether tangents are gauged

What the oblique projection is: on tangent vectors, the identity; on coordinates, the map to the gauged
representative of the same vector. Its type is `(frame, coordinates) → coordinates`. Checked: with gauged
coordinates the `2d` slot terms of a vector are mutually orthogonal as tensors (largest cosine 6e-16), and ungauged
they are not (0.59). So the gauge conditions are what make the slots an orthogonal decomposition of the tangent
space, and the operation resolves a vector into its components in it. The orthogonal projection, by contrast, is not
well defined on vectors (two coordinate arrays of one vector gave vectors 68% apart); it is well defined on
covectors, where it is the Riesz map. The two projections are not variants of one thing.

**The maintainer's lean** (against the orchestrating session's recommendation of a gauged invariant): a tangent may
hold any coordinates. "We should only enforce preconditions for the operations that need them. A lot of tangent
operations (addition, scaling, etc) can be done regardless of gauge." The oblique projection lives as a method on
the tangent. Its name (`project_oblique` names the mechanism and suggests the vector changes) is to be looked at
with the other renames.

### 2026-12-09: the inner product and the gauge

**Decided.** The geometry's `inner` (and `norm`) gauge their operands internally and have no precondition. The bare
coordinate dot on the tangent (today `corewise_inner`) is the explicit fast path: no gauging, no check, equal to the
inner product when both operands are gauged (a caveat). The maintainer: "You have convinced me ... The deciding
factors were the fact that it allows us to avoid state, and that the user can avoid the gauge with coordinate dot if
they like." His first lean had been a precondition checked in safe mode.

What decided it: the difference of two gauged tangents is gauged only up to the rounding of the operands (measured:
for `‖a − b‖ = 1.2e-09` the gauge residual judged against the difference itself is 6.7e-08, against the operands
9.3e-18, and the coordinate norm is right to 1.6e-07). So a check needs the operands' scale, which today is written
into a cached-property slot of the frozen tangent through `vars()` on every `+`, `−`, scalar multiple and stack
(`manifold.py`, `_record_*_gauge_scale`; three other modules; 46 lines of tests). With no precondition that record
has no purpose.

Assumed to follow, not yet confirmed by the maintainer: equality of two tangents (`allclose`) compares the vectors,
so it gauges its operands in the same way.

Checked: the coordinate dot with neither operand gauged, with one, and with both gave 6.54, 6.29 and 4.901039
against a true value of 4.901039. One oblique projection costs 3.5 ms at `d = 8`, `N = 200`, ranks 20, independent
of the number of samples.

**Confirmed, with a caveat** (the maintainer): equality of two tangents (`allclose`) compares the vectors, gauging its
operands as `inner` does. To do when this is built: check every caller, the test suite in particular, that none
assumes the opposite. Where a test compares two tangents, consider what the test is for and choose between the
tangents' `allclose` and a comparison of the data arrays accordingly; some tests may be comparing data arrays where a
gauge-independent quantity is what they mean. (The first survey's test lane counted such comparisons:
`survey/lane_K_tests.md`.)

### 2026-12-09: the corewise frame (under discussion)

The maintainer's lean: the corewise frame is the array tuple `(B, G)`, consistently throughout the library. Unsure:
the class structure (he does not want to duplicate the frame and tangent classes for corewise); what the gauge of
the cores in a corewise frame is; in what sense a frame makes sense in another metric. His weighing: the corewise
geometry is much less important than the manifold one, "basically a hack" that lets the fitting machinery switch
between the two; but there is value in making concrete a corewise tangent as a sum of T3s, each the base with one
core switched.

**Decided: the corewise objects are different classes from the manifold ones.** The orchestrating session had proposed
one tangent class and one cotangent class serving a frame of either kind, on the ground that "a sum of T3s, each the
base with one core switched" describes a tangent in both geometries (checked: true in both). The maintainer: "I think
we need different classes. The reason is that they are mathematically different things which we are trying to bundle
together for code convenience. The sort of thing we were trying to remove with this simplification arc."

Checked, and kept as a fact though the unification is rejected: at the corewise frame the tangent formula equals the
sum of `2d` one-core-switched copies of the base (7e-17); at an orthonormal frame each slot's term is a T3 with one
core switched, the base point being written with its orthogonality center at that slot (4e-15). A frame is in both
cases "for each slot, the base point's network with that core removed", and is metric-free; orthonormality is a
relation between a frame and the Hilbert-Schmidt metric.

**The corewise objects, as now understood.** The corewise geometry is the flat geometry of the core space, not a
second geometry on the tensor manifold. A point is a T3's cores as data. There is no corewise frame as a geometric
object: wherever a geometry-generic slot says "frame", corewise passes the point's cores `(B, G)` (the maintainer's
lean; the backend's practice). A corewise vector is core-shaped arrays with no frame and no base point; vectors taken
at different points can be added (which is why Adam is legitimate corewise and "ill-advised and unsupported" on a
manifold geometry). There is no gauge: a direction that leaves the tensor unchanged is still a direction. The metric
is Euclidean on the arrays, the Riesz map the identity, the retraction addition. "A sum of T3s with one core
switched" is the derivative of the cores-to-tensor map applied to a vector at a point, so it is a method of the
tensor class taking a core-space vector.

**Decided, as the orchestrating session's call** (the maintainer: "Weak lean for two thin classes. If you asked me
another day I might lean the opposite. Your call."): corewise vectors and covectors are two thin classes of
core-shaped arrays, offering elementwise sums and multiples, the pairing, and conversion to the raw tuple; different
classes from the manifold tangent and cotangent, with the same operation names so that code written against a
geometry runs in both. Reasons: `+` on two tuples concatenates them; and switching geometry in one argument is the
purpose the corewise geometry serves. This is a weak call and not a precedent: plain tuples remain the fallback if
the classes grow past "thin".

### 2026-12-09: what a frame holds

**Decided (the maintainer: "Go with A").** With the point out of the frame, the left and right stores hold `d − 1` cores
each: exactly the cores the tangent space uses. The frame cores are pairs associated with each edge: `L[e]` is just
left of edge `e`, `R[e]` just right of it. So the right store's index is shifted against the sites compared with the
left store's, and the documentation makes that clear.

His reason: "it brings the data structure in line with the mathematical definition of a frame." He expects the change
to "create off-by-one bugs all over the library" on the way, and the downstream code to be slightly simpler after:
no slicing of sequences or arrays to drop one element, no scans that start or stop early.

The alternative offered and not taken (B): `d` orthonormal cores in each store, the sweeps going one step further at
each end, with a center left on the boundary bond. Checked that it exists: after one more step the last left core is
orthonormal to 2e-16, and with boundary rank 1 the 1×1 bond center equals `‖x‖`. Kept here as a fact about the
boundary, not as a design.

Consequences noted for the plan:

- The frame is then: for each of the `d − 1` internal TT bonds a pair `(L, R)`, and for each of the `d` Tucker edges a
  pair `(D, U)`; `2d − 1` internal edges in all.
- The engine's plain sweeps fit without early stops: `mu` over the `d − 1` left cores gives bonds `0 … d−1`, and `nu`
  over the `d − 1` right cores gives bonds `d … 1`. (Today `nu` at bond 0 reads `R[0]` and no row consumes it.)
- The rows that need the base point's left-canonical cores (`nu_L`, `eta_D`, `z` without `Vc`, `Kp`, and the apply
  and entries kinds) read the last TT center from the centers, not from the frame.
- The boundary ranks `r_0` and `r_d` belong to the point and the coordinates, not to any frame core.
- The uniform left and right supercores have `d − 1` slices.
- To be confirmed with the maintainer: the numbering of "edge `e`" (0-based internal edge, which is bond `e + 1` in the
  library's bond numbering `0 … d`).

**Confirmed after a second look (the maintainer: "Call A stands"), with a rule added: the boundary bonds of a frame have
rank 1.** A frame belongs to the tensor, which does not know how a T3 writes its ends; it is built from the closed
network, the ones vectors contracted into the end cores.

The maintainer's train of thought, kept because it is where the hypothetical-edge principle leads: the `d`-th left core
makes sense once the boundary ones vectors are counted as nodes; the center then sits in the ones vector's slot (a
vector; the number `‖x‖` at boundary rank 1); a T3 should not store its boundary vectors (they would be vectors among
3-tensors); the coordinates could. That alternative ("the boundary is a slot": `d` orthonormal cores in the left store,
a trailing vector slot in the coordinates, gauge conditions on every TT slot alike, the point's gauged coordinates zero
except that slot) is coherent and was not built or checked beyond the one-more-step computation. Not taken: it solves
nothing the rule leaves open and adds a third family of coordinates.

Where the rule is needed, precisely: six legs. The left leg of the left core at site 0; the right leg of the right core
at site `d − 1`; the left leg of the up core at site 0; the right leg of the up core at site `d − 1`; the left leg of the
TT coordinate in slot 0 and the right leg of the one in slot `d − 1` (and of their centers).

Checked:

- Tails carried into the frame and its coordinates (`squash_tails=False`): two gauged vectors have inner product
  −32.854736 as tensors and −35.499355 by the coordinate dot; a nonzero last-slot coordinate that sums to zero over the
  tail has zero gauge residual and is the zero tensor. A redundancy the gauge does not see.
- The maintainer's example, frame cores carrying tails and coordinates with scalar boundary legs: −5.549077 against
  1.577363. The first left core is orthonormal as a 3-tensor (4e-16) but not as the network sees it, closed with the
  ones (off by 0.78).
- His second proposal, the boundary vector replaced by `ones/sqrt(r)` with `sqrt(r)` passed into the first core: the
  first core is orthonormal as a 3-tensor (7e-16) and off by 0.54 as the network sees it. Left-orthogonality means each
  core embeds its right bond isometrically into its left legs; a boundary vector would have to embed bond 0
  isometrically into a one-dimensional space, which needs bond 0 of size 1.
- Orthogonalizing the boundary node along its one leg is the squash: the bond drops to its rank, which is 1. So
  squashing is the first step of the sweep, not an extra one.

**On the uniform layer** the rule needs no change of shape: the padded boundary bond keeps its width, and its mask has
exactly one real slot. `ut3_squash_tails` already does this (it sums the boundary bond into slot 0 and sets rank-1
prefix masks, `ut3_operations.py:89-90`), and both layers' orthogonal representations squash by default. The rule is
then a structural check on host masks. Yesterday's uniform wrong answers are code that assumed one real slot at index
0 on the boundary where `squash_tails=False` let that be false.

### 2026-12-09: the complete design, delegated

The maintainer delegated the complete design ("where all classes, methods, and functions live") and a plan for his
review. It is in `design/`:

- `design/PLAN.html`: the page for his review, with nine decisions (the fourth since settled, below).
- `design/SPEC.md`: the specification, revision 2.
- `design/lanes/`: six agents applied revision 1 to the code member by member (ragged frontend, uniform frontend,
  backend algebra, geometry and fitting, the sampling engine, tests and docs) and reported where it did not fit.

What the mapping changed, against the session's notes above:

- A shared geometry's tangent space depends on the point (`V_i = S_iᵀ Ḋ`, `S_iᵀ = ⟨U_i, Hc_i⟩`), so `riesz`, `randn`,
  `project_ambient` and `transport` take the base point.
- Rank tuples and uniform masks stay bond-indexed, length `d + 1`, with 1 (one real slot) at both ends. The edge
  numbering proposed above (`e` = bond `e + 1`) stands for the stores only: the new `R[e]` is the old `R[e+1]`.
- The sampling engine leans on the carriers in three places: `mu` at bond `d` and `nu` at bond 0 (each the whole point
  contracted; the second is read by nothing, the first only as the apply kind's `z`); the dot sweeps, whose first step
  multiplies a carrier by zero; and about 20 rows that read `L` meaning the point's cores. The engine lane recommended
  keeping chains of `d` cores assembled at the engine's entry, and the first version of the plan passed that on. The
  maintainer asked how an algorithm could need a core with no mathematical meaning; it cannot, and the recommendation
  was withdrawn. The engine is restated on the frame's own stores (`design/SPEC.md` section 5): environments indexed
  by site with `d` entries each; `z = mu[d−1] · Hc[d−1] · xi[d−1]`; dot sweeps whose first step is the source alone;
  the point's left-canonical cores `L ⧺ Hc[d−1]` as a store of their own. Formulas checked against dense
  (`design/lanes/orch/check_engine_restated.py`). The maintainer approved the change on 2026-12-09; the index
  convention and the store's name are still his to confirm (decision 2 of the plan).
- The local model applies the orthogonal projection to its input vector; the design replaces it by the gauge map
  that keeps the vector.
- Checked numerically (`design/lanes/m3/`): the old `L[d−1]`, `R[0]` are `Hc[d−1]`, `Hc[0]` bitwise; the center and
  lift factors are local contractions with the centers; both uniform wrong answers recorded in the README become
  correct under the boundary rule.

### 2026-12-09: one geometry for both layers, mixing forbidden

The maintainer's first reaction to one `MANIFOLD` for ragged and uniform data was averse: it looked like one code
function bundling two mathematical ones, as a `kind=` argument would. After the cases for and against, he decided to
merge:

- It is the same mathematical operation on the represented tensor, computed on another representation. That is what
  separates it from manifold against corewise, and from probe, apply and entries.
- The layer is determined by the data and is never a choice; the geometry (manifold or corewise, and the sharing) is
  a choice the data does not determine. So the layer does not belong on the geometry object.
- Every argument of one call is of one layer; a mixed call raises with a helpful message. Promotion (uniform
  absorbing ragged, the only total direction) was considered and left out; it can be added later.
- Each method states the rule with a `typ.overload` pair. A constrained TypeVar can type only `inner` and `norm`: it
  cannot tie three different classes to one layer. Nothing in the repo checks annotations, so a test exercises the
  refusal.
- `inner` stays the metric on the tangent space; a tangent against a dense tensor is a different function.

### 2026-12-09: the projection `Π` in the Gauss-Newton system, typed

The maintainer's question: if `Π` is the Riesz map `T* → T`, then `Π²` is undefined, and in
`Π Jᵀ M J Π p = −Π Jᵀ M r` the factor `Π p` is malformed for `p ∈ T`. Both observations are right. Worked out by
reasoning from facts checked earlier in this record; not run numerically.

Coordinates `X` with the coordinate dot. `N = ker Φ_F` (gauge directions); `G` the gauged subspace; `N⊥` where
covectors live. `G ≠ N⊥` (checked earlier: `Jᵀ y` is not gauged). Two projectors onto `G`: `Π`, orthogonal (kernel
`G⊥`), and `P`, oblique (kernel `N`), the map that keeps the vector. `A = J Φ_F` kills `N`, so `A P = A`.

- `Π` restricted to `N⊥` is the Riesz map. As a matrix on `X` it is an orthogonal projector, and `Π² = Π` holds
  there. With `Q` an orthonormal basis of `G`, `Π = Q Qᵀ`: `Qᵀ: T* → R^m`, `Q: R^m → T`. The typed content of
  `Π² = Π` is `P Π = Π`: the Riesz map returns gauged coordinates. `Π` and `P` agree on `G`.
- The typed normal equations are `Π Aᵀ M A p = −Π Aᵀ M r`, with no map on the input: `A p` does not depend on the
  representative. The operator is self-adjoint in the Hilbert-Schmidt inner product, which on gauged coordinates is
  the coordinate dot. CG from zero stays in `G`, since every direction is a combination of outputs of `Π`; there
  `Π p = p`, so the sandwiched system is the same system on the iterates. The right-hand `Π` extends the operator to
  a symmetric matrix on all of `X`; honestly typed it is `Qᵀ Aᵀ M A Q c = −Qᵀ Aᵀ M r` with `p = Q c`.
- "No metric" means the metric is the identity in orthonormal coordinates; it enters through the left `Π`.
- For the design: no input map on the Gauss-Newton path (decision 6 of the plan, revised). Not checked: whether the
  exact-Hessian path needs a gauged input; the tied case.

### 2026-12-09: docstring guidelines, on trial in this arc

The maintainer drafted principles for API documentation and asked for a test on this arc, since much of what its
slices touch is docstrings. Six drafts in conversation; two runs of three agents on three existing functions
(`docstring_trial/`, a page for each run). He chose draft 6, written as aims and ideas to draw on, as good enough
for now: `design/DOCSTRING_GUIDELINES.md`. It is scoped to this arc; afterwards he adjusts it or moves it to the
contributor docs.

His rulings along the way: no numpydoc section headings in this arc (a trial); an example can be pasted and run as
it stands, imports included, and that is worth its lines; an argument the signature does not explain is worked out
and explained, and its signature comment updated; a missing or unclear signature comment is fixed when found; every
statement is one the writer checked. He does not want signature shapes duplicated in docstrings decided now: the
comments are rendered verbatim on function and method pages, not on class pages, and that waits for the
documentation arc.

What the runs showed: the definitions and examples improved under both drafts; links improved under draft 6;
paragraphs packed with several facts survived both a rule and an explanation; one sentence became false when an
older one was shortened; no writer fixed a signature comment it had noticed. Four questions from the second run are
open with him (`docstring_trial/trial_report_run2.html`).

Added the same day, on the maintainer's remark: annotated ASCII tensor network diagrams help a human reader far more
than an agent, so agents undervalue them. The guidelines gained the idea "A picture of the network" (draft 7), and
the plan asks by name for diagrams in the class docstrings of the frame, the base point and the tangent, where the
edge pairing of the left and right stores is the convention that most needs showing.

### 2026-12-10: four rulings after the maintainer read the plan

He read the plan up to its decisions and raised four points. The discussion is in the conversation; what was decided:

- **The projection's types.** The orthogonal projection `Π` onto gauged coordinates is one array operation with
  several typed roles: the Riesz map `T* → T` (`riesz`), the ambient projection (`project_ambient`), a standard
  normal tangent (`randn`). The frontend offers each only where it is sound; "projecting" a tangent with `Π` has no
  frontend spelling, and the array operation stays a backend function under its array-level name. He asked for the
  orthogonal projection of a vector onto the tied tangent space, `T → T_tied`, if cheap. It is: on gauged coordinates
  it is the existing `sharing.fv_share_tucker_variations`.
- **Boundary ranks.** He withdrew the rule that a frame's boundary bonds have rank 1. Reason: it made a property that
  only metric and gauge operations need into a rule on the data, the opposite of how orthogonality and gauge are
  treated, and it mixed vector-space structure with metric structure. Boundary size 1 is now a structural
  precondition of the functions that need it; `squash_tails()` is the tool. Noted in the discussion: the rule had
  been my proposal, which the lanes inherited as given; it had cost two exceptions (the corewise four-store tuple
  "not a frame"; two start rules in the engine) and a tested capability (the engine on frames with tails). With tails
  the gauge also stops picking one representative, so the functions that need boundary 1 are the metric ones and the
  gauge ones. A covector's squash averages where a vector's sums.
- **Ranks indexed by site.** `left_ranks[i]`, `right_ranks[i]` are the legs of the hole at site `i`; length `d`. The
  bond-indexed tuples of length `d + 1` had an entry each that referred to nothing in the frame, the pattern of the
  carriers and of `mu`, `nu`. I had kept `d + 1` because existing consumers take it.
- **Sharing (a lean; may be revisited).** Functions are split where their required input differs: the unshared
  manifold geometry takes a frame; the shared manifold geometry is a class of its own and takes the point's
  information. The nouns are common to both. I had made every geometry take the base point, partly because "every
  caller has it", an argument from usage. Open: whether the shared functions take the base point or the companion.

`design/SPEC.md` is at revision 3 and `design/PLAN.html` is revised with these; three small decisions (10 to 12) were
added to the plan.

### 2026-12-11: the Gauss-Newton system typed, and `mu` on a T3 and on a frame

**The Newton system.** The maintainer was not content with the one-sided `Π Jᵀ M J p = −Π g`: a Newton method should
read `H p = −g` with `H: X → X*` symmetric and `g ∈ X*`, and he derived the sandwich `Π Jᵀ M J Π p = −Π g` from the
reduced problem in an orthonormal basis `Q` of the gauged subspace. Both are right, and they are one algorithm:

- The typed system is `H p = −g` with `H = Jᵀ M J: T → T*` and `g = Jᵀ M r ∈ T*`. No `Π`.
- CG adds a residual (a covector) to a direction (a vector), so it needs a map `T* → T`: its preconditioner slot. With
  the Riesz map `Π = Q Qᵀ` there, preconditioned CG on `H p = −g` is CG on the split-preconditioned system
  `Qᵀ H Q ξ = −Qᵀ g`, which lifted to arrays is the sandwich. The right-hand `Π` of the sandwich is `Q Q⁻¹`, the
  identity on gauged arrays; `Qᵀ` is a Banach transpose on the left of `H` and a Hilbert adjoint on the right.
- A correction to his derivation: `J` on arrays is faithful for every array. What holds only on the gauged subspace
  is that the Euclidean dot is the tangent-space inner product.
- CG with no `Π` anywhere converges to the same tangent vector by another path (another metric), which is why it
  "did not work" when he tried it.
- Checked on a dense model (`design/lanes/orch/check_cg_typing.py`): sandwich and preconditioned CG agree to 7e-16 at
  every iterate; the no-`Π` iterates differ until convergence.

**Decided:** the local model returns covectors (`gradient`, `hessian(p)`) and needs no metric; the solver is CG with
the geometry's `riesz` as preconditioner. (His words: "Go with your one-sided form (first option)"; read as the
first row of the table offered, the typed Newton system with preconditioned CG.)

**`mu`.** Today the manifold call's `mu` sweeps `L-L-…-L-H`, the frame's left cores with the last center in the last
place: the frame's `mu` is silently the point's. A chain of `d` cores has `d + 1` partial products (by bond; the last
is the full contraction) and `d` left environments of its sites; the first `d` partial products are the
environments. **Decided:** `mu` is the environment of a site, `d` entries, on a T3 and on a frame alike; the full
contraction is a site contraction and is never called `mu`; the other chain variables of both graphs follow. His
reason: consistent indexing allows more unified sweeping code and fewer special cases in the engine. A T3's ranks
stay bond-indexed (`d + 1` bonds); that difference from the frame's site-indexed ranks is a stated convention.

Also settled on 2026-12-10/11: the names of decision 3 (a lean); `T3Frame.allclose` compares the cores (decision 5).

Settled on 2026-12-11 after the above: decision 6 confirmed as the typed Newton system with preconditioned CG;
decision 8 (aliases) and 9 (`rescale_modes`, `unscale_modes`) firm; decision 10 the shared functions take the base
point (a lean); decision 11 the name `project_tied` (a lean); decision 12 the predicates on a tailed frame (firm).
Open: decision 7 (the random constructors) and the name of the engine's store for the point's TT cores.

### 2026-12-11: random constructors, and which covector an array represents

Asked what entrywise random coordinates are. On corewise nothing differs (Euclidean metric, no gauge). At a manifold
frame they are naturally covectors: on the dense model, white noise `x` read as a covector has Riesz image `Π x`
with identity covariance, and read as a vector has gauged form `P x` with covariance eigenvalues from 1 to 13.6.

That reading needs a definition the specification did not have. **Decided (firm):** a cotangent's coordinates `γ`
act on the gauged coordinates of a vector. Then any array is a cotangent (covectors are arrays up to the orthogonal
complement of the gauged subspace, as vectors are arrays up to the gauge directions), `Π` is the Riesz map on every
array, and `pair(v)` gauges `v`, with `coordinate_dot` as the bare fast path. Before, a cotangent's coordinates had
to annihilate the gauge directions: a requirement on the data, of the kind he has moved to functions elsewhere.

**Decided:** `MANIFOLD.randn(frame, K)` returns the standard Gaussian tangent; `entrywise=True` (the name is my
call) returns a tangent with entrywise N(0, 1) coordinates, kept because it is so commonly asked for. Not named
`gauged=False`: gauging the entrywise draw does not give the default draw. Of today's 22 frontend random
constructors five remain (a random point, a random frame, `randn` on each of three geometries); struck (firm): the
three `randn_like` forms and `MANIFOLD.random_orthogonal`. This reopened part of decision 8, where I had kept them.

### 2026-12-11: the base point as a T3 in the engine; the documents in final form

The maintainer asked whether the engine's "store for the point's left-canonical TT cores" is not just `L`, expecting
`G-G-G-()` for a T3 and `L-L-L-()` for a tangent and a base point. For the sweeps of a frame he is right: left
`L-L-L-()`, right `()-R-R-R`, no center. The last center is needed only by the rows that treat the base point as a
T3: its cores are `L-L-L-H`, sliced as any T3's (left `L-L-L-()`, the frame's own; right `()-L-L-H`, today's
`nu_L`). Checked in the engine's tables: the T3 graph is derived from the manifold graph by dropping the rows that
read `U`, `R`, the coordinates or `Vc` and renaming the rest (`nu_L` to `nu`, `eta_D` to `eta`), so the manifold
graph's rows with an `L` or `D` basis are the T3 graph on the base point. They serve the exact Hessian. So there is
no new store and no name to choose: decision 2 is closed. A further simplification, making the curvature query a T3
call of its own, he left for later as beyond this arc.

`design/SPEC.md` (revision 4) and `design/PLAN.html` were rewritten in one piece as the final form: no decision is
open, and the plan lists the calls made on his behalf that he has not ruled on.

The maintainer read the final plan and accepted the calls made on his behalf (2026-12-11). One item for after this
arc, at his request: an audit of whether `allclose` is used consistently across the library, since elsewhere it may
compare arrays where it should compare what they represent.

Building began on 2026-12-11 on the maintainer's word, slice by slice, with a commit and push after each. One
instruction for the whole build: a reviewer assesses newly written documentation with the docstring guidelines and
its own judgement only. The arc is the test of the guidelines, and extra guidance to the reviewer (the plan had
listed four failures seen in the trial runs) would hide where the guidelines fall short.

### 2026-12-11: the build paused; a redesign around two levels

After slice 1 (the scan guard and the anchor tests, committed) and the engine's graph table
(`design/engine_graph/`), the maintainer followed the idea of segments to its end and paused the build. His framing:
an algebraic level (chains of cores with consistent shapes: surgery, sums, sampling, coordinates, duality) and an
analytic level (metrics and manifolds, which ask for orthonormality, gauge, boundary size 1, minimal ranks and give
inner products and retractions), with tools between (squash, orthogonalization, `t3svd`, the oblique projection).
Layouts are algebraic; requirements are analytic and attach to functions. Segments are to be added so that the
general case is in the open. Boundary vectors become arguments of functions (default ones; `None` open), not data.

Consequences found in the discussion: the boundary bonds are edges like the others, so every store has a core per
site and each basis has a size at every bond: today's shapes. What was wrong today is the content of the two end
slots (carriers). The tangent is a block-triangular chain; the engine's plain and dot chains are the two components
of one environment of it; the corewise tangent is the same chain with `L = R = G`. Revision 4's layout decisions
(`d − 1` stores, ranks by site, `d` entries per environment, the graph page's questions) are reopened; its typing
decisions stand. The redesign is in `redesign/` (`PRINCIPLES.md` the seed, `REDESIGN.md` the proposal,
`REPORT.html` the report).

### 2026-12-11: the redesign proposal

Written after four scouting agents (numerical checks; three censuses of the code): `redesign/REDESIGN.md` and
`redesign/REPORT.html`, awaiting the maintainer's review, with twelve decisions. What the scouting changed in the
working design of `redesign/PRINCIPLES.md`:

- Closing a frame or a tangent with a boundary vector is not a contraction into the end core: that breaks
  orthonormality and the gauge. It is a tool that returns the object at the closed point's frame.
- The coordinate metric is the metric of the tensor with its boundary legs open, at any leg size. So the requirement
  of the metric functions is "each boundary leg open or of size 1", and the earlier wrong answers on tailed frames
  were right answers for the open tensor.
- Each end has two sizes, one per basis; with a wide open leg they differ.
- The point reaches the engine as a store of the base point's T3 cores, not as the frame's left chain with a
  boundary vector: the second needs an orthonormal last core and does not serve the curvature rows.
- With genuine end cores the left chain of a frame is `x / ‖x‖`, and the `2d` centers follow from the frame and one
  boundary center. The decision that the base point's datum is the centers was kept.
- A function still reading the point through a carrier would silently compute at `x / ‖x‖` once the carriers are
  normalized (46 functions), so the carriers are removed in two steps, as in the earlier plan.
- Properties (gauge, consistent centers) do not survive a join; the functions that need them say so.

### 2026-12-12: the redesign's twelve decisions

The maintainer read `redesign/REPORT.html` and took the recommendation on every decision but one (recorded in
`redesign/REDESIGN.md` section 0): `squash_tails` is offered on all five objects now (T3, base point, tangent, bare
frame, cotangent), not only the first three. He also asked whether `backend/algebra/` should be split into
`algebraic/` and `analytic/` on the same distinction, with the sampling code staying in `sampling/`; an agent was
sent to find out what that takes.

Decided the same day: no split of `backend/algebra/`. The scout (`redesign/scout/S4_folder_split.md`) found that the
two levels cut between functions and not modules: the analytic code is about a tenth of the folder, in five modules
that would each be split, so the folder would not get lighter. The record of the option is in
`redesign/REDESIGN.md`, section 10.

Also the same day: on decision 5 the maintainer returned to the recommendation. `squash_tails` is offered on a T3
(the contraction), a base point and a tangent (the object at the closed point's frame), and not on a bare frame or a
cotangent until needed. His reason: everything else is clear, and those two are easy to add later. So all twelve
decisions follow the recommendation.


### 2026-12-12: one specification and one plan

`design/SPEC.md` (revision 5) and `design/PLAN.html` were rewritten as one design: revision 4's typed design with the
redesign's layouts, boundary arguments and segments. `redesign/REDESIGN.md` stays as the record of the proposal.
Revision 4 is `design/SPEC.md` at commit `522c7002`.

Merging left six points that neither document settled; the specification marks them (M) and the plan page lists
them for the maintainer, each with its alternative:

1. The default "closed with ones" is spelled `'ones'`, since `None` means open.
2. A function that returns or compares chains takes no boundary arguments (`to_t3`, `retract`, `pushforward`,
   `consistency_residual`): the result keeps its legs. The proposal had listed `to_t3` among those that take them.
3. `is_orthogonal` checks every core as a 3-tensor and takes no boundary arguments. This replaces the ruling of
   2026-12-10 that it answers for the network closed with ones, which belonged to the design in which the metric
   needed boundary size 1; it is what the code checks today and what the metric needs at an open leg.
4. The metric and gauge functions accept the default or `None`; an array raises. With two operands, the default
   asks size 1 of the frame's leg and closes a T3 operand's leg with ones; `None` opens the leg on every operand.
5. A tangent's `squash_tails` takes the closed point's frame as an argument: a tangent does not carry its point,
   and the closed frame depends on the point (at `d = 1` the frame holds a basis of the column space and the closed
   point is one vector in it).
6. The optimizers and the local model take no boundary arguments and require boundary size 1, as today.

Facts found while merging: `TuckerTensorTrain.segment(start, stop)` exists today, so cut is new only on the other
four classes; `to_dense(squash_tails=False)` and the same keyword on the orthogonal representations are today's
spellings of an open leg and are replaced by the two arguments; the frame's own consistency residual goes, as
revision 4 said (the scout's suggestion to keep it with a new meaning serves no function of the design). The earlier
wrong answers of the README are assigned to the slices that fix them (the specification's section 14).

The maintainer confirmed merge calls 1, 2, 3, 4 and 6 the same day (on 3, overruling his ruling of 2026-12-10; on 6:
"optimization is allowed to make quite strong requirements"). On 5 he raised that the two bases may differ in size at
a boundary bond, so closing a frame seems to need four vectors, and asked what squashing a frame most naturally
means. The answer proposed (`design/PLAN.html`, "Open: what squashing means on a frame"): the product of the block
cores is `[[Lc, T], [0, Rc]]`; a tangent has only the legs `rL[0]` and `rR[d]`; so `squash_tails(a, b)` is the
contraction of two vectors into the cores carrying those legs, the same algebraic meaning on a T3, a frame, a base
point and a tangent, with the far legs untouched and the return to an orthonormal frame left to existing tools. That
would change decision 5. Awaiting his ruling. He also asked that the plan say plainly that the Newton system is
solved by CG preconditioned by `Π`; it did, and the wording was made unmistakable (today's CG has no preconditioner
argument and gains one).

Decided by the maintainer on 2026-12-12: the two-vector approach. `squash_tails(left_boundary=, right_boundary=)` is
the contraction into the cores that carry `rL[0]` and `rR[d]`, with one meaning on a T3, a frame, a base point and a
tangent; the far legs are untouched; a cotangent has none. Orthonormality and the gauge do not survive it, as with a
join; the closed point's orthonormal frame comes from `base_point` of the closed T3, and the vector from `transport`.
This replaces decision 5 of the redesign and merge call 5. All six merge calls are settled; `design/SPEC.md` has no
open line.
