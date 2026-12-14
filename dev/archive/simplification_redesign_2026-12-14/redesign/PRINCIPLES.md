# The redesign's principles (seed, 2026-12-11)

_The maintainer paused the build on 2026-12-11 (after slice 1: the scan guard and the anchor tests, which stay) and
asked for a complete redesign around the principle below. This page is the seed that the scouting lanes work from.
The proposal itself is `REDESIGN.md`; the report for the maintainer is `REPORT.html`. Background: `../design/SPEC.md`
(revision 4, superseded in its layouts, kept in its typing) and `../design_point_frame_tangent.md` (the record)._

## The principle (the maintainer's)

Two levels.

- **Algebraic**: chains of cores with self-consistent shapes. Surgery (segments), addition, scaling, elementwise
  multiplication, coordinates in a frame, the tensor of a tangent, sampling and its transposes, duality (vectors,
  covectors, the pairing). General; needs nothing beyond consistent shapes.
- **Analytic**: metrics and manifolds. It asks more (orthonormal cores, gauged coordinates, boundary legs of size 1,
  minimal ranks) and gives more (inner products as coordinate dots, the Riesz map, projections, retractions with
  guarantees, the exact Hessian).
- **Tools go between**: squashing a boundary, orthogonalization, `t3svd`, the oblique gauge projection.

**Layouts are algebraic; requirements are analytic.** A data structure has the shape the algebraic level gives it,
with no precondition beyond consistent shapes. A requirement is added at the time and place it is needed: on invoking
a function that would give a wrong result without it.

**Segments are added**, not because they are expected to be useful, but because they force the general case into the
open and keep analytic concerns out of the layouts.

**Boundary vectors are arguments of functions, not data of classes.** The classes hold cores, as now. Every function
whose result depends on how a boundary leg is treated takes `left_boundary=` and `right_boundary=`: the default is
the ones vector (closed, as today); `None` is an open boundary (the leg stays a leg of the tensor); an array is that
closing vector. The maintainer's example:

    x.tt_ranks                                                    -> (2, 5, 5, 1)
    x.to_dense().shape                                            -> (10, 11, 12)
    x.to_dense(left_boundary=None, right_boundary=None).shape     -> (2, 10, 11, 12, 1)
    x.to_dense(left_boundary=np.array([3.14, 2.72]), right_boundary=None).shape -> (10, 11, 12, 1)

## The working design that follows (the orchestrating session's; to be confirmed or corrected by the scouting)

1. **Every chain store has one core per site.** A frame is `(D, U, L, R)` with `d` cores in each store, indexed by
   site. The sizes of each basis are given at every one of the `d + 1` bonds (`left_ranks`, `right_ranks` of length
   `d + 1`). Environments live on bonds: `d + 1` entries, the one at the end a sweep starts from being incoming
   boundary data and the one at the far end outgoing. These are today's shapes.
2. **What was wrong today is the content of two slots.** The last left core and the first right core hold "carriers"
   (an orthonormal core times a center, in one array). In the redesign they are genuine cores of the chain (for a
   frame made by orthogonalization: one more step of each sweep), and the point's centers are separate data.
3. **The block chain.** With `S_i` the slot at site `i`, a tangent is `[1 0] · C_0 ⋯ C_(d-1) · [0 1]ᵀ` with
   `C_i = [[L_i, S_i], [0, R_i]]`. A segment is a product of consecutive `C_i`. The pair `[mu, mu_R_dot]` is one
   left environment of this chain started from `[b_left, 0]`; `[nu_L_dot, nu]` one right environment started from
   `[0, b_right]`. With `L = R = G` the block chain is the first-order jet of a T3: the corewise tangent.
4. **Cutting is slicing the stores; joining is concatenating them.** Valid for a T3, a frame, a base point, a tangent
   and a cotangent once every store has a core per site.
5. **`None` means the leg is a leg of the tensor**: `to_dense` keeps it, an inner product contracts it between its
   operands, a sampling map carries it to its output.
6. **The metric functions need each boundary leg to be open or of size 1.** Orthonormal means orthonormal as
   3-tensors, which is right for an open leg. Closing a wide leg with a vector is algebraic and the coordinate metric
   cannot see through it, so a metric function given a wide leg closed by a vector raises (structural) and names the
   tool, `squash_tails(left_boundary=, right_boundary=)`, which contracts the vector into the end core.
7. **Everything typed in revision 4 stands**: base point, cotangent (any array, acting on gauged coordinates), the
   Riesz map on covectors only, `gauged()`, the shared manifold geometry as a class of its own, one geometry object
   for both layers with overload pairs, the local model stating the Newton system with preconditioned CG, the random
   constructors, the corewise classes, the names.
8. **What revision 4 decided about layouts is reopened**: the `d − 1` stores, ranks indexed by site, environments
   with `d` entries, and the five questions of `../design/engine_graph/GRAPH.html`, which were all about the two
   missing cores.
