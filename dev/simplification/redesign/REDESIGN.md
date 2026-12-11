# Redesign proposal: layouts are algebraic, requirements are analytic

_Merged on 2026-12-12 into `../design/SPEC.md` (revision 5), which is the document to build from. This page stays as
the record of the proposal and of the maintainer's twelve decisions. Where the two differ, the specification holds:
the first table of `../design/PLAN.html` says where merging settled something this page left open, and decision 5
below was replaced on 2026-12-12 (`squash_tails` is the contraction on every class; the specification's section 4.2)._

_2026-12-11. A proposal for the maintainer's review; nothing here is built. It is written as a change to
`../design/SPEC.md` (revision 4): that document's typed design stands and is not repeated; its layout decisions are
replaced by sections 2 to 4 below. The principle is in `PRINCIPLES.md`. The evidence is in `scout/`: `K_calculations.md`
(seven numerical checks, scripts in `scout/calc/`), `S1_tensor_classes.md`, `S2_frames_tangents_geometry.md`,
`S3_engine.md`, with a classification of about 1,300 functions in `S1_functions.csv` and `S2_functions.csv`.
**(D)** marks the maintainer's decisions, **(O)** calls of the orchestrating session's for him to confirm, **(K)**,
**(S1)**, **(S2)**, **(S3)** findings of the scouts._

## 0. Decided by the maintainer on 2026-12-12

He answered the twelve decisions of `REPORT.html`: the recommendation in every case. (On decision 5 he first chose
to offer `squash_tails` on all five objects, then returned to the recommendation the same day: the rest is clear,
and the two missing ones are easy to add later.)

| # | Decision |
|---|---|
| 1 | Stores of `d` cores by site; each basis's sizes at `d + 1` bonds; environments at `d + 1` bonds. Reverses call A and the two site-indexing rulings. |
| 2 | A frame holds no centers. Its two end cores are genuine; the same-frame check compares every core. |
| 3 | The base point's datum stays the centers. |
| 4 | Metric and gauge functions take the two boundary arguments: with the default a wide leg raises; `None` is right at any size. |
| 5 | `squash_tails` on a T3 is the contraction; on a base point and on a tangent it returns the object at the closed point's frame. Not offered on a bare frame or a cotangent until needed. |
| 6 | `+`, `−` and products take no boundary arguments; they are operations on chains. |
| 7 | Rank functions take the same two arguments, read for `None` (left to the orchestrating session). |
| 8 | An output's shape may depend on whether a boundary argument is `None`. (Considered and set aside: having the user pass a vector of shape `()`.) |
| 9 | An open leg's axis goes around the value's own axes: left leg before, right leg after. |
| 10 | Cut is `segment(start, stop)`; join is `concatenate`. |
| 11 | The uniform layer stops squashing boundaries inside `+` and `from_t3`. |
| 12 | Sampling a piece with incoming data comes last, or after this arc. |

Where the sections below say **(O)** on these points, read **(D)**.

## 1. The principle and the three kinds of function

**(D)** Layouts are algebraic and general: a data structure asks for nothing beyond self-consistent shapes. A
requirement is added where it is needed: at the function that would give a wrong result without it.

| Kind | What it is | Examples |
|---|---|---|
| algebraic | right for any cores of consistent shapes, any boundary legs, any piece of a chain | sums, products, `to_dense`, `to_t3` of a tangent, sampling and its transposes, the pairing, cut and join, stacking; also the inner product and norm of T3s, which the zipper computes exactly at any boundary |
| analytic | right only with a property | the coordinate metric (`inner`, `norm`, `riesz`, `project_ambient`, `randn`, `project_tied`), `gauged`, `is_gauged`, vector `allclose`, the lift and curvature, rank arithmetic for minimal ranks |
| tool | establishes a property | closing a boundary (`squash_tails`), orthogonalization, `t3svd` and truncation, the oblique gauge projection |

**(S2)** Of 895 functions in the frame, tangent and geometry area: 683 algebraic, 122 analytic, 90 tools.

## 2. Layouts

**(D, reopening revision 4)** Every chain store has one core per site. These are today's shapes.

| Object | Data | Shapes (after the stack) |
|---|---|---|
| T3 | `(B, G)` | `B[i]: (n[i], N[i])`; `G[i]: (r[i], n[i], r[i+1])`; `r` has `d + 1` entries; `r[0]`, `r[d]` are the boundary legs |
| frame | `(D, U, L, R)`, `d` cores each, by site | `D[i]: (nD[i], N[i])`; `L[i]: (rL[i], nD[i], rL[i+1])`; `R[i]: (rR[i], nD[i], rR[i+1])`; `U[i]: (rL[i], nU[i], rR[i+1])` |
| centers, coordinates | `(Vc, Hc)`, `(V, H)` | `(nU[i], N[i])`; `(rL[i], nD[i], rR[i+1])` |
| ranks of a frame | `left_ranks = rL`, `right_ranks = rR`, each `d + 1` long, by bond | the size of each basis at every bond |

- **Each end has two sizes (K-1).** A tangent's own boundary legs are `rL[0]` and `rR[d]`. `rR[0]` and `rL[d]` are
  the outer legs of the first right core and the last left core. With a wide open leg the two bases at a boundary
  bond differ in size (`rL[d] = min(rL[d−1]·nD[d−1], rR[d])`); at boundary size 1 both are 1, or 0 at rank 0.
- **The two end cores.** Today the last left core and the first right core are carriers: an orthonormal core times
  a center in one array. In the redesign they are cores like the others, and the centers are separate data
  (revision 4's base point). For a frame made by orthogonalization they are genuine: one more step of each sweep.
  At boundary size 1 that step is a normalization, `L[d−1] = Hc[d−1] / ‖Hc[d−1]‖`, which also fixes the sign
  **(S2)**. It is always defined; the only freedom is at `x = 0`, where a fixed unit core is used **(K-1, S2)**.
  Padded and aligned starts from zero need the same completion.
- **No output of a whole-chain call reads the two end cores (S3, K-4).** The dot chains multiply them by zero
  incoming data. They exist so that the computation is uniform and so that a chain can be cut and joined.
- **Revision 4's "a frame holds no part of the point" is restated (O):** a frame holds no centers. No core of a frame
  is scaled by the point. With genuine end cores the left chain of a frame, closed, is `x / ‖x‖` **(S2)**; the
  tangent space of a closed chain does not read the cores that make it so.
- **The base point's datum stays the centers (D, 2026-12-09).** Noted, not acted on: with genuine end cores the
  `2d` centers follow from the frame and one boundary center (the norm, at boundary size 1) by the existing zipper
  **(S2)**. That gives `consistency_residual` its meaning and is a possible later saving.
- **Environments live on bonds: `d + 1` entries (O; reverses the ruling of 2026-12-11 that they have `d` entries by
  site).** `mu[i]` is still the left environment of site `i` for `i < d`. `mu[d]` and `nu[0]` are outgoing boundary
  data: a piece's output to its neighbour. The entry at the end a sweep starts from is incoming boundary data.

## 3. Boundary vectors are arguments

**(D)** The classes hold cores. A function whose result depends on how a boundary leg is treated takes
`left_boundary=` and `right_boundary=`: the default is the ones vector; `None` is open; an array is the closing
vector.

**`None` means the leg is a leg of the tensor (O).** `to_dense` keeps it (left leg first, right leg last, as in the
maintainer's example). An inner product contracts it between its operands, which must agree in its size. A sampling
map carries it to its output.

| Family | What the arguments do | Scout |
|---|---|---|
| closing a T3 (`to_dense`, entries, the norm and inner product, and about 85 public functions in all) | the given vector takes the place of the ones. The ones are written by hand on 17 lines; the rest goes through `tt_squash_tails` (24 call sites), which takes the two vectors | S1 |
| `+`, `−`, scaling, elementwise product, `sum_stack` | no arguments. They are operations on chains: a sum is a direct sum of chains. Closed, the sum needs the operands' closing vectors joined end to end, and a product their Kronecker product; with ones for all, that is ones **(K-5)**. Open, a sum's legs are a direct sum | S1, K |
| rank arithmetic (`compute_minimal_ranks` and 16 others) | only whether an end is open matters. The same two arguments, read for `None` **(O)** | S1 |
| truncation and orthogonalization (20 functions) | a closed leg is squashed with its vector first, so the result has boundary size 1; an open leg is kept as a free leg. The end-core steps need care | S1 |
| a tangent's tensor (`to_dense`, `to_t3`), the sampling maps on a tangent | as for a T3, on the legs `rL[0]` and `rR[d]` | S2 |
| the coordinate metric and the gauge (section 5) | each boundary leg must be open or of size 1 | K-6, S2 |
| the sampling engine (section 6) | the boundary vectors are the sweeps' start values | S3 |

## 4. Segments

**(D)** Segments are added so that the general case is in the open.

- **Cut is slicing the stores; join is concatenating them (K-7).** Both are exact for the stores of a T3, a frame,
  a base point, a tangent and a cotangent. A piece is an object of the same class.
- **Names (O).** Join is the existing `TuckerTensorTrain.concatenate`, extended to the other classes. Cut is a new
  method, `segment(start, stop)`, for the sites `start … stop − 1`. `x[i]` is undefined on these classes today, so
  slicing syntax is free if the maintainer prefers it.
- **Properties do not survive a join, and that is the principle at work (K-7).** Two pieces of a tangent gauged
  separately join into a tangent that is not gauged: `gauged()` after joining. The centers of two base points made
  separately are not the centers of the joined point: `is_consistent` says so, and `base_point` of the joined T3
  makes them. Each piece of a base point contains the bond center, so the pieces' tensors overlap there.
- **Uniform (S1).** A join needs a common padded width and masks that agree slot by slot at the seam.
- **A piece's ends are interior bonds**, so its natural boundary is open; the default of ones is a convention there.

## 5. Requirements, at the functions that need them

Revision 4's rule stands: structural problems raise in every mode; numerical properties are checked in safe mode, in
the frontend, where the result would be wrong without them.

| Requirement | Kind | Needed by | State today |
|---|---|---|---|
| orthonormal frame: every core of every store, as a 3-tensor | numerical | the coordinate metric, the Riesz map, `gauged` | checked; the two end slots are exempt today and need not be |
| each boundary leg open or of size 1 | structural | the coordinate metric and the gauge | not stated today; the source of the wrong answers in section 8 |
| gauged coordinates | numerical | nothing in the frontend (`inner` gauges); the bare `coordinate_dot` as a caveat | as revision 4 |
| tied Tucker factors | numerical | the shared geometry | as today |
| minimal ranks | caveat | what a result means | as today |

**Why "open or of size 1" (K-6).** Orthonormal as 3-tensors is the right notion for an open leg: at any leg size
the coordinate dot is the inner product of the open tensors (27.446 on a test frame, against 70.67 for the tensors
closed with ones), and the Riesz map and the oblique projection are right for the open tensor. Closing a wide leg
with a vector is algebraic, and the coordinate metric cannot see through it. So a metric function takes the two
arguments like any other; with the default, a wide leg raises and names the tool; with `None` any size is right
**(O)**.

**Closing a frame is a tool, not a contraction (K-6, S2).** Contracting the vector into the end core keeps the
tensor but breaks orthonormality and the gauge (the coordinate dot is then off by 14% to a factor of 35). So:
`squash_tails(left_boundary, right_boundary)` on a T3 is the contraction, as today. On a base point it returns the
base point of the closed T3; on a tangent, the same vector expressed at that base point's frame. On a bare frame
and on a cotangent it is not offered until it is needed **(O)**. This replaces revision 4's section 3.7 and its
four `squash_tails` methods.

**Functions where the rule fails today and need a fix (S2, K-2):** `tv_project_dense_onto_tangent_space` assumes leg
size 1 and silently returns a wrong shape otherwise; `ufv_lift_factors` assumes the boundary's real slot is slot 0;
the zipper behind the center and lift factors starts from a ones matrix; `project_ambient(method='contraction')` at
an open frame projects `z ⊗ 1 ⊗ 1`.

## 6. The sampling engine

Algebraic throughout. Today's graph, drivers and shapes stay; `../design/engine_graph/GRAPH.md`'s plan (shortened
stores, entries by site, omitted terms, its questions 1 and 5) is no longer needed **(S3)**.

- **Stores:** `D`, `U`, `L`, `R` with `d` cores. The rows that treat the base point as a T3 read a store `G`, made at
  entry as `(L[0], …, L[d−2], Hc[d−1])`: about 18 rows change their reads from `L` to `G`, and the raw direction's
  second element is `G_dot`. `mu` keeps reading `L`, since it is held across queries at one frame **(S3)**.
- **Why not "the left chain with a boundary vector" for the point (S3).** It needs the boundary center, which the
  data does not hold and which can be rebuilt only when the last left core is orthonormal: an analytic requirement
  inside an algebraic function. And it does not serve the curvature rows, whose last block has the last center's
  shape.
- **The point's value:** probe `z[i] = eta[i] · Vc[i]`; apply and entries one closing step through `Hc[d−1]`.
  `centers=` replaces `Vc=`.
- **Boundary data is the block chain's:** a left pair `[left_boundary, 0]` and a right pair `[0, right_boundary]`.
  The vectors are the plain sweeps' start values; the dot and tilde chains start from zero, or from the seed in the
  apply kind.
- **Unused on a closed call:** the outgoing entries `mu[d]`, `nu[0]`, and the two end cores. The drivers do not skip
  them **(O)**: one step in `d`, for a uniform computation.
- **Open legs (S3).** Nothing is ill-defined: values (`z`, `r`, `Jp`, the seeds) gain the legs; the blocks of `g`,
  `JtJp`, `Kp`, and `f`, contract them. Two conventions are the maintainer's: where the leg's axis goes in an
  output (proposed: around the value's own axes, left leg before and right leg after, as in `to_dense`), and which
  side carries the apply kind's seed.
- **Sampling a piece:** incoming data as inputs and outgoing data as outputs are a new capability, close to what
  `HeldVariables` and the start that names a node already do. Proposed for the last slice, or later.
- Still small questions: how the closing step is written (a `close` driver or two steps), and the uniform widths
  when a boundary leg is wider than the other basis's padded width.

## 7. The uniform layer

- Same shapes as today: masks at `d + 1` bonds. A boundary row may have any number of real slots.
- **Analytic requirements that live in the uniform layout today, to move to functions (S1):** the layer keeps
  boundary size 1 by squashing inside `+`, `sum_stack` and `from_t3`; `ut3_norm_orthogonalized` assumes it;
  the orthogonalization assumes the end masks are prefixes. Also in rank arithmetic: `compute_minimal_ranks` fixes the
  ends at 1, so a sum is never minimal.
- Coordinates as bare supercores with the frame's masks, as revision 4.

## 8. Wrong answers found by the scouts

| What | Where | State |
|---|---|---|
| Uniform `norm()` is wrong when the left boundary rank is above 1: 172.64 against a dense norm of 157.56 | `ut3_linalg.py:172`: orthogonalizes first, squashes after | reproduced by the orchestrating session |
| Uniform orthogonalization drops content when an end mask has gaps | `ut3_orthogonalization.py:117, 244, 259`; reachable through the backend's `ut3_add` | scout ran it |
| Center factors, lift factors and the sharing companion are wrong on a frame with boundary legs above 1, by 27% to 160% | the zipper in `fv_center_factors` starts from a ones matrix | scout ran it; latent |
| The dense ambient projection returns a core of the wrong shape on a wide leg | `tv_operations.py:411, 427` | scout ran it |

All four assume a closed boundary of size 1 without saying so.

## 9. Revision 4, statement by statement

| Revision 4 | Status |
|---|---|
| The typed nouns; which methods live where; the three geometries; one geometry object for both layers; the Riesz map on covectors; cotangents as any array; `gauged`, `coordinate_dot`, `pair`; the local model and preconditioned CG; the random constructors; the corewise classes and `pushforward`; the names; what leaves the public surface | stands |
| The frame's left and right stores hold `d − 1` cores, paired by edge | replaced: `d` cores by site |
| Ranks and masks indexed by site, length `d` | replaced: by bond, `d + 1`, one tuple per basis |
| Environments with `d` entries by site; the graph page's five questions | replaced: by bond, `d + 1`; questions 1 and 5 dissolve |
| "A frame holds no part of the point" | restated: a frame holds no centers |
| Section 3.7 and `squash_tails()` on four classes | replaced by section 5 above |
| `T3BasePoint.to_t3()` | stands: `(D, L[0..d−2], Hc[d−1])`, with any boundary arguments |
| `d = 1`: empty stores | gone: one core per store |
| The corewise frame "is not a frame when the point has tails" | gone: `(B, G, G, G)` is a frame, not orthonormal |
| `squash_tails=` removed from the orthogonal representations | replaced by `left_boundary=`, `right_boundary=` |

## 10. Build order

Slice 1 is built. The carriers are again removed in two steps, now for a sharper reason: with the layout unchanged,
any function still reading the point through a carrier would keep running and silently compute at `x / ‖x‖`
(46 such functions, listed in `scout/S2`).

| # | Slice | The independent check |
|---|---|---|
| 1 | Guards and anchors (done). Add anchors for the four wrong answers of section 8, and dense tests with boundary vectors and open legs | marked expected failures until fixed |
| 2 | Boundary vectors on T3s: `tt_squash_tails` and the 17 hand-written lines; the two arguments on about 85 functions, both layers; rank arithmetic by openness; the uniform layer stops squashing; the uniform wrong answers fixed; `segment` and `concatenate` on T3s | plain einsum with given vectors and open legs; cut then join is the identity |
| 3 | The point comes from the centers: every reader of a carrier takes `centers`; the engine's `G` store, `centers=`, the closing step | fill the carriers with junk: nothing changes; every test of a point-reading function at `‖x‖ ≠ 1` |
| 4 | Genuine end cores: one more sweep step, the sign rule, completion at zero and in padded starts; `is_orthogonal` over every core | the anchors; the left chain closed is `x / ‖x‖` |
| 5 | The frontend nouns (revision 4's slice), with `segment` and `concatenate`, the boundary arguments on tangents, and the boundary precondition on the metric functions | the equality audit's sites; the metric against dense for open legs; a wide closed leg raises |
| 6 | The geometries (revision 4's slice) | as revision 4 |
| 7 | The Newton system and the solver (revision 4's slice) | the same iterates as today's optimizers |
| 8 | Corewise (revision 4's slice) | as revision 4 |
| 9 | The engine's boundary: vectors as start values; open legs; sampling a piece | dense; two pieces sampled in turn equal the whole |
| 10 | Names (revision 4's slice) | mechanical |

**The backend folders: no split (D, 2026-12-12).** The maintainer asked whether `backend/algebra/` should be split by
the two levels and, on the finding below, decided against it. Kept here for the record. Scouted in
`scout/S4_folder_split.md`. Splitting `backend/algebra/` by the two levels is feasible, and it does not make the
folder lighter: the distinction cuts cleanly between functions but not between modules. No module is wholly analytic.
The analytic code is about 35 functions and 1,500 of 14,712 lines, in five modules that would each be split
(`tv_operations`, `utv_operations`, `fv_operations`, `ufv_operations`, `sharing`): the gauge and tangent-space
projections, the lift and its factors, the retraction, the shared frame data. The other 22 modules, the tools among
them, are algebraic: algebraic functions call the tools (the T3 norm orthogonalizes first), so the tools cannot sit
above them.

What a split would have bought is a pinned rule, in `tests/test_import_graph.py`: algebraic code never imports analytic
code. The folder order would be `base`, `algebra`, `sampling`, `analytic`, `optimization`, `reference`, with five
wrong-way imports to resolve first (each by moving or reclassifying one function). The variant considered: keep the name
`algebra/` and add `analytic/` (55 files and about 560 lines change; renaming the folder to `algebraic/` as well
would touch 190 files), as one commit that only moves code, with slice 10. Not earlier: the retraction, the lift
factors and the projections change level or signature in slices 3 and 5. Until then each slice records the level of
the functions it touches. If the aim is two lighter folders, the cut that does that is by object: the T3 modules
(about 7,000 lines) against the frame and tangent modules (about 7,700), splitting only `sharing`.

**Size (S2, S3).** Keeping `d` cores per store removes 300 to 450 lines of planned index work and about ten open
decisions, and makes the engine change smaller than the earlier plan. About as much is added: the extra sweep step
(about 30 lines), the boundary arguments (150 to 250 lines in the frame area, plus about 85 functions on the T3
side, most a mechanical swap), and cut and join (100 to 150 lines).
