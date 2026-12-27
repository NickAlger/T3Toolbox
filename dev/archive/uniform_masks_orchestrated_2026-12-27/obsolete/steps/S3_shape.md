# The chain carries its shape (decided 2026-12-26, during step 3)

For whoever builds or briefs the pieces that follow. It amends `PLAN.html`, `STATEMENT.md` and `steps/S3.md` where
they put the real mode sizes in the masks.

## The ruling

The maintainer, 2026-12-26: "Bundling the shape with the plain class seems clearly right to me. Let's move it off the
masks object onto the plain data object. It is a very different sort of thing from the edge masks. It says what the
shape of the actual tensor (embedded in the ambient space; not its cores) is, whereas the edge masks are more of an
internal thing which control the numbers that the tensor contracts to. I'm imagining drawing a black box around the
tensor and only its externally facing edges are sticking out. The size of those modes is public information, while the
internals are more private implementation details, if viewed from a high enough level of abstraction. The boundary
modes are different; those are internal connections to an environment, and the user must tell us what that environment
is. ... Shape goes off the masks and onto the plain data, and mismatched shapes are an error because they point to
tensors in different spaces."

How it came up: a count of where "mask, then call" loses a refusal (`census/D_several_operands.md`,
`reports/MASK_THEN_CALL.html`) showed that the traps sit on two kinds of edge only, the mode edges and the boundary
legs. The real mode sizes are static integers and their mismatches are the ordinary mistakes (two tensors of different
shape; an index of -1); the legs are data and their mismatches are unusual.

## The objects

| Object | Backend form | What it is |
|---|---|---|
| A uniform T3 (a chain) | `cores = (tucker_supercore, tt_supercore, shape)` | Arrays `(d,)+C+(n, N)` and `(d,)+C+(r, n, r)`, and `shape = (N[0], ..., N[d-1])`, static integers with `N[i] <= N`: the shape of the tensor. |
| Its masks | `masks = (tucker_edge_mask, tt_edge_mask)` | Booleans `(d,)+C+(n,)` and `(d+1,)+C+(r,)`: the real slots of the internal edges, the two legs among them. Data only: nothing static in it. The same layout as the edge weights. |
| A uniform frame | `(D, U, L, R, shape)` | The four stores and the shape. |
| A frame's masks | `(down, up, left, right)` | As today, without `shape`. |

The frontend classes already hold `shape` beside their masks, so a frontend user sees no change.

## Rules

| # | Rule | Reason |
|---|---|---|
| S1 | `shape` is static structure: a tuple of integers, never traced, never read from an array's values. It is part of a compiled program's key, as the widths are. | It never changes in a fit; ranks do. |
| S2 | **Shape mismatches are structural errors, raised by the bare functions in every mode** (under `jit` too): operands that must be tensors in one space have equal `shape` (`inner`, `allclose`, `direct_sum`, `stack`, a point and its directions, a T3 and a frame); an index of `entries` is within the real mode sizes, a negative one counting from the real end. | "Mismatched shapes are an error because they point to tensors in different spaces." |
| S3 | **The mode axis.** A function of the chain reads every array with a mode axis (a Tucker supercore, a frame's down store, the `V` coordinates, the Tucker part of a direction, data on the mode edge) through `shape`, with one helper and a static mask. What is stored past a real mode size is junk: it can be anything, and when it is finite no real output depends on it. **Nothing is promised about what a function leaves there, and nothing checks it, cleans it or requires anything of it.** If it is nan or inf and something then misbehaves, that is the caller's. | The maintainer, 2026-12-26, on the first wording of this rule (which said "has to be finite" and "a result is zero there"): "Forcing junk to be finite is a neverending headache that has caused us considerable problems in the past trying to enforce. There are lots of traps with this. Trying to control the junk slots beyond the seam of a function is a fools errand. Data in the junk slots can be anything. If it is nan and that causes unexpected behavior like a tensor not being equal to itself, then that is the user's problem; they are responsible for making sure the inputs are finite." His ruling of 2026-12-23 stands with it: finite junk that changes a real output is a bug. |
| S4 | `to_dense` returns the tensor, of shape `shape`. It has no `shape=` argument. | The object knows its shape. |
| S5 | What the operations do to `shape`: `reverse` reverses it, `segment` slices it, `concatenate` joins the pieces' shapes, `widened(N=)` changes storage only, `direct_sum` and `stack` need equal shapes and keep them. | The shape is the tensor's. |
| S6 | **The sampling engine knows `shape` again**, through the chain or the frame it is given. An index is brought into range inside `entries`; data and weights on the mode edge are read through `shape` inside the engine, chunk by chunk as before piece 3c, so the caller copies nothing. `fit_variables` masks by the rank masks only. The rank masks stay out of the engine and out of its program keys. | S2, S3; and it removes the copy of the data that piece 3c introduced. |
| S7 | A function of masks takes and returns `(tucker_edge_mask, tt_edge_mask)` and knows no shape. Where two legs meet, the comparison of real slots (`ut3_require_same_slots`) is a precondition the masking caller checks; that is unchanged. | The masks are internal and are data. |
| S8 | "Every slot real" now speaks of the rank slots. On the mode axis the bare chain is the case `shape = (N, ..., N)`. | |

## What it changes in what is built

| Piece | Change |
|---|---|
| 3a | `cores` gains `shape`; the six functions of masks lose it. `ut3_stack` compares shapes itself again. |
| 3b, 3c | The wrappers pass the chain with its shape; the engine reads `shape` from it (`frame_shape` is the real shape again); `uniform_index` moves back inside; the masking of `y`, of a full weight and of the index leaves `fit_variables`. |
| 3d | `ut3_to_dense` loses `shape=`; the direct sums compare shapes; `_widen_modes` is storage only. |
| 3e, 3f | The Tucker supercores are read through `shape` where two operands meet on the mode axis; equal shapes are required. |
| Tests | The dense table compares with dense tensors of `shape`; new rows: finite junk past a real mode size changes no real output (no test puts nan or inf there, and none asserts what a function leaves there); a shape mismatch raises from the bare function, also under `jit`; `entries` with a negative index. |
| Docs | The changelog entries of step 3 for the raw backend; `docs/boundary_legs.md` and the how-do-I programs that pass `shape=` or a masks triple. |

## Not changed by this

The boundary legs, width as storage, the tangent's chain, no sum on the uniform layer, the tiers. That masks fit is a
precondition handled as the numerical ones are (decided the same day) now speaks of the rank masks and the legs only.
