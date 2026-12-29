# The uniform equivalence contract

> **This page describes an earlier design and is being replaced.** It defines the uniform layer by the ragged one. That no longer
> holds: the uniform layer (`t3toolbox.uniform`) is defined on its own, with masks held apart from the arrays. What the page says
> about padding, packed vectors, the pad-safe SVD and rank-deficient points still holds. The equivalence as a definition does not.

> The governing correctness principle for the uniform T3 layer, and the most important of the uniform
> design notes: what `UniformTuckerTensorTrain` *is* (a faster representation of ragged T3s, nothing
> more), and what "correct" means for every uniform operation. (How the contract drives the masking schedule is contributor material:
> [`contributor/uniform_internals.md`](contributor/uniform_internals.md).)

---

## The contract

> A `UniformTuckerTensorTrain` is a faster representation of (a stack of) ragged Tucker tensor trains.
> For every operation with a ragged counterpart,
>
> ```
> to_uniform → op_uniform → to_ragged   ==   op_ragged
> ```
>
> **on the masked ("real") parts only.** The padded parts are junk, explicitly don't-care.

That is the whole thing. The uniform layer exists for GPU efficiency and `jit` (no loop unrolling;
[when it is the faster choice](howdoi/ragged_uniform.md#which-is-faster), and when ragged is); it
introduces **no new semantics**. Anything a uniform op produces in the real blocks must match what the
ragged op would have produced; anything in the padding is free.

It holds element-wise in the stacked/variety case too (`docs/uniform_ranks_and_varieties.md`): a
varying-rank stack has no single ragged T3, but `to_uniform(tree of ragged T3s) → op → to_ragged` still
equals the tree of per-element ragged results. So the contract and the determinantal-variety view are
fully compatible — "faster ragged" is exactly "a batch of points moved the same way the ragged op would
move each one."

The contract holds on **non-minimal-rank input too**: a uniform op does whatever the ragged op does
there (see the contributor notes for how that case is pinned down and tested).

## Gauge-carrying operations

Operations whose output includes a **choice of orthonormal basis** — the orthogonalization sweeps,
`t3svd`, and the frame construction built on them — satisfy the contract **up to gauge**: the uniform
result spans the same subspaces, carries the same singular values, and represents the same tensor as
the ragged result, but the basis vectors themselves may differ by the SVD's inherent gauge freedom
(column signs; rotations within an equal-σ cluster; the choice of null-space completion at a
numerically rank-deficient point). Everything gauge-invariant matches exactly, element-wise:
`to_dense`, objectives, gradient and residual norms, optimizer trajectories, retracted points —
**at a numerically full-rank point**. The qualifier is load-bearing; see the next subsection.

### The full-rank qualifier (measured 2026-08-27)

At a numerically **rank-deficient** point the completion directions are a genuine *choice*, and the two
layers are **required** to choose differently — ragged takes whatever LAPACK returns, the uniform sweep
must exclude the padded slots (`pad_safe_svd`). So their spans legitimately differ, the tangent space
at such a point differs with them, and *anything downstream of the tangent space* — the Newton
direction, the retracted point, the whole trajectory — differs too. `retract` is additionally **not
first-order accurate** there (`numerical_contracts.md`), so the step is not even faithful to whichever
tangent space was chosen.

Measured on a fixed-rank fit, same problem, same ranks, same Newton budget, both backends, varying
only the start (T3Polynomial `scripts/x01_backend_divergence_probe.py`), compared on the
gauge-invariant per-iteration objective:

| start | agreement after 1 Newton step | after 11 |
|---|---|---|
| numerically full rank | `0.0e+00` | `7.0e-10` |
| rank-deficient (zero-padded) | `3.1e-04` | `5.6e-01` |

Nine orders of magnitude, from the start's numerical rank alone. `uniform` and `uniform_jax` agree
with each other throughout, so this is the ragged/uniform seam, not a jax effect; and
neither layer is systematically better, which is what an arbitrary-but-valid choice looks like.

**Why this matters more than it sounds:** a zero-padded `resize` warm start *is* rank-deficient, so
**every level of a rank continuation begins at exactly such a point** — the library's headline use
case. Read the element-wise claim above as holding within a level once the iterates leave the
deficient start, not across a continuation. It is not a defect in either layer: in exact arithmetic
the two would still differ there, because the completion is a choice and the layers must make it
differently.

**Consequence for testing.** Cross-representation equality tests must either start from a numerically
full-rank point, or compare only quantities that survive a different completion — never per-iteration
trajectories seeded from a zero-padded warm start.

Until 2026-08 the uniform frame happened to match ragged **bitwise**, because both layers fed the same
matrices to the same LAPACK kernel. That was never the contract, and it could not survive the pad-safe SVD fix (2026.2.0):
at a numerically rank-deficient point LAPACK's null-space completion may live in the *padded* slots, so
the uniform sweep MUST choose a different — real-supported — completion there
(`backend.base.linalg.pad_safe_svd`, derived in [`pad_safe_svd.tex`](pad_safe_svd.tex); the sweep is
still fully deterministic: the same input always produces the same frame). At such a point the completion directions are a *choice* in both layers, so even their
spans legitimately differ; at a numerically full-rank point the spans coincide and only the gauge
differs.

When comparing ragged and uniform results across the seam, compare gauge-invariant quantities (norms,
matched inner products, dense tensors, projectors `UᵀU`), or transport coordinates through the ambient
embedding (`T3Tangent.to_t3` → `utv_project_ut3_onto_tangent_space`) — never compare gauge-carrying
cores entrywise across representations.

## The vector I/O boundary — one form per layer

The sampling ops (`probe` / `apply` / `entries` and their derivatives) take mode-**vectors** across the
ragged/uniform seam, and `probe` returns them too. **The container is the form**: a tuple or a list of `d`
arrays is ragged, one array (its mode axis first, every mode zero-padded to the common width `N`) is packed.
The ragged layer takes the ragged form, the uniform layer the packed one, in the backend and in the frontend
(where the packed form is a `PackedVectors`, the array with its mode sizes); neither converts for its caller.

Here the contract holds *after unpacking*: `unpack(op_uniform(pack(v))) == op_ragged(v)`, equivalently
`op_uniform(pack(v)) == pack(op_ragged(v))`, up to zero coefficients on the jet axes of input jets whose jet
sizes differ by mode (the same polynomial).

So the contract is not weakened — it attaches to whichever form crossed the boundary. The packed form is
the **inner-loop path** (the optimizer keeps probe residuals packed end-to-end — no per-matvec
unpack/repack, and `d` stays a single scan-able axis rather than a Python list). A backend user packs once
with `packing.pack_vectors` / `pack_index` (the width `sampling_variables.frame_padded_width`) and unpacks a
probe result with `unpack_vectors`.

**The padding convention is a prefix**, and it is *not* obvious (internal rank edge-vectors scatter; only
the mode/shape padding is a prefix): real data sits in `[0:Ni]`, zeros in `[Ni:N]`, keyed on the `shape`
ints — no mask needed. `pack`/`unpack` encode exactly this, so packed reductions (e.g. a sum of squares
over a packed array) are correct because the padding is inert zeros.

**What is stored in the padding is not part of the object.** Nothing is required of it: whoever needs the
real entries reads through the masks, or, in a packed array, up to each mode's size. If it is `nan` or `inf`
and something then misbehaves (a tensor not equal to itself, a comparison of whole arrays, a mask applied by
multiplication, `0 × NaN = NaN`), that is the caller's to avoid. It is never used to infer a shape: packed
vectors always travel with their shape information.

## Honest scope and limits

- **Only user-facing ops with ragged twins are bound by the contract.** The masking/padding plumbing
  (`ut3_make_masks`, `ut3_apply_masks`, pack/unpack) is uniform-only — it is the machinery that
  *makes* the contract hold, not something the contract constrains.
- **The uniform layer mirrors only the shape-stable subset of ragged ops.** `rtol`/`atol` truncation has
  no uniform counterpart (data-dependent shapes would break uniformity/`jit`); uniform truncates via
  **max-rank masks**. So the SVD form of the contract is `ut3svd(max-rank mask) == t3svd(max_ranks)`, not
  the `rtol`/`atol` path. This is a deliberate narrowing, not a gap (`docs/uniform_ranks_and_varieties.md`).
  Relatedly, rank-changing ops (e.g. `ut3svd`) move to the **minimal *structural* ranks** (computable
  from shape + rank structure → static, jit-safe; they only ever shrink), never the **numerical** rank
  (value-dependent, would break `jit` — it is the forbidden `rtol=0`).
- **The contract says nothing about the junk** — only the masked real parts are meaningful.
- **Orthogonalization at reduced numerical rank completes the prefix with *arbitrary* orthonormal
  vectors.** When a slot's structural rank exceeds its numerical rank, the extra prefix columns are
  legitimate-but-arbitrary orthonormal directions (deterministic per run, not meaningful data) —
  visible in outputs, and expected.
- **The shared-factor companion is exact for a frame built by either layer, or converted between
  them.** `ufv_shared_frame_data` builds the centers from the zipper of the masked stored chains (no
  SVD), so nothing depends on which layer's SVD built the frame. (Before 2026-08-22 it re-swept the
  supercores *as stored* and was guaranteed only for frames the uniform layer built; the cross-layer
  route was silently wrong. See `docs/contributor/sharing_internals.md`.)

See also `docs/uniform_ranks_and_varieties.md`, `docs/uniform_supercore_layout.md`,
`docs/uniform_masks_vs_ranks.md`, `docs/contributor/uniform_pytree_composition.md`.
