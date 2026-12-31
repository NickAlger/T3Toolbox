# Why uniform orthogonalization is SVD-based

For someone changing an orthogonalization on the uniform layer, or building frame masks: someone who
might reach for a QR because it is cheaper, or build the masks some other way.

**The short answer.** After orthogonalization the masks are prefixes, `[0, rank)`, built from the
ranks alone. They are right only if the orthogonalization puts the real content in the leading slots
of each padded core. An SVD does that for any input; a QR does not. So the orthogonalizations are
SVD-based, and the masks are computed from the ranks (in `ufv_conversions.ut3_orthogonal_representations`
and the sweeps' rank recurrences), not read off the supercores' contents. The two boundary legs are no
basis of the chain's own, so no sweep touches them: they keep the input's masks, gaps included.

## The contract

`ufv_make_frame_masks` builds each mask as `arange(pad) < rank` (`common.prefix_mask`) and never
looks at the cores. The masks are therefore correct exactly when the orthogonalization places the
rank-many real columns in the leading slots `[0, rank)`. (Prefix is the canonical form; arithmetic
can make masks gappy, [`../uniform_masks_vs_ranks.md`](../uniform_masks_vs_ranks.md).)

## Why an SVD delivers it and a QR does not

Each orthogonalization step factors a core `B = U·(S Vᵀ)`, keeps the orthonormal `U` as the frame
core, and pushes `S Vᵀ` into the neighbour. It does so in two SVDs: one of `B` with its columns brought to one size,
whose remainder is then accurate column by column, and one of that small remainder, which turns the basis into the
singular basis of `B` (`linalg._orthonormal_and_remainder`).

- **An SVD sorts the singular values in decreasing order**, so the real content lands in the
  leading columns of `U` however the rank deficiency is arranged inside `B`. The zero-σ columns go
  to the trailing slots. The prefix mask is right, and the same at every call, since the order
  depends on the rank and not on where the deficiency sits.
- **A QR leaves `Q` in the order of the input columns**, not of importance, and puts the rank
  deficiency into `R`. When a column depends on earlier ones (which a sweep cannot rule out), the
  zero pivot falls in the middle, and a prefix mask drops real content.

  A column-pivoted QR could put the content first, but its pivot order depends on the data: a mask
  built from the ranks cannot follow it, and the order could change from run to run.

A rank-2 matrix whose dependence is internal, columns `[c1, c1, c2, c2]`:

```python
>>> import numpy as np
>>> rng = np.random.default_rng(0)
>>> c1, c2 = rng.standard_normal((2, 5))
>>> M = np.stack([c1, c1, c2, c2], axis=1)
>>> U, s, Vt = np.linalg.svd(M, full_matrices=False)
>>> print(s > 1e-12)                                     # the nonzero singular values come first
[ True  True False False]
>>> print(np.allclose(M, U[:, :2] @ (s[:2, None] * Vt[:2])))
True
>>> Q, R = np.linalg.qr(M)
>>> print(np.abs(np.diag(R)) > 1e-12)                    # the zero pivot is at position 1
[ True False  True False]
>>> print(np.allclose(M, Q[:, :2] @ R[:2]))              # the prefix of Q drops real content
False

```

## What the design gets from the SVD

1. **Correctness**: the real content sits in the masked prefix, for any input.
2. **Determinism**: at a fixed rank the masks are the same every time. An optimization loop
   re-orthogonalizes at every step, and the masks come out identical, so they are loop-invariant
   and nothing recompiles ([`uniform_pytree_composition.md`](uniform_pytree_composition.md)). Under
   a pivoted QR they could shift at every step, and every step would recompile.

## The completion at zero singular values

When the structural rank exceeds the numerical rank, the SVD fills the prefix with orthonormal
vectors at the zero-σ slots. This is wanted: it is how a rank-deficient frame leaves its stratum.
The completion vectors are not unique, but they are traced data, not part of the `jit` cache key,
so their variation costs nothing.

For the masks to mark them real, though, they have to lie on the real slots, and a plain SVD does not
promise that: the zero-σ subspace contains the pad coordinates, and LAPACK may put the completion
there, where the masks erase it. A tangent direction is then lost without an error. So every SVD in
the uniform sweeps that keeps its basis is `backend.base.linalg.pad_safe_svd`. It takes the masks as
data and keeps the completion on the real rows, so the prefix property and the real-support
property come from the same mechanism. It is deterministic, and one `jit` compile covers every mask
pattern.

## Where it is in the code

The SVDs are in `backend/algebra/ut3_orthogonalization.py` and `backend/algebra/t3_orthogonalization.py`.
The step functions are `t3_{down,up,left,right}_svd_*`, over `linalg.*_svd_pair`. The steps of the sweeps that
only orthogonalize go through `linalg._orthonormal_and_remainder`. The uniform sites
that know the masks call `pad_safe_svd`; the rest call `xnp.linalg.svd`. The derivation of the
pad-safe SVD is [`../pad_safe_svd.tex`](../pad_safe_svd.tex) (and its pdf).

No orthogonalization uses a QR in the sense above. `pad_safe_svd` uses a Householder QR inside (with
the pads permuted to the trailing pivots), but what it returns is an SVD's: sorted σ, content in the
prefix. One QR is used as such, and it is not an orthogonalization: the seeded completion of the
hint-free augmented frame (`backend.base.linalg.pad_safe_pinned_completion`), whose convention is set
by the order of the seeds, which an SVD would not keep
([`augmented_frame_internals.md`](augmented_frame_internals.md)).
