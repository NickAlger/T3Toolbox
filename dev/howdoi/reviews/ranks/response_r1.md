# Response, round 1

1. MUST FIX, done. Verified on both exports, seeds 0 to 3: stored non-minimal ranks give a
   non-orthogonal frame silently; minimal ranks give an orthogonal one. Code and table now use
   `align_padded(*x_old.minimal_ranks)`; prose says the old block has the minimal ranks; a new block
   shows the right and the wrong call (prints True / False). Backend `tv_align_padded_frame` is
   commented "old frame's ranks" in code and in the table. Reported in writer_notes (item 7).
2. SHOULD FIX, done. Confirmed the leading blocks differ from `MANIFOLD.frame(x)` for a non-minimal
   `x`. The text now says `T3Frame.padded` reduces `x_old` to minimal ranks first and keeps that frame.
3. MUST FIX, done. Reproduced (default nD=6, rL=4 against nD=8, rL=6 for a point kept at n=8,
   r=6). The uniform section states the default, and a new block shows the mismatch and the fix with
   `level_widths=ufv_frame_widths(uw0.N, uw0.n, uw0.r)`. The backend comment says what `widths` is.
4. SHOULD FIX, done. Confirmed: random points bump every growable rank (seed 1 grows fewer because
   of the minimal-rank cap). Added: "If no edge stands out, every edge grows by one, as far as the
   minimal ranks allow. It returns the current ranks only when ... structure is full, or every edge is
   too ill conditioned (`kappa_guard`)."
5. SHOULD FIX, done. Row linked to the three `t3svd`/`ut3svd` targets; `ut3_svd.ut3svd` added to the
   API reference.
6. CONSIDER, taken. "a seeded orthonormal completion (`seed=`; the same on every call, whatever the
   state of `np.random`)", and one sentence in the uniform section that the two layers' hint-free
   starts differ while the aligned frames agree to `tol`.
7. CONSIDER, taken. The backend section names a lossless `t3svd` as the way to minimal ranks, linked.
8. CONSIDER, taken. Cell now `compute_manifold_dim(shape, n[:, k], r[:, k])`, one call per stack
   element `k`.
9. CONSIDER, taken. The "Lower the ranks" section links to rounding.md#minimal-ranks-after-a-cap.
10. CONSIDER, kept as is: it is the reader's only check that the loop converged, and it is short.

Guard: ok on both exports.
