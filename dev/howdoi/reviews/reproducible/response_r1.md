# Response r1: docs/howdoi/reproducible.md

1. SHOULD FIX, BLAS stated as fact: reworded as "may differ in the last bits with another BLAS build, processor or thread count, and an SVD may then return its vectors with other signs, or rotated where singular values tie".
2. SHOULD FIX, which numpy stream: "On another machine" now says the `np.random.seed` stream is frozen by numpy's compatibility policy, a `Generator` carries no such promise, so save results that must survive an upgrade. The jax section no longer says "prefer numpy's seed".
3. SHOULD FIX, wrong frame explanation: replaced with your wording (a frame is fixed only up to an orthogonal change of basis on each edge, which depends on the cores it was computed from). Code unchanged.
4. CONSIDER, `x` vs `z`: adopted. The block now rounds twice and prints `zz.allclose(z), zz.corewise_equal(z), same_up_to_sign` (`True False True`, all four runs).
5. SHOULD FIX, comparing tangent vectors: new table row ("Compare a tangent vector from elsewhere": `u.to_t3().allclose(v.to_t3())`, `tv_to_t3`, `utv_to_ut3`, link to checking.md). The frame section now compares through `to_t3` and shows that `moved.allclose(u)` raises ValueError.
6. SHOULD FIX, saving tangents in the backend: the "Keep a result exactly" cells now give `save_core_families` of `x` or of `frame + u`, and `ut3_save` / `ufv_save` for the frame and the variations, each linking to create.md's section.
7. CONSIDER, `*_like`: adopted. `random_orthogonal_like` and `randn_like` are named (and linked) in the seed section's list.
8. SHOULD FIX, mixed sources in the uniform backend program: `draw()` now takes everything from the global state, and one sentence after it gives the generator variant.
9. SHOULD FIX, cuts: dropped the "The sections are ..." sentence (kept the optimizer sentence); merged the first two seed blocks into one `draw()`; cut the `jax.random` block to the pointer plus the version sentence; shortened the machines paragraph; removed both backend save blocks (now table links to create.md). 506 to 469 lines. Most of the remaining length is the table and the API reference.
10. CONSIDER, QR and singular values: QR dropped from that sentence ("an SVD may then return its vectors with other signs, or rotated where singular values tie").

Also: the jax program no longer needs `jax.random`, but it keeps `import jax` (with a comment) so that the guard skips it where jax is missing; otherwise `use_jax=True` warns, falls back to numpy, and the printed output differs.

The guard prints "ok" in all four check runs.
