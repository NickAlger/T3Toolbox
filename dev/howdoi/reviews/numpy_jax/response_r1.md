# Response r1

All four guard runs print "ok": {t3toolbox env (jax 0.10), tttt env (jax 0.4.30)} x {main, branch}.

1. MUST FIX, vmap on jax 0.4.30: fixed. The page now teaches mapping over `.data` and building the object inside (`jax.vmap(lambda d: t3t.TuckerTensorTrain(*d).norm())(xs.data)`; tangents: `T3Variations(*vd)` from `us.variations.data`). A clause says `jax.vmap(f)(xs)` fails on older jax such as 0.4.30. The uniform-stack failure now catches `Exception` and prints "vmap over a uniform stack fails", because the error type may differ between jax versions. Added to writer_notes.
2. SHOULD FIX, Batch row: the cell now reads "the stack, or `jax.vmap` over `.data`, ragged only". The tangent paragraph says the close-over-the-frame pattern is for ragged tangents, and that a uniform tangent stack uses the stack.
3. SHOULD FIX, uniform conversion: changed to `tuple(to_jax(a) for a in x[:-2]) + x[-2:]` (and `np.asarray` for numpy), in the table and the program. The prose names the frame layout too.
4. SHOULD FIX, precision: now "about `1e-7` to `1e-5`, depending on the operation", matching checking.md.
5. SHOULD FIX, self-comparison: the jitted result is now compared with the eager `(x + y).t3svd(...)`.
6. CONSIDER, non-static cap error: added a try/except that prints the `TypeError` message. It is the same on both jax versions.
7. CONSIDER, `(frame, variations)`: now `(frame.data, variations.data)`.
8. CONSIDER, compiled-in structure: the intro now lists shape, ranks, stack shape, dtype and the uniform padded sizes. The numpy example now passes numpy float64 inputs and prints that no new compilation happened (`len(traces) == n`).
9. CONSIDER, predicates: `is_jax_ndarray(a)` is in the table row, and `backend.common.jax_available` is in the jax-absent sentence. Neither is linked: one is a lambda, the other a module flag.
