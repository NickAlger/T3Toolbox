# Response r2: `docs/howdoi/errors.md`

1. SHOULD FIX, done. Row 29 now lists `Cannot multiply: the array has shape` (from `x * X`); row 32
   marks its `Cannot multiply ... (1, ...` as "from `ux * x`". `x * x.to_dense().T` added to the
   "Different shapes or stack shapes" loop, so the message is shown and guarded; identical in all
   four runs (guard ok in all four).
2. CONSIDER, not taken: the frontend section "A tangent vector from a frame and variations" should
   stand on its own for a frontend reader, and the backend block shows the backend route
   (`fv_variation_shapes`); the overlap is a few lines.
Cosmetic: the long joined source line in "Stack T3s of different ranks" is rewrapped.
