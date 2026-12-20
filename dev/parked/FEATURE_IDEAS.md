# Feature ideas that surfaced while writing the "How do I ...?" pages

Not planned, not decided. Each came up because a documentation page reached for something the
library does not have. A page documents what the library does; when a task needs a new algorithm,
the page says the library has no function for it and the idea is recorded here instead (Nick,
2026-12-04, on the first entry: "a little much for a documentation page ... more like a new
feature").

## 1. Compress a dense array that does not fit in memory, slab by slab

From the first draft of `docs/howdoi/compress.md` (2026-12-04), removed from the page at Nick's
ruling. The draft program is kept in `dev/parked/slab_compression/compress_slabs.py`.

The method: cut the array into slabs along mode 0; compress each slab with `t3svd_dense`; widen
its mode-0 Tucker core with zeros to the full mode size, so the slab sits in its own rows; add it
to the running total with `+` and round with `t3svd(rtol=...)`.

What the critic established (`dev/archive/howdoi_pages_2026-12-05/reviews/compress/critique_r1.md`, finding 1), with
`eps = sqrt(2d - 1) * rtol` and `K` slabs:

- The slab compressions have errors on disjoint sets of mode-0 indices, so together they are at
  most `eps * ||T||`. The widening with zeros is exact.
- The rounding after each addition adds its own error. Those errors are not orthogonal to the
  earlier ones, so the total guarantee is about `K * eps`, not `eps`. The draft claimed `eps`,
  and its own check printed `False` on a function with a kink at 4 slabs and `rtol = 1e-2`
  (the error was 2.68 `rtol`).
- "The result matches compressing the whole array" often fails.
- Two honest versions: state the `K * eps` guarantee, or round at `rtol / K`.

If this becomes a feature, it wants: a proper error analysis (the bound above is the critic's
argument plus numerics, not a proof), a choice of slab axis and slab size, the intermediate
ranks it reaches before rounding, and a comparison with fitting from samples, which is the
library's existing answer for arrays too large to form.
