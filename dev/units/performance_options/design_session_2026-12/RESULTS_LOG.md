# GPU session log (pod: 4 x A100 80 GB, jax 0.10.2, started 2026-12-24 01:15 UTC)

Raw results: `results.tar.gz` (unpack it; the file names below are inside). Tables: `harness/pivot.py`. Times are
microseconds per sample of one operation, float64, uniform layout, one A100, unless said. `(r, n)` = interior TT rank,
Tucker rank; base case `d=8, N=256, n=16, r=32, order [2], apply`. Written as results arrive; later entries may
correct earlier ones.

## Setup

- The harness's check on the GPUs: all float64 groups pass (sharded over four A100s included). The three float32
  groups differ between plans by up to 8e-4.
- **Cause: TF32.** jax's default lets the A100 run float32 matrix products in TF32: a plain matmul is 2.8e-4 off
  float64; with `jax_default_matmul_precision='highest'` it is 3.9e-7. `newton_cg(use_jit=True)` converts to jax, and
  without x64 that is float32, so a default jitted fit on an A100 runs at three to four digits.

## E2: which pair first (Gauss-Newton product, chunk 4096)

| (r, n), order | default (jax: fewest flops) | flops | small | core_last | core_with_largest | core_with_smallest | best |
|---|---|---|---|---|---|---|---|
| (128, 16), [2] | 16.0 | 16.0 | 12.4 | 11.8 | 12.4 | 15.1 | 11.8 |
| (128, 16), [] | 2.54 | 3.06 | 3.08 | 3.81 | 3.07 | 9.63 | 2.54 |
| (128, 8), [2] | 15.7 | 15.6 | 7.02 | 8.07 | 7.01 | 13.0 | 7.01 |
| (128, 8), [] | 1.64 | 1.63 | 1.64 | 2.99 | 1.63 | 9.19 | 1.63 |
| (16, 128), [2] | 1.99 | 1.98 | 1.98 | 4.64 | 3.55 | 6.23 | 1.98 |
| (16, 128), [] | 0.911 | 0.883 | 1.04 | 1.45 | 1.01 | 2.07 | 0.883 |
| (32, 16), [2] | 2.68 | 2.68 | 2.68 | 1.94 | 2.56 | 3.03 | 1.94 |
| (32, 16), [] | 0.593 | 0.659 | 0.655 | 0.648 | 0.658 | 0.972 | 0.593 |

Worst case against the best rule of the row: small 1.38, core_with_largest 1.79, flops 2.23, default 2.24,
core_last 2.34. The same picture for `fg` and for probe. **Fewest flops loses by 2.2x with jets at large TT rank; no
rule wins everywhere.** The carried jet (E2c) makes no difference with one direction (the optimizers' case).

## E1: one level of chunking (Gauss-Newton product)

Time per sample falls with the chunk up to 16384 and beyond at small and medium ranks and flattens near 4096 at
`r = 128`: base 6.36 (256), 3.17 (1024), 2.71 (4096), 1.48 (16384); `(128, 16)` 33.1, 18.1, 16.0, 15.6; order `[]`
base 3.31, 1.17, 0.593, 0.468, 0.41 (65536). In each case the flat part starts where scratch is about 1 to 2 GB.
XLA's scratch is affine in the chunk (a fixed part plus a slope): `(128, 16)` 1.27e6 bytes per sample at 256, 2.8e5
at 4096, 2.62e5 at 16384; base 1.5e5, 1.32e5, 1.28e5, then 7.18e4 at 16384 (a drop in both time and scratch between
4096 and 16384 at medium ranks with jets: unexplained, follow-up F1n).

## E1b: two levels (sweeps on a chunk of 16384, block readouts on sub-chunks of 4096 or 1024)

No gain. Gauss-Newton product, `(128, 16)`: 15.8 and 16.8 against 15.3 for one level at 16384; scratch per sample of
the outer chunk 3.08e5 against 2.62e5 (more, not less). Base: 1.62 and 1.94 against 1.48; 8.2e4 against 7.18e4. For
the gradient scratch is about 12% lower at about 6% more time. In today's engine the sweeps need as much scratch as
the readouts. (The split is the one the engine's public variables allow; see `../PLAN.md`.)

## E3: products of jets by loop or scan (apply kind)

At orders [2], [4], [8] the two forms are the same program (235 equations each, the same time and scratch): with a
line as input the apply kind has no product of two full jets, so the knob does nothing there. At order [1], where the
leaf is full, the loop is faster: `fg` 0.87 against 1.27, `gn` 1.70 against 2.40 (base); 8.6 against 11.6 at `r = 128`.
The probe kind is the one with full products: follow-up. Time grows little with the order: `gn` base 2.68 ([2]),
2.89 ([4]), 3.16 ([8]).

## E4: per-site maps one site at a time or all at once (uniform)

All at once is faster everywhere, 1.2x to 2x (most at small ranks and small chunks: `r = 8, d = 16`, chunk 1024, `fg`
2.05 to 1.01; base `gn` at 16384, 1.47 to 1.24), for 1.3x to 1.8x the scratch (base at 16384: 7.2e4 to 1.29e5 bytes per
sample). Not `d` times the scratch: only the maps are vectorized, and the sweeps dominate.

## E5: ragged against uniform (base ranks, chunk 4096, each one compiled program)

| op, d, order | ragged us | uniform us | ragged compile s | uniform compile s | ragged equations | uniform equations |
|---|---|---|---|---|---|---|
| gn, 4, [2] | 0.37 | 1.32 | 3.1 | 2.1 | 371 | 235 |
| gn, 8, [2] | 1.46 | 2.68 | 2.7 | 1.6 | 743 | 235 |
| gn, 16, [2] | 3.64 | 6.09 | 3.9 | 1.5 | 1490 | 235 |
| gn, 16, [] | 0.77 | 1.20 | 2.3 | 1.2 | 377 | 123 |
| fg, 4, [2] | 0.25 | 0.71 | 2.0 | 2.6 | 252 | 178 |
| fg, 16, [2] | 2.27 | 2.97 | 3.3 | 2.1 | 984 | 178 |

**Ragged ran faster than uniform in every case, 1.3x to 3.6x**, most at small `d` where the end bonds (true rank 1,
16, padded to 32) are most of the chain. Compiling one ragged program took 2 to 4 s against 1.2 to 2.7 s, though its
program is up to 6 times longer. Not yet covered: larger `d`, larger chunks, uniform with sites at once, exact
products (follow-up F5). A rank ladder is a separate matter: ragged recompiles at every rank change, uniform at fixed
padded widths need not.

## E7: float32 against float64 (apply, base ranks; largest relative error of the outputs)

| | d = 4 | d = 8 | d = 16 | d = 32 |
|---|---|---|---|---|
| `fg`, true float32 (`highest`) | 2e-7 | 2e-7 to 5e-7 | 4e-7 to 2e-6 | 1e-6 to 3e-6 |
| `gn`, true float32 | 3e-7 to 8e-7 | 6e-7 to 2e-6 | 1e-6 to 3e-6 | 2e-6 to 6e-6 |
| `fg`, default (TF32) | 4e-4 | 5e-4 | 1e-3 | 3e-3 to 5e-3 |
| `gn`, default (TF32) | 7e-4 to 1e-3 | 1.4e-3 | 3e-3 to 4e-3 | 4e-3 to 6e-3 |

The error grows about tenfold from `d = 4` to `d = 32` and does not grow with the jet order (orders 0, 2, 4, 8) on
these problems. They are well conditioned (orthonormal frames, unit-norm samples), so this is a floor, not what an
ill-conditioned fit would see.

## First pass complete: 847 one-GPU cases, no failures (02:45 UTC)

## E7t: float32 speed (Gauss-Newton product)

| (r, n), chunk | float64 | true float32 (`highest`) | default (TF32) |
|---|---|---|---|
| (128, 16), 4096 | 16.0 | 8.62 | 8.10 |
| (32, 16), 4096 | 2.71 | 1.58 | 1.28 |
| (16, 128), 4096 | 1.99 | 1.49 | 0.92 |
| probe (32, 16), 4096 | 7.07 | 4.52 | 3.48 |

True float32 is 1.3x to 1.9x faster than float64 (and half the memory). TF32 adds 5 to 20% more in most cases (38% in
the Tucker-heavy one) for three digits lost.

## E9: held or recomputed (Gauss-Newton product)

| | plain sweeps held | nothing held | extra |
|---|---|---|---|
| apply (128, 16), 16384 | 15.5 | 18.1 | 17% |
| apply base, 16384 | 1.48 | 1.75 | 18% |
| probe base, 16384 | 4.56 | 5.27 | 16% |
| entries base, 16384 | 0.392 | 0.461 | 18% |

Recomputing the plain sweeps in every product costs 15 to 18% more time. That is the price of keeping nothing sized
by the whole sample stack.

## E10: padded widths above the true ranks (`fg`, chunk 4096; true TT rank r, Tucker rank r / 2)

| true r | padded to r | 1.25 r | 1.5 r | 2 r |
|---|---|---|---|---|
| 16 | 0.59 | 0.83 | 0.97 | 1.47 |
| 32 | 1.46 | 2.22 | 2.34 | 3.66 |
| 64 | 3.67 | 5.88 | 8.10 | 14.0 |

A padded problem costs what a true problem of the padded size costs (true 32: 1.46; 16 padded to 32: 1.47). Doubling
the widths costs 2.5x at small ranks (where the GPU is not yet busy at this chunk) and 3.8x at 64 to 128.

## E6: XLA's memory figures against the real peak (preallocation off, one case per process)

Wherever the operation set the process's peak (the peak is above what was already allocated before it), the peak is
the sum of XLA's three figures (scratch + arguments + outputs) to within 1 to 7%:

| case | XLA scratch + arguments + outputs (GB) | real peak (GB) |
|---|---|---|
| apply (128, 16), gn, chunk 16384 | 4.00 + 3.67 + 0.02 = 7.69 | 7.84 |
| apply (128, 16), build, 16384 | 2.57 + 2.03 + 1.63 = 6.23 | 6.26 |
| apply (128, 16), fg, 16384 | 3.70 + 2.06 + 0.02 = 5.78 | 6.19 |
| probe base, fg, 16384 | 2.48 + 2.50 = 4.98 | 5.01 |
| probe base, build, 16384 | 0.90 + 2.50 + 2.03 = 5.43 | 5.50 |

So peak = the arrays alive on the device + XLA's scratch for the program, and XLA's scratch figure can be trusted on
this GPU. (Arrays on the device that the program does not read still count towards the peak: probe gn.)

## S: step-level timings, first 50 problems (float64 jax, A100)

The slowest first pair over the fastest: median 3.2x, largest 24x. At order 0, r = n = 32, the three pairs have the
same flops and the same intermediate size and take 3.17, 1.49 and 2.69 ms: the fastest is the one that multiplies the
two sample operands first (no sum, batched over the samples) and then does one matrix product with the core; the
other two end in a contraction batched over the samples. So the kind of contraction matters, beyond flops and size.

## F1n, F1: the chunk size where throughput levels off (N = 64, Gauss-Newton product)

The drop between chunks of 4096 and 16384 at medium ranks with jets is the chunk size, not the number of chunks: at
16384, 1.35 us with 2, 4, 8 or 16 chunks; at 4096, 2.59 with 2 to 64. Scratch per sample halves (9.46e4 to 4.72e4)
with the same traced program (235 equations): something in XLA's compilation changes with the size. Cause not yet
found (`harness/hlo_ops.py` is ready for it).

| (r, n), order | 4096 | 16384 | 65536 | 262144 | 524288 | scratch per sample |
|---|---|---|---|---|---|---|
| (8, 8), [] | 0.228 | 0.112 | 0.088 | 0.079 | 0.077 | 9.6e3 |
| (8, 8), [2] | 0.479 | 0.286 | 0.264 | 0.205 | 0.203 | 2.2e4, then 1.9e4 |
| (32, 16), [] | 0.567 | 0.410 | 0.355 | 0.328 | 0.320 | 2.7e4 |
| (32, 16), [2] | 2.60 | 1.35 | 1.26 | 1.22 | | 4.7e4 from 16384 |
| (128, 16), [] | 2.52 | 2.18 | 2.05 | | | 8.3e4 |

Within 10% of the best is reached where the scratch is about 1 to 3 GB, at every rank tried. So on a card of tens of
GB the chunk that keeps the GPU busy always fits, and what competes for memory is the data and the held variables,
which grow with the whole sample stack.

## S: step-level timings, complete for float64 jax on the A100 (135 problems), partial for numpy with 16 threads (96)

| rule | A100 worst | A100 mean | numpy worst | numpy mean |
|---|---|---|---|---|
| fewest flops | 3.50 | 1.10 | 42.7 | 1.28 |
| smallest intermediate | 2.89 | 1.07 | 42.7 | 1.22 |
| flops + 128 x intermediate | 2.13 | 1.04 | 42.7 | 1.20 |
| a price per kind (order 0 problems only) | 1.62 | 1.01 | 42.7 (33 problems) | 1.31 |
| always pair 12 / 02 / 01 | 17.6 / 22.9 / 43.9 | 1.68 / 1.99 / 2.32 | 13.9 / 64.9 / 727 | 1.56 / 3.46 / 4.10 |

The slowest pair over the fastest: median 3.3x on the A100 (largest 44x), median 7.6x on numpy (largest 727x).
Fitted prices at order 0, in ns per multiplication or per element (`harness/analyze_model.py`):

| | gemm (sums, nothing shared is kept) | batched (sums inside a product batched over the samples) | outer (sums nothing) | intermediate element |
|---|---|---|---|---|
| A100, float64 | 0.00015 | 0.0042 | 0.0025 | 0.0074 |
| numpy, 16 threads | 0.0077 | 0.50 | 1.55 | 1.14 |

On the A100 a batched multiplication costs about 30 gemm multiplications; on numpy the products that sum nothing and
the memory traffic are the dear part. The best order differs between the backends.

## The cause of the drop between chunks of 4096 and 16384: XLA's dot merger

XLA merges matrix products that share an operand when the operands are under 32 MB, by concatenating the others. At
chunk 4096 the compiled base Gauss-Newton product has 26 `dot`, 25 `transpose`, 14 `concatenate`; at 16384, 38 `dot`, 9
`transpose`, 2 `concatenate` (`harness/hlo_ops.py`). The merged program is slower and needs twice the scratch. With
`XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0`:

| base, order [2], gn | default | merger off |
|---|---|---|
| chunk 1024: us per sample; scratch per sample | 3.08; 1.0e5 | 2.21; 5.3e4 |
| chunk 4096 | 2.58; 9.5e4 | 1.50; 4.8e4 |
| chunk 16384 | 1.35; 4.7e4 | 1.35; 4.7e4 |

No effect at order 0. **Everything above measured with jets at chunks of 4096 or less and medium ranks includes this
penalty** (E2 at r = 32 and (16, 128), E3, E4, E5, E7t, E9, E10). Reruns with the merger off: `nomerge_*.jsonl`.

## F2: order rules at a chunk of 16384 (Gauss-Newton product, N = 64)

| (r, n), order | default | small | core_last | core_with_largest | pair01 | pair02 | pair12 |
|---|---|---|---|---|---|---|---|
| (128, 16), [2] | 15.4 | 11.9 | 11.1 | 12.1 | 12.6 | 12.1 | 13.6 |
| (128, 16), [] | 2.17 | 2.77 | 3.34 | 2.76 | 3.56 | 4.51 | 8.66 |
| (128, 8), [2] | 14.7 | 6.89 | 7.46 | 6.89 | 8.21 | 9.18 | 10.5 |
| (128, 8), [] | 1.26 | 1.48 | 2.59 | 1.48 | 2.40 | 3.91 | 7.95 |
| (16, 128), [2] | 1.49 | 1.49 | 3.97 | 3.01 | 6.70 | 3.94 | 3.86 |
| (16, 128), [] | 0.587 | 0.586 | 1.09 | 0.706 | 1.64 | 1.06 | 0.961 |
| (32, 16), [2] | 1.35 | 1.35 | 1.53 | 1.91 | 1.93 | 1.53 | 1.57 |
| (32, 16), [] | 0.408 | 0.531 | 0.455 | 0.538 | 0.572 | 0.487 | 0.796 |
| (8, 8), [2] | 0.286 | 0.285 | 0.308 | 0.355 | 0.350 | 0.313 | 0.306 |

Worst case against the best of the row: small 1.30, default (fewest flops) 2.13. The same picture as E2.

## The carried jet with a stack of directions (step level, K = 8, float64)

For the trunk step, carrying the operand that has `K` is faster than today's choice (the first in the string) by
1.1x to 2.3x in the table's range, 3.7x at most, geometric mean 1.26 over 36 problems; readouts are unaffected. With one
direction (every optimizer) it makes no difference (E2c).

## S, float32 (the A100's default TF32): the same ranking

fewest flops worst 4.5 (mean 1.14); smallest intermediate 2.4 (1.07); flops + 128 x intermediate 2.0 (1.05); a price
per kind at order 0: 1.52 (1.02).

## E1w: a scan over chunks against one unchunked batch of the same size

The same time per sample to within a few percent in every regime (ratio 0.93 to 1.07; two cases where the unchunked
one was slower). The scan adds one chunk's copy of the inputs to the scratch (base, 16384: 4.3e4 against 7.2e4 bytes
per sample; at r = 128, 2.5e5 against 2.6e5). **Chunking by a scan costs no time.**

## E1x: the exact Hessian product

About 3 times a Gauss-Newton product and 1.3 to 1.4 times its scratch: base 7.9 us (chunk 4096), 4.2 (16384);
`r = 128` 48.6, 47.2; probe base 23.5, 14.0.

## F5: ragged against uniform at a chunk of 16384, larger d, exact product (default flags)

| op, d, order | ragged | uniform | uniform, sites at once | compile s: ragged / uniform / at once |
|---|---|---|---|---|
| gn, 8, [2] | 0.713 | 1.35 | 1.14 | 3.5 / 2.0 / 2.0 |
| gn, 16, [2] | 1.78 | 2.71 | 2.31 | 3.3 / 1.3 / 1.8 |
| gn, 32, [2] | 3.88 | 5.46 | 4.65 | 4.5 / 2.2 / 2.2 |
| exact, 8, [2] | 1.97 | 4.00 | 3.24 | 4.4 / 1.5 / 1.9 |
| exact, 32, [2] | 10.9 | 16.6 | 13.5 | 8.7 / 2.0 / 3.6 |
| fg, 32, [] | 0.883 | 1.16 | 1.01 | 2.9 / 1.4 / 2.1 |
| gn, 8, [2], r = 128, chunk 4096 | 7.11 | 15.8 | 14.0 | |
| fg, 8, [2], r = 128, chunk 4096 | 5.07 | 11.4 | 8.65 | |

Ragged is faster everywhere, by the share of sites whose end bonds uniform pads: at `r = 128, n = 16, d = 8` the true
TT ranks are (1, 16, 128, ..., 128, 16, 1), four of eight sites are small, and the ratio is 2; at `d = 32` it is 1.2
to 1.4. One ragged program compiles 1.5 to 4 times slower than a uniform one (8.7 s at most here), growing with `d`.

## F6: sites at once at r = 128

gn 15.4 to 13.9 (16384), 15.9 to 14.1 (4096); fg 10.2 to 8.5. A gain of 1.1x to 1.2x: smaller than at small ranks.

## F3: loop or scan over the orders, probe kind (products of two full jets), default flags

| r, chunk, op | order 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 32, 16384, gn: loop / scan | 2.56 / 2.89 | 3.81 / 4.12 | 5.14 / 6.02 | 8.16 / 11.0 |
| 128, 4096, gn | 19.8 / 23.9 | 38.8 / 40.4 | 46.8 / 50.9 | 64.2 / 74.0 |
| 32, 16384, fg | 1.82 / 2.06 | 2.72 / 2.91 | 3.69 / 4.23 | 5.86 / 7.61 |

The loop is faster by 5 to 35%, more at higher orders. At chunk 4096 and r = 32 (the merger's regime) the picture is
mixed. Scratch and compile time of the two forms: see the reruns.

## Reruns with XLA's dot merger off (618 cases, no failures; `nomerge_*.jsonl`)

**Order rules, Gauss-Newton product, chunk 4096** (us per sample):

| (r, n), order | default (fewest flops) | small | core_last | core_with_largest | best |
|---|---|---|---|---|---|
| (128, 16), [2] | 16.0 | 12.4 | 11.8 | 12.4 | 11.8 |
| (128, 16), [] | 2.53 | 3.08 | 3.66 | 3.07 | 2.53 |
| (128, 8), [2] | 15.8 | 7.01 | 8.07 | 7.06 | 7.01 |
| (128, 8), [] | 1.64 | 1.79 | 3.05 | 1.77 | 1.64 |
| (16, 128), [2] | 1.78 | 1.81 | 4.63 | 3.34 | 1.78 |
| (16, 128), [] | 0.903 | 0.894 | 1.53 | 1.01 | 0.894 |
| (32, 16), [2] | 1.61 | 1.61 | 1.80 | 2.33 | 1.60 |
| (32, 16), [] | 0.594 | 0.668 | 0.643 | 0.662 | 0.594 |
| probe (32, 16), [2] | 5.01 | 4.98 | 7.75 | 8.14 | 4.96 |
| probe (32, 16), [] | 1.65 | 1.74 | 1.95 | 1.75 | 1.65 |

Worst case against the best of the row: **smallest intermediate 1.22; fewest flops 2.25** (it is best or tied in 8 of
10 rows and loses only at large TT rank with jets); core_last 2.6. At chunk 16384 (F2): small 1.27, flops 2.13. In
the first pass core_last had looked best at (32, 16), [2]: that was the merger's penalty on the others.

**Chunk ladder, Gauss-Newton product:** smooth now. Base, order [2]: 5.41 (256), 2.28 (1024), 1.60 (4096), 1.47
(16384); scratch per sample 9.4e4, 7.7e4, 7.3e4, 7.2e4. (128, 16): 21.4, 18.2, 16.0, 15.5.

**Ragged against uniform:** unchanged. Chunk 4096: gn, [2]: d = 4: 0.248 against 0.799; d = 8: 0.885 against 1.60;
d = 16: 2.15 against 3.23. Chunk 16384 (ragged / uniform / uniform with sites at once): d = 8: 0.721 / 1.36 / 1.14;
d = 16: 1.79 / 2.72 / 2.29; d = 32: 3.91 / 5.46 / 4.66. r = 128, d = 8: gn 7.17 / 15.9 / 14.3; exact 20.8 / 48.3 / 41.6.

**Sites at once** (gn): base, 16384: 1.48 to 1.23; r = 8, d = 16, chunk 1024: 2.49 to 1.43. 1.2x to 1.75x.

**Loop or scan, probe kind, Gauss-Newton product:**

| r, chunk, order | loop us | scan us | loop compile s | scan compile s | loop equations | scan equations |
|---|---|---|---|---|---|---|
| 32, 16384, [1] | 2.57 | 2.89 | 1.5 | 2.2 | 416 | 419 |
| 32, 16384, [2] | 3.82 | 4.13 | 3.7 | 2.5 | 475 | 417 |
| 32, 16384, [4] | 5.15 | 6.07 | 5.2 | 2.7 | 593 | 417 |
| 32, 16384, [8] | 8.17 | 11.0 | 5.0 | 2.7 | 829 | 417 |
| 128, 4096, [8] | 64.3 | 74.6 | 10.9 | 3.6 | | |

The loop is 5 to 35% faster, with the same scratch (3 to 6% more at order 8), and its program and compile time grow
with the order (up to 3x to 5x the scan's). For the apply kind at order [1]: loop 1.24 against 1.38 (base), 8.7
against 11.7 (r = 128).

**Held or recomputed:** unchanged, 14 to 18% more when nothing is held. **Padding:** gn, true r padded to 2r: 2.3x
(r = 16), 3.3x (32), 3.7x (64).

## E8: sharding over one, two and four A100s (`shard_map`, the scan inside each device, `psum` on the sums)

Throughput scales with the devices to within 3%, in both forms, with and without the merger:

| | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|
| gn, (128, 16), the same samples per device (65536): seconds per call | 1.024 | 1.027 | 1.025 |
| gn, (128, 16), the same total (262144): seconds per call | 4.11 | 2.06 | 1.03 |
| gn, base, the same total: seconds per call | 0.392 | 0.195 | 0.098 |
| build (returns the held variables, which stay sharded), (128, 16), per device 65536 | 0.181 | 0.181 | 0.181 |

Compile time of the sharded program: 1 to 5 s, about a second more than unsharded. `check_vma=False` was needed (`../PLAN.md`, slice 5).

## Whole fits: the compile ledger (`fit_ledger.py`; uniform, `use_jit=True`, float64, one A100; 15 Newton steps per level)

The fits did not converge in the 15 steps allowed (relative error 0.97 at the top level of the medium ladder, 0.57 of
the small one), so these runs show where the time goes, not fit quality.

| ladder | padding | per level: wall s | backend compiles | compile s | compile share |
|---|---|---|---|---|---|
| small (d = 6, N = 64, W = 2e4, ranks 2, 4, 6, 8) | each level to its own ranks | 21 to 37 | 198 to 333 | 15 to 28 | 83 to 89% |
| small | every level to the top widths | 28, then 5.2 to 5.3 | 327, then 29 to 38 | 21, then 1.9 to 2.9 | 85%, then 42 to 60% |
| medium (d = 8, N = 128, W = 2e5, ranks 4, 8, 12, 16) | own ranks | 27 to 41 | 219 to 341 | 16 to 25 | 58 to 71% |
| medium | top widths | 41, then 15.5 to 17 | 348, then 29 to 38 | 25, then 1.9 to 3.3 | 67%, then 14 to 22% |

Variants of the medium ladder: merger off, no visible change (compile seconds vary by about 30% between identical
runs on this shared host: counts are the solid number). True float32: per level 34 to 50 s (own ranks), 14 to 15 s
(top widths); the same picture. Ragged, `use_jit`: 20 to 27 s per level, 115 to 159 compiles, 14 to 19 s of compile.
Without `use_jit` the inputs stay numpy and the fit runs on the CPU: 275, 588, 907, 1506 s per level.
(Ragged reached 0.70 where uniform reached 0.97 at the top level in the same 15 steps: not looked into.)

## F7: the knobs together (us per sample; N = 64, four chunks)

A: today's defaults at a chunk of 4096. B: chunk 16384. C: + merger off. D: + the best of three order rules.
E: + sites at once. F: + true float32.

| kind (r, n) order, op | A | B | C | D | E | F | A / E | A / F |
|---|---|---|---|---|---|---|---|---|
| apply (8, 8) [2] gn | 0.477 | 0.285 | 0.260 | 0.251 | 0.195 | 0.101 | 2.5 | 4.7 |
| apply (32, 16) [2] gn | 2.60 | 1.35 | 1.35 | 1.35 | 1.14 | 0.703 | 2.3 | 3.7 |
| apply (32, 16) [] gn | 0.562 | 0.412 | 0.408 | 0.408 | 0.367 | 0.233 | 1.5 | 2.4 |
| apply (16, 128) [2] gn | 1.75 | 1.50 | 1.25 | 1.25 | 1.02 | 0.776 | 1.7 | 2.3 |
| apply (128, 8) [2] gn | 17.5 | 14.9 | 15.2 | 6.89 | 6.01 | 4.60 | 2.9 | 3.8 |
| apply (128, 16) [2] gn | 16.0 | 15.4 | 15.4 | 11.2 | 11.2 | 7.09 | 1.4 | 2.3 |
| apply (128, 16) [] gn | 2.59 | 2.25 | 2.17 | 2.17 | 2.15 | 1.74 | 1.2 | 1.5 |
| probe (32, 16) [2] gn | 6.68 | 4.15 | 4.14 | 4.13 | 3.54 | 2.19 | 1.9 | 3.1 |

Over all 24 problem-operations: A / E from 1.2 to 3.6; A / F from 1.5 to 5.1. Which knob matters depends on the
regime: the chunk at small and medium ranks, the order at large TT rank with jets, sites at once at small ranks.
Sites at once costs scratch (base: 47 to 96 KB per sample; (128, 16): 238 to 495).

## jax on the pod's CPU (54 cores allowed), Gauss-Newton product, base regime, chunk 4096

Order [2]: 387 us per sample with the default order, 189 with core_last (the two sample operands first, then one
matrix product). Order []: 37.8 and 31.7. Against the A100: about 150 to 290 times slower. The best order on the CPU
(core_last) is not the best on the GPU.
