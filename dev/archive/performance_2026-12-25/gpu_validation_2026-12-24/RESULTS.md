# The performance settings on real GPUs: results

Library commit `0d5ff1e6e`, four A100 80 GB, jax 0.10.2, float64, one job per GPU, 2026-12-24. Problems: *medium* d = 6, mode size 64, true ranks 8;
*large* d = 8, mode size 128, true ranks 16; target of norm 1 with mode index i scaled by 1/(i+1)^2; unit-norm Gaussian sample vectors; noise
1e-3 of the data's rms; fits start at zero. *apply*: no jets. *jets*: probes with first-order jets. *GN*: Gauss-Newton. *Hp*: one Hessian product.
Timings: median of 5 to 11 calls after a warm-up call. How to rerun: `README.md`.

## Suspected bugs, and what to look at first

| # | What | Reproduction |
|---|---|---|
| 1 | **A ragged fit with exactly six modes fails.** With jax: `newton_cg(use_jit=True)`, `plan_within` and `jit` of `local_model` on the manifold raise `TracerArrayConversionError`. In numpy: a false refusal "its boundary legs have sizes 70 and 40" when the core entries are large. d = 3, 4, 5, 7 work. Cause: `type_patterns._wide_legs` tells a uniform frame by `len(fields[0]) == 6`, and the tuple of six Tucker cores has that length, so a core is read as masks. Every d = 6 ragged run below switches this check off (`problems.py`). | `repro_d6.py`, `repro_d6_eager.py` (CPU is enough) |
| 2 | **`plan_within` returns B = 1** when the batch without padding fits and the batch with padding does not: 1 is then the only power of 2 that divides an odd number of samples. All five jets cases with an odd number of samples and the batch at 0.7 of the budget came out so. One product at B = 1 took 340 times as long as at B = 4096 (2394 ms against 7.1 ms, large, jets, GN, 4,096 samples). With a number of samples divisible by 65,536 the same problems got B = 8,192 to 65,536. | V1 table, rows with B = 1 |
| 3 | **The padding's weight is as large as `y`** (known, on the list "to revisit"). For probes that is half as much again as the batch: 41.1 GB in place of 27.4 GB, to pad 824,007 samples to whole chunks. It is what causes item 2, and it made `plan_within` give up the hold list in jets cases. | V1 table, jets rows |
| 4 | **A numpy batch is held twice on the device while the optimizer moves it there.** `_prepare_jit_inputs` uses `jnp.asarray`, whose peak is twice the array; `jax.device_put` alone peaks at once the array. On the uniform layer the sample is one array, so the real peak was 1.02 to 1.57 times the prediction, and once over the budget (23.6 GB for 16). Ragged moves one mode at a time, and is little affected. | `repro_double_input.py`, `repro_device_put.py` |
| 5 | **`plan_within` with a mesh in the plan raises** "the sample has the stack W = (2, 256)", which is its own trial size (two chunks of 256) and not the user's batch. | last case of `v2_awkward.py` |
| 6 | **A first pair can take XLA minutes to compile.** Exact product, apply, large, 65,536 samples, pair (0, 1) or (1, 2) at `PWKCa,P~WCi,PWCb->KCaib` or `PWCa,P~WKCi,PWCb->KCaib`: about 355 s each, against 6.6 s for the default and 1.1 s for pair (0, 2). At 8,192 samples: under 2 s. A measured plan needs a time limit on each candidate. | `v3_slow_compile.py` |

## V0. The settings' own tests on a GPU

| Test file | Result on a GPU |
|---|---|
| `test_samples_in_sequence.py` | 14 passed, 225 subtests |
| `test_plan.py` | 24 passed, 421 subtests |
| `test_sampling_first_pairs.py` | 5 passed, 148 subtests |
| `test_sampling_settings.py` | 4 passed, 150 subtests |
| `test_plan_within.py` | 8 passed, 8 subtests |
| `test_samples_on_devices.py` | one GPU visible: 1 passed, 13 skipped (needs four devices). **Four GPUs visible: 14 passed, 84 subtests**, on the real GPUs, in 9 minutes |
| `test_reduced_float32.py` | 5 passed, 8 subtests failed, all in `test_what_a_fit_passes_and_says` |

The eight failures are the test's assumption, not the library's: it expects the recorded platform to be the literal `'cpu'`, and here it is `'gpu'`.
`test_cpu_fit_does_not_warn` in the same file passed only because these runs are in float64; its name says it assumes a CPU too.

## V1. `plan_within` against the real peak

Real peak: `peak_bytes_in_use` after `newton_cg(max_newton=3, use_jit=True)` under the plan, in a fresh process, from a numpy batch. Memory in GB. "at B/2", "at 2B":
the time of one Hp relative to the chosen B. "W even": the number of samples is a multiple of 65,536; otherwise it is odd.

| budget GB | batch share | problem | samples | B | hold | batch | held | working | predicted | real peak | ratio | over budget | Hp ms | at B/2 | at 2B | plan_within s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.45 | large apply exact ragged | 220007 | 8192 | kept | 1.82 | 0.43 | 1.37 | 3.62 | 3.81 | 1.055 | no | 108.4 | 1.37 | 1.00 | 29 |
| 4 | 0.45 | large apply GN ragged | 220007 | 32768 | kept | 1.88 | 0.44 | 1.19 | 3.51 | 3.67 | 1.043 | no | 46.0 | 0.93 | 1.29 | 17 |
| 4 | 0.45 | large apply GN uniform | 220007 | 32768 | kept | 1.88 | 0.47 | 0.73 | 3.08 | 3.76 | 1.220 | no | 69.3 | 0.96 | 1.15 | 34 |
| 4 | 0.45 | large jets exact ragged | 55007 | 2048 | given up | 2.72 | 0.00 | 0.82 | 3.53 | 3.74 | 1.059 | no | 264.3 | 1.33 | 0.87 | 90 |
| 4 | 0.45 | large jets exact uniform | 55007 | 8192 | given up | 2.82 | 0.00 | 0.87 | 3.69 | 3.76 | 1.020 | no | 419.8 | 1.04 | 1.14 | 46 |
| 4 | 0.45 | large jets GN ragged | 55007 | 4096 | given up | 2.82 | 0.00 | 0.82 | 3.64 | 3.78 | 1.038 | no | 84.0 | 1.22 | 0.90 | 50 |
| 4 | 0.45 | medium apply exact ragged | 584007 | 65536 | kept | 1.82 | 0.42 | 1.72 | 3.96 | 4.15 | 1.048 | YES | 50.4 | 1.05 | 1.26 | 23 |
| 4 | 0.45 | medium apply GN ragged | 584007 | 131072 | kept | 2.02 | 0.47 | 1.09 | 3.59 | 3.75 | 1.046 | no | 27.3 | 0.79 | 1.24 | 15 |
| 4 | 0.45 | medium jets exact ragged | 146007 | 8192 | given up | 2.72 | 0.00 | 0.75 | 3.47 | 3.69 | 1.063 | no | 137.1 | 1.27 | 0.89 | 74 |
| 4 | 0.45 | medium jets GN ragged | 146007 | 16384 | given up | 2.72 | 0.00 | 0.68 | 3.40 | 3.62 | 1.064 | no | 46.9 | 1.18 | 1.05 | 42 |
| 16 | 0.45 | large apply exact ragged | 878007 | 16384 | kept | 7.26 | 1.71 | 2.31 | 11.28 | 11.69 | 1.036 | no | 414.5 | 1.03 | 1.05 | 20 |
| 16 | 0.45 | large apply GN ragged | 878007 | 65536 | kept | 7.53 | 1.78 | 2.63 | 11.94 | 12.14 | 1.016 | no | 203.3 | 0.87 | 0.86 | 12 |
| 16 | 0.45 | large apply GN uniform | 878007 | 131072 | kept | 7.53 | 1.89 | 2.90 | 12.32 | 15.03 | 1.220 | no | 255.8 | 1.06 | 1.12 | 26 |
| 16 | 0.45 | large jets exact ragged | 220007 | 8192 | given up | 10.87 | 0.00 | 3.22 | 14.09 | 14.18 | 1.007 | no | 783.0 | 1.11 | 0.98 | 95 |
| 16 | 0.45 | large jets exact uniform | 220007 | 32768 | given up | 11.27 | 0.00 | 3.40 | 14.67 | 15.03 | 1.024 | no | 1069.3 | 1.56 | 1.09 | 45 |
| 16 | 0.45 | large jets GN ragged | 220007 | 16384 | given up | 11.27 | 0.00 | 3.27 | 14.55 | 14.69 | 1.010 | no | 284.2 | 1.02 | 0.78 | 54 |
| 16 | 0.45 | medium apply exact ragged | 2338007 | 131072 | kept | 7.29 | 1.70 | 2.52 | 11.50 | 11.56 | 1.005 | no | 220.0 | 0.87 | 1.00 | 17 |
| 16 | 0.45 | medium apply GN ragged | 2338007 | 262144 | kept | 7.29 | 1.70 | 2.18 | 11.17 | 11.23 | 1.005 | no | 97.1 | 0.99 | 1.04 | 9 |
| 16 | 0.45 | medium jets exact ragged | 586007 | 32768 | given up | 10.87 | 0.00 | 2.93 | 13.81 | 13.86 | 1.004 | no | 451.3 | 1.06 | 0.98 | 69 |
| 16 | 0.45 | medium jets GN ragged | 586007 | 65536 | given up | 10.87 | 0.00 | 2.95 | 13.82 | 13.85 | 1.002 | no | 170.6 | 1.04 | 0.95 | 37 |
| 16 | 0.7 | large apply exact ragged | 1366007 | 16384 | given up | 11.30 | 0.00 | 2.31 | 13.61 | 13.63 | 1.002 | no | 649.2 | 1.03 | 1.05 | 28 |
| 16 | 0.7 | large apply GN ragged | 1366007 | 65536 | given up | 11.30 | 0.00 | 1.79 | 13.08 | 13.10 | 1.001 | no | 353.8 | 0.90 | 0.94 | 15 |
| 16 | 0.7 | large apply GN uniform | 1366007 | 131072 | given up | 11.83 | 0.00 | 3.17 | 15.01 | 23.62 | 1.574 | YES | 489.2 | 1.01 | 1.07 | 32 |
| 16 | 0.7 | large jets exact ragged | 342007 | 1 | given up | 11.21 | 0.00 | 0.01 | 11.21 | run failed |  |  |  |  |  | 82 |
| 16 | 0.7 | large jets exact uniform | 342007 | 1 | given up | 11.21 | 0.00 | 0.01 | 11.21 | run failed |  |  |  |  |  | 46 |
| 16 | 0.7 | large jets GN ragged | 342007 | 1 | given up | 11.21 | 0.00 | 0.00 | 11.21 | run failed |  |  |  |  |  | 48 |
| 16 | 0.7 | medium apply exact ragged | 3636007 | 131072 | given up | 11.33 | 0.00 | 1.70 | 13.03 | 13.15 | 1.009 | no | 355.6 | 0.86 | 1.01 | 19 |
| 16 | 0.7 | medium apply GN ragged | 3636007 | 262144 | given up | 11.33 | 0.00 | 1.78 | 13.11 | 13.15 | 1.003 | no | 175.2 | 1.02 | 0.97 | 15 |
| 16 | 0.7 | medium jets exact ragged | 911007 | 1 | given up | 11.19 | 0.00 | 0.01 | 11.20 | run failed |  |  |  |  |  | 65 |
| 16 | 0.7 | medium jets GN ragged | 911007 | 1 | given up | 11.19 | 0.00 | 0.01 | 11.20 | run failed |  |  |  |  |  | 40 |
| 16 | 0.7, W even | large jets exact ragged | 327680 | 8192 | given up | 10.74 | 0.00 | 3.22 | 13.96 | 13.97 | 1.001 | no | 1160.3 | 1.10 | 0.95 | 93 |
| 16 | 0.7, W even | large jets GN ragged | 327680 | 16384 | given up | 10.74 | 0.00 | 3.27 | 14.01 | 14.02 | 1.000 | no | 404.4 | 1.06 | 0.77 | 48 |
| 16 | 0.7, W even | medium jets exact ragged | 851968 | 32768 | given up | 10.47 | 0.00 | 2.91 | 13.38 | 13.37 | 1.000 | no | 653.6 | 1.05 | 0.98 | 64 |
| 16 | 0.7, W even | medium jets GN ragged | 851968 | 65536 | given up | 10.47 | 0.00 | 2.92 | 13.39 | 13.43 | 1.003 | no | 244.6 | 1.03 | 0.92 | 40 |
| 60 | 0.45 | large apply exact ragged | 3293007 | 16384 | kept | 27.03 | 6.38 | 2.31 | 35.72 | 35.91 | 1.005 | no | 1535.9 | 1.04 | 1.05 | 19 |
| 60 | 0.45 | large apply GN ragged | 3293007 | 65536 | kept | 27.43 | 6.47 | 2.63 | 36.54 | 36.63 | 1.003 | no | 736.0 | 0.89 | 0.87 | 12 |
| 60 | 0.45 | large apply GN uniform | 3293007 | 131072 | kept | 27.97 | 7.01 | 2.90 | 37.88 | 55.83 | 1.474 | no | 952.4 | 1.03 | 0.98 | 26 |
| 60 | 0.45 | large jets exact ragged | 824007 | 8192 | given up | 40.67 | 0.00 | 3.22 | 43.89 | 44.01 | 1.003 | no | 2914.7 | 1.11 | 0.96 | 91 |
| 60 | 0.45 | large jets exact uniform | 824007 | 32768 | given up | 41.88 | 0.00 | 3.40 | 45.28 | 55.84 | 1.233 | no | 3959.4 | 1.54 | 0.95 | 43 |
| 60 | 0.45 | large jets GN ragged | 824007 | 16384 | given up | 41.07 | 0.00 | 3.27 | 44.34 | 44.45 | 1.002 | no | 1028.9 | 1.05 | 0.79 | 54 |
| 60 | 0.45 | medium apply exact ragged | 8766007 | 131072 | kept | 27.12 | 6.32 | 2.52 | 35.96 | 35.98 | 1.001 | no | 810.7 | 0.88 | 0.99 | 14 |
| 60 | 0.45 | medium apply GN ragged | 8766007 | 262144 | kept | 27.52 | 6.42 | 2.18 | 36.12 | 36.12 | 1.000 | no | 350.5 | 1.02 | 0.98 | 9 |
| 60 | 0.45 | medium jets exact ragged | 2197007 | 32768 | given up | 41.07 | 0.00 | 2.93 | 44.00 | 43.99 | 1.000 | no | 1695.1 | 1.05 | 0.98 | 65 |
| 60 | 0.45 | medium jets GN ragged | 2197007 | 65536 | given up | 41.07 | 0.00 | 2.92 | 43.99 | 43.99 | 1.000 | no | 641.0 | 1.03 | 0.85 | 39 |

ragged 32 cases, ratio 1.000 to 1.064 over budget: [(4000000000.0, '0.45', 'medium', 'apply', 'exact', 'ragged')]
uniform 7 cases, ratio 1.020 to 1.574 over budget: [(16000000000.0, '0.7', 'large', 'apply', 'gauss_newton', 'uniform')]

The five rows "run failed" are those with B = 1. I stopped three after 10 to 16 minutes without a result, and did not start the other two.

- **Ragged: the real peak was 1.000 to 1.064 times the prediction in 32 cases**; the budget was exceeded in one (4.15 GB for a budget of 4).
  The gap is 0 to 0.4 GB whatever the budget, so it shows at 4 GB and not at 60. `v1_trace.py` says where it comes from in the
  two cases traced: the live arrays are exactly `batch + held` (8.976 GB against 8.975 predicted), the allocator has 0.39 GB more in use, and
  XLA's scratch for the CG solve is that of the product (2315 MB against 2310). So the account is right and the allocator's rounding is on top.
  Leaving about 0.5 GB of the budget aside would have covered all 32.
- **Uniform: 1.02 to 1.57 in 7 cases**, from item 4 above.
- jax's pool can be larger than its peak in use (17.7 GB of pool for a 16 GB budget): with preallocation off it grows in large steps. So `nvidia-smi` shows more.
- A call of `plan_within` took 9 to 95 s, longest for exact products with jets.

**Does the chosen chunk cost time?** The same product over a ladder of chunk sizes, run up and then down:

**large apply gauss_newton ragged, W = 524288**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 2048 | 153.8 | 153.5 | 0.10 |
| 4096 | 117.4 | 117.2 | 0.21 |
| 8192 | 97.7 | 97.5 | 0.41 |
| 16384 | 90.6 | 90.6 | 0.83 |
| 32768 | 105.0 | 105.0 | 1.19 |
| 65536 | 116.4 | 116.4 | 2.63 |
| 131072 | 99.6 | 100.4 | 4.75 |
| 262144 | 98.3 | 98.2 | 9.50 |
| 524288 | 100.2 | 100.3 | 14.23 |

**large apply exact ragged, W = 524288**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 2048 | 372.7 | 373.2 | 0.34 |
| 4096 | 345.5 | 346.4 | 0.52 |
| 8192 | 251.0 | 250.8 | 1.35 |
| 16384 | 244.0 | 244.0 | 2.69 |
| 32768 | 259.4 | 259.1 | 3.25 |
| 65536 | 314.0 | 313.2 | 6.95 |
| 131072 | 252.6 | 251.8 | 13.06 |
| 262144 | 249.7 | 249.4 | 26.05 |
| 524288 | failed | failed | 0.00 |

**large jets exact ragged, W = 131072**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 2048 | 639.8 | 637.9 | 0.76 |
| 4096 | 530.7 | 529.9 | 1.51 |
| 8192 | 490.7 | 490.7 | 3.04 |
| 16384 | 464.2 | 464.2 | 5.96 |
| 32768 | 308.7 | 308.7 | 8.75 |
| 65536 | 295.0 | 294.3 | 18.69 |
| 131072 | failed | failed | 0.00 |

**large apply gauss_newton uniform, W = 524288**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 2048 | 303.7 | 302.8 | 0.05 |
| 4096 | 212.2 | 212.3 | 0.11 |
| 8192 | 159.9 | 159.9 | 0.21 |
| 16384 | 151.4 | 151.8 | 0.43 |
| 32768 | 156.9 | 157.0 | 0.73 |
| 65536 | 154.6 | 154.5 | 1.58 |
| 131072 | 146.6 | 146.3 | 2.90 |
| 262144 | 144.5 | 144.3 | 5.81 |
| 524288 | 134.1 | 133.8 | 6.78 |

**large jets exact uniform, W = 131072**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 2048 | 1165.2 | 1163.9 | 0.22 |
| 4096 | 950.2 | 949.4 | 0.44 |
| 8192 | 909.2 | 908.5 | 0.88 |
| 16384 | 902.2 | 902.3 | 1.75 |
| 32768 | 566.9 | 567.4 | 2.72 |
| 65536 | 538.0 | 537.7 | 5.61 |
| 131072 | 518.3 | 518.8 | 11.63 |

**large jets gauss_newton ragged, W = 4096**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 1 | 2393.8 | 2391.7 | 0.00 |
| 2 | 1750.0 | 1750.7 | 0.00 |
| 4 | 922.8 | 922.7 | 0.00 |
| 8 | 475.9 | 476.0 | 0.00 |
| 16 | 259.6 | 260.1 | 0.00 |
| 32 | 136.3 | 135.9 | 0.01 |
| 64 | 72.2 | 71.8 | 0.01 |
| 128 | 42.0 | 41.5 | 0.02 |
| 256 | 28.4 | 26.6 | 0.05 |
| 512 | 19.9 | 16.6 | 0.09 |
| 1024 | 12.9 | 13.4 | 0.18 |
| 2048 | 9.3 | 9.4 | 0.36 |
| 4096 | 7.1 | 7.1 | 0.62 |

**large jets gauss_newton ragged, W = 65536, dot merger off**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 2048 | 102.0 | 100.4 | 0.27 |
| 4096 | 74.5 | 74.6 | 0.52 |
| 8192 | 63.3 | 63.2 | 1.07 |
| 16384 | 62.1 | 99.9 | 2.14 |
| 32768 | 62.5 | 59.2 | 4.29 |
| 65536 | 54.0 | 97.3 | 6.76 |

**large jets gauss_newton ragged, W = 65536**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 2048 | 120.4 | 118.6 | 0.36 |
| 4096 | 93.0 | 94.0 | 0.71 |
| 8192 | 85.8 | 85.1 | 1.49 |
| 16384 | 97.2 | 82.3 | 2.93 |
| 32768 | 60.3 | 58.5 | 4.23 |
| 65536 | 53.4 | 53.4 | 5.97 |

**large jets exact uniform, W = 65536, dot merger off**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 2048 | 457.8 | 453.5 | 0.17 |
| 4096 | 327.3 | 325.7 | 0.35 |
| 8192 | 269.4 | 269.2 | 0.68 |
| 16384 | 293.0 | 290.9 | 1.36 |
| 32768 | 284.7 | 284.4 | 2.72 |
| 65536 | 268.9 | 268.8 | 5.82 |

**large jets exact ragged, W = 65536, dot merger off**

| B | ms, going up | ms, going down | scratch GB |
|---|---|---|---|
| 2048 | 268.5 | 267.1 | 0.54 |
| 4096 | 202.3 | 200.7 | 1.06 |
| 8192 | 173.9 | 171.8 | 2.61 |
| 16384 | 163.0 | 161.6 | 4.99 |
| 32768 | 154.8 | 154.8 | 9.81 |
| 65536 | 143.2 | 143.5 | 16.44 |

- The time does not fall steadily with B. For apply on the ragged layer B = 65,536 was 28% slower than 16,384 (GN and exact), both ways through the ladder,
  and 16,384 was the fastest. `plan_within` chose 65,536 for GN, and 16,384 for exact.
- **With jets and the exact product the limit `enough` = 4 GB costs time.** It stops at B = 8,192 (ragged, 491 ms); B = 32,768 took 309 ms
  with 8.75 GB of scratch, which a 60 GB budget had room for.
- **That jump is XLA's dot merger.** With `--xla_gpu_dot_merger_threshold_mb=0`, per 65,536 samples at B = 8,192: ragged 173 ms in place of 245, uniform 269 in place of 454.
  With it off, the times from 8,192 on lie within 20% of each other. `docs/howdoi/gpu.md` says "no change" at 16,384 samples; for the exact product there it was 1.4 (ragged) and 1.5 (uniform)
  times faster. The GN ladders with jets at W = 65,536 are noisy (a slow compile ran beside them); read them loosely.

## V2. One GPU against four

| kind | Hessian | samples | B | GPUs | Hp ms | build+gradient ms | s per Newton step | warm fit s | first fit s | CG | peak GB per GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| apply | gauss_newton | 4194304 | 65536 | 4 | 233.0 | 241.2 | 2.03 | 12.16 | 43.4 | [4, 5, 6, 6, 5, 5] | 13.27, 13.29, 13.29, 13.29 |
| jets | exact | 786432 | 16384 | 4 | 658.7 | 441.7 | 3.41 | 13.62 | 109.5 | [2, 1, 4, 4] | 18.31, 18.28, 18.28, 18.28 |
| apply | gauss_newton | 4194304 | 65536 | 1 | 921.0 | 638.1 | 6.45 | 38.68 | 59.0 | [4, 5, 6, 6, 5, 5] | 45.15 |
| jets | exact | 786432 | 16384 | 1 | 2750.4 | 833.2 | 10.50 | 41.98 | 100.7 | [1, 1, 4, 4] | 50.98 |

apply objective, 1 GPU [2.8585781282596526e-11, 9.52031935939592e-12, 2.568818681841428e-12, 6.600954277691098e-13, 2.0839117449937133e-13, 8.158440315794303e-14] 
 largest relative difference 1.5e-13  speedup Hp 3.95 build+gradient 2.65 warm fit 3.18
jets objective, 1 GPU [4.463602214717466e-08, 2.057797839684746e-08, 1.912398285941609e-08, 1.912398285941609e-08] 
 largest relative difference 1.2e-14  speedup Hp 4.18 build+gradient 1.89 warm fit 3.08

- **One Hp: 3.95 (apply, GN) and 4.18 (jets, exact) times faster on four GPUs.** The objective histories agree to 1.5e-13 and 1.2e-14, relative.
- Peak memory per GPU: 13.3 GB in place of 45.2 (apply), 18.3 in place of 51.0 (jets).
- A warm fit is 3.1 to 3.2 times faster: building the model and the gradient gains only 2.7 and 1.9, because about 0.1 s (apply) and 0.3 s (jets, exact) of it does
  not depend on the samples. That part shrinks in proportion with more samples or more CG iterations.
- The first jets fit took 110 s on four GPUs against 101 on one: compiling is the larger part of both.
- CG took 2 iterations in place of 1 in the first exact step: the known tie at the default trust radius.

**What a user has to do.** The recipe of section 2.8 of the docs works as written, and so did a batch split first and chunked afterwards, a flat batch without chunks, and the
uniform layer (`jax.device_put` of the whole `PackedVectors` with `PartitionSpec(None, 'w')`). What was awkward:

- `sample`, `y` and the full weight each have to be placed by hand, with a different code for a list and for an array. The weight that `chunked` adds is easy to forget.
  The error then names it and gives the line to write; so it does for a batch that is not split, or split along the wrong axis.
- The number of chunks must be a multiple of the number of GPUs, and `chunked(B)` does not help with it: you choose B by trial. jax raises (`IndivisibleError`) if not.
- `plan_within` cannot take the mesh (item 5), so B comes from a call without it, on a batch that must fit on one GPU.
- Leaving `mesh=` out of the plan with a split batch raises nothing and gives the same numbers. I did not measure what it costs.

## V4. The compile ledger of whole fits

Each level was fitted twice from the same start: "wall" is the first fit, "steady" the second (it compiled nothing in any case). "one chunk (B = W)" is today's contraction
with one compiled program per engine call, so it is what the setting of slice B would give.

| ladder | layout | plan | level | compiles | compile s | wall s | steady s | Newton | CG | train error | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small | ragged | default | total | 643 | 80.0 | 100.9 | 11.51 | 72 | 782 |  | 0.1 |
| small | ragged | one chunk (B = W) | total | 576 | 71.4 | 90.9 | 9.17 | 71 | 745 |  | 0.2 |
| small | ragged | B = 4096 | total | 576 | 70.1 | 90.6 | 9.94 | 71 | 742 |  | 0.2 |
| small | uniform | default | total | 1330 | 141.7 | 184.0 | 19.52 | 70 | 785 |  | 0.2 |
| small | uniform | one chunk (B = W) | total | 1212 | 120.0 | 157.7 | 13.05 | 70 | 751 |  | 0.2 |
| small | uniform | B = 4096 | total | 1212 | 120.1 | 159.9 | 15.38 | 70 | 780 |  | 0.2 |
| medium | ragged | default | total | 507 | 70.8 | 89.6 | 11.08 | 56 | 255 |  | 1.7 |
| medium | ragged | one chunk (B = W) | total | 451 | 64.4 | 82.3 | 9.46 | 56 | 261 |  | 1.7 |
| medium | ragged | B = 16384 | total | 451 | 57.9 | 76.3 | 9.85 | 55 | 254 |  | 1.8 |
| medium | uniform | default | total | 1014 | 99.1 | 130.8 | 13.19 | 54 | 234 |  | 2.6 |
| medium | uniform | one chunk (B = W) | total | 918 | 91.8 | 121.4 | 14.46 | 54 | 258 |  | 1.7 |
| medium | uniform | B = 16384 | total | 918 | 84.3 | 114.1 | 14.18 | 55 | 267 |  | 1.7 |
| large | ragged | default | total | 510 | 72.1 | 241.4 | 160.35 | 60 | 883 |  | 29.0 |
| large | ragged | one chunk (B = W) | total | 454 | 62.9 | 235.8 | 164.13 | 60 | 924 |  | 27.7 |
| large | ragged | B = 65536 | total | 454 | 60.5 | 236.7 | 167.62 | 60 | 895 |  | 24.3 |
| large | uniform | default | total | 1043 | 110.7 | 358.7 | 231.15 | 60 | 975 |  | 33.9 |
| large | uniform | one chunk (B = W) | total | 947 | 104.0 | 344.0 | 224.11 | 60 | 966 |  | 25.3 |
| large | uniform | B = 65536 | total | 947 | 96.6 | 376.1 | 263.40 | 60 | 971 |  | 24.3 |

By level:

| ladder | layout | plan | level | compiles | compile s | wall s | steady s | Newton | CG | train error | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small | ragged | default | 2 | 151 | 16.5 | 20.8 | 2.21 | 15 | 82 | 1.250e-01 |  |
| small | ragged | default | 3 | 134 | 16.1 | 20.2 | 2.28 | 15 | 102 | 5.617e-02 |  |
| small | ragged | default | 4 | 112 | 14.1 | 18.1 | 2.34 | 15 | 145 | 2.253e-02 |  |
| small | ragged | default | 5 | 134 | 17.8 | 22.3 | 2.50 | 15 | 190 | 8.205e-03 |  |
| small | ragged | default | 6 | 112 | 15.5 | 19.5 | 2.18 | 12 | 263 | 9.426e-04 |  |
| small | ragged | default | total | 643 | 80.0 | 100.9 | 11.51 | 72 | 782 |  | 0.1 |
| small | ragged | one chunk (B = W) | 2 | 128 | 13.8 | 17.7 | 1.73 | 15 | 82 | 1.250e-01 |  |
| small | ragged | one chunk (B = W) | 3 | 123 | 14.9 | 18.8 | 1.86 | 15 | 102 | 5.617e-02 |  |
| small | ragged | one chunk (B = W) | 4 | 101 | 13.2 | 16.9 | 1.85 | 15 | 144 | 2.253e-02 |  |
| small | ragged | one chunk (B = W) | 5 | 123 | 15.7 | 20.0 | 2.04 | 15 | 178 | 8.221e-03 |  |
| small | ragged | one chunk (B = W) | 6 | 101 | 13.7 | 17.5 | 1.69 | 11 | 239 | 9.426e-04 |  |
| small | ragged | one chunk (B = W) | total | 576 | 71.4 | 90.9 | 9.17 | 71 | 745 |  | 0.2 |
| small | ragged | B = 4096 | 2 | 128 | 13.8 | 17.8 | 1.89 | 15 | 82 | 1.250e-01 |  |
| small | ragged | B = 4096 | 3 | 123 | 14.8 | 18.9 | 2.01 | 15 | 102 | 5.617e-02 |  |
| small | ragged | B = 4096 | 4 | 101 | 12.3 | 16.4 | 2.10 | 15 | 143 | 2.255e-02 |  |
| small | ragged | B = 4096 | 5 | 123 | 15.6 | 19.9 | 2.19 | 15 | 178 | 8.184e-03 |  |
| small | ragged | B = 4096 | 6 | 101 | 13.6 | 17.6 | 1.75 | 11 | 237 | 9.426e-04 |  |
| small | ragged | B = 4096 | total | 576 | 70.1 | 90.6 | 9.94 | 71 | 742 |  | 0.2 |
| small | uniform | default | 2 | 320 | 30.3 | 38.4 | 3.93 | 15 | 82 | 1.250e-01 |  |
| small | uniform | default | 3 | 287 | 31.1 | 39.5 | 3.28 | 15 | 92 | 5.618e-02 |  |
| small | uniform | default | 4 | 218 | 22.0 | 30.1 | 3.25 | 15 | 162 | 2.253e-02 |  |
| small | uniform | default | 5 | 287 | 32.4 | 42.5 | 4.02 | 15 | 210 | 8.170e-03 |  |
| small | uniform | default | 6 | 218 | 25.9 | 33.5 | 5.04 | 10 | 239 | 9.426e-04 |  |
| small | uniform | default | total | 1330 | 141.7 | 184.0 | 19.52 | 70 | 785 |  | 0.2 |
| small | uniform | one chunk (B = W) | 2 | 290 | 26.2 | 33.7 | 2.67 | 15 | 82 | 1.250e-01 |  |
| small | uniform | one chunk (B = W) | 3 | 265 | 25.0 | 32.1 | 2.57 | 15 | 87 | 5.618e-02 |  |
| small | uniform | one chunk (B = W) | 4 | 196 | 19.6 | 27.7 | 2.84 | 15 | 147 | 2.253e-02 |  |
| small | uniform | one chunk (B = W) | 5 | 265 | 27.3 | 35.5 | 2.85 | 15 | 198 | 8.167e-03 |  |
| small | uniform | one chunk (B = W) | 6 | 196 | 21.8 | 28.6 | 2.13 | 10 | 237 | 9.426e-04 |  |
| small | uniform | one chunk (B = W) | total | 1212 | 120.0 | 157.7 | 13.05 | 70 | 751 |  | 0.2 |
| small | uniform | B = 4096 | 2 | 290 | 24.4 | 32.3 | 3.21 | 15 | 82 | 1.250e-01 |  |
| small | uniform | B = 4096 | 3 | 265 | 25.9 | 33.6 | 3.15 | 15 | 102 | 5.618e-02 |  |
| small | uniform | B = 4096 | 4 | 196 | 19.1 | 26.2 | 3.20 | 15 | 167 | 2.253e-02 |  |
| small | uniform | B = 4096 | 5 | 265 | 28.0 | 38.2 | 3.26 | 15 | 204 | 8.208e-03 |  |
| small | uniform | B = 4096 | 6 | 196 | 22.7 | 29.6 | 2.56 | 10 | 225 | 9.426e-04 |  |
| small | uniform | B = 4096 | total | 1212 | 120.1 | 159.9 | 15.38 | 70 | 780 |  | 0.2 |
| medium | ragged | default | 2 | 151 | 18.3 | 22.9 | 2.52 | 15 | 34 | 9.599e-02 |  |
| medium | ragged | default | 4 | 111 | 16.1 | 20.4 | 2.47 | 15 | 38 | 3.520e-02 |  |
| medium | ragged | default | 6 | 134 | 18.0 | 23.4 | 3.19 | 15 | 83 | 9.181e-03 |  |
| medium | ragged | default | 8 | 111 | 18.4 | 22.9 | 2.90 | 11 | 100 | 9.884e-04 |  |
| medium | ragged | default | total | 507 | 70.8 | 89.6 | 11.08 | 56 | 255 |  | 1.7 |
| medium | ragged | one chunk (B = W) | 2 | 128 | 16.8 | 21.0 | 2.23 | 15 | 34 | 9.599e-02 |  |
| medium | ragged | one chunk (B = W) | 4 | 100 | 14.5 | 19.0 | 2.33 | 15 | 50 | 3.518e-02 |  |
| medium | ragged | one chunk (B = W) | 6 | 123 | 20.9 | 25.8 | 2.37 | 15 | 78 | 9.181e-03 |  |
| medium | ragged | one chunk (B = W) | 8 | 100 | 12.2 | 16.5 | 2.52 | 11 | 99 | 9.884e-04 |  |
| medium | ragged | one chunk (B = W) | total | 451 | 64.4 | 82.3 | 9.46 | 56 | 261 |  | 1.7 |
| medium | ragged | B = 16384 | 2 | 128 | 14.0 | 18.4 | 2.11 | 15 | 34 | 9.599e-02 |  |
| medium | ragged | B = 16384 | 4 | 100 | 13.4 | 17.9 | 2.65 | 15 | 51 | 3.518e-02 |  |
| medium | ragged | B = 16384 | 6 | 123 | 17.4 | 22.3 | 2.64 | 15 | 81 | 9.181e-03 |  |
| medium | ragged | B = 16384 | 8 | 100 | 13.1 | 17.8 | 2.45 | 10 | 88 | 9.884e-04 |  |
| medium | ragged | B = 16384 | total | 451 | 57.9 | 76.3 | 9.85 | 55 | 254 |  | 1.8 |
| medium | uniform | default | 2 | 320 | 27.3 | 35.4 | 3.14 | 15 | 34 | 9.599e-02 |  |
| medium | uniform | default | 4 | 218 | 20.5 | 27.7 | 3.29 | 15 | 44 | 3.519e-02 |  |
| medium | uniform | default | 6 | 287 | 30.7 | 39.9 | 3.66 | 15 | 73 | 9.182e-03 |  |
| medium | uniform | default | 8 | 189 | 20.6 | 27.8 | 3.10 | 9 | 83 | 9.884e-04 |  |
| medium | uniform | default | total | 1014 | 99.1 | 130.8 | 13.19 | 54 | 234 |  | 2.6 |
| medium | uniform | one chunk (B = W) | 2 | 290 | 27.3 | 34.6 | 4.62 | 15 | 34 | 9.599e-02 |  |
| medium | uniform | one chunk (B = W) | 4 | 196 | 18.7 | 26.1 | 3.15 | 15 | 48 | 3.518e-02 |  |
| medium | uniform | one chunk (B = W) | 6 | 265 | 28.0 | 36.4 | 3.71 | 15 | 92 | 9.181e-03 |  |
| medium | uniform | one chunk (B = W) | 8 | 167 | 17.8 | 24.2 | 2.98 | 9 | 84 | 9.884e-04 |  |
| medium | uniform | one chunk (B = W) | total | 918 | 91.8 | 121.4 | 14.46 | 54 | 258 |  | 1.7 |
| medium | uniform | B = 16384 | 2 | 290 | 23.6 | 30.9 | 2.96 | 15 | 34 | 9.599e-02 |  |
| medium | uniform | B = 16384 | 4 | 196 | 18.7 | 25.3 | 3.23 | 15 | 42 | 3.519e-02 |  |
| medium | uniform | B = 16384 | 6 | 265 | 25.5 | 34.4 | 4.38 | 15 | 93 | 9.181e-03 |  |
| medium | uniform | B = 16384 | 8 | 167 | 16.6 | 23.6 | 3.61 | 10 | 98 | 9.884e-04 |  |
| medium | uniform | B = 16384 | total | 918 | 84.3 | 114.1 | 14.18 | 55 | 267 |  | 1.7 |
| large | ragged | default | 4 | 153 | 19.4 | 28.1 | 5.89 | 15 | 88 | 1.703e-01 |  |
| large | ragged | default | 8 | 111 | 14.7 | 32.4 | 15.09 | 15 | 144 | 5.159e-02 |  |
| large | ragged | default | 12 | 134 | 19.6 | 60.4 | 38.97 | 15 | 227 | 1.716e-02 |  |
| large | ragged | default | 16 | 112 | 18.5 | 120.5 | 100.40 | 15 | 424 | 9.808e-04 |  |
| large | ragged | default | total | 510 | 72.1 | 241.4 | 160.35 | 60 | 883 |  | 29.0 |
| large | ragged | one chunk (B = W) | 4 | 130 | 15.4 | 23.9 | 6.07 | 15 | 88 | 1.703e-01 |  |
| large | ragged | one chunk (B = W) | 8 | 100 | 13.7 | 30.7 | 15.15 | 15 | 144 | 5.194e-02 |  |
| large | ragged | one chunk (B = W) | 12 | 123 | 19.0 | 60.4 | 38.84 | 15 | 237 | 1.713e-02 |  |
| large | ragged | one chunk (B = W) | 16 | 101 | 14.8 | 120.9 | 104.07 | 15 | 455 | 9.806e-04 |  |
| large | ragged | one chunk (B = W) | total | 454 | 62.9 | 235.8 | 164.13 | 60 | 924 |  | 27.7 |
| large | ragged | B = 65536 | 4 | 130 | 15.1 | 24.2 | 6.99 | 15 | 88 | 1.703e-01 |  |
| large | ragged | B = 65536 | 8 | 100 | 13.5 | 28.5 | 12.98 | 15 | 146 | 5.148e-02 |  |
| large | ragged | B = 65536 | 12 | 123 | 17.7 | 61.0 | 41.07 | 15 | 234 | 1.711e-02 |  |
| large | ragged | B = 65536 | 16 | 101 | 14.3 | 122.9 | 106.57 | 15 | 427 | 9.807e-04 |  |
| large | ragged | B = 65536 | total | 454 | 60.5 | 236.7 | 167.62 | 60 | 895 |  | 24.3 |
| large | uniform | default | 4 | 328 | 27.9 | 41.2 | 9.04 | 15 | 88 | 1.703e-01 |  |
| large | uniform | default | 8 | 210 | 21.4 | 45.6 | 21.19 | 15 | 151 | 5.127e-02 |  |
| large | uniform | default | 12 | 287 | 34.4 | 100.9 | 62.72 | 15 | 243 | 1.718e-02 |  |
| large | uniform | default | 16 | 218 | 27.0 | 171.0 | 138.21 | 15 | 493 | 9.806e-04 |  |
| large | uniform | default | total | 1043 | 110.7 | 358.7 | 231.15 | 60 | 975 |  | 33.9 |
| large | uniform | one chunk (B = W) | 4 | 298 | 28.4 | 42.4 | 9.36 | 15 | 88 | 1.703e-01 |  |
| large | uniform | one chunk (B = W) | 8 | 188 | 19.9 | 43.9 | 21.72 | 15 | 151 | 5.127e-02 |  |
| large | uniform | one chunk (B = W) | 12 | 265 | 33.3 | 99.1 | 60.46 | 15 | 243 | 1.718e-02 |  |
| large | uniform | one chunk (B = W) | 16 | 196 | 22.4 | 158.6 | 132.57 | 15 | 484 | 9.807e-04 |  |
| large | uniform | one chunk (B = W) | total | 947 | 104.0 | 344.0 | 224.11 | 60 | 966 |  | 25.3 |
| large | uniform | B = 65536 | 4 | 298 | 26.3 | 41.9 | 10.84 | 15 | 88 | 1.703e-01 |  |
| large | uniform | B = 65536 | 8 | 188 | 19.1 | 44.1 | 21.88 | 15 | 145 | 5.126e-02 |  |
| large | uniform | B = 65536 | 12 | 265 | 29.0 | 100.0 | 66.07 | 15 | 240 | 1.711e-02 |  |
| large | uniform | B = 65536 | 16 | 196 | 22.1 | 190.1 | 164.61 | 15 | 498 | 9.806e-04 |  |
| large | uniform | B = 65536 | total | 947 | 96.6 | 376.1 | 263.40 | 60 | 971 |  | 24.3 |

What compiles in one level (small ladder, ranks 3 to 4, 20,000 samples; `v4_names.py`), number and seconds:

| Where | Ragged, default | Ragged, one chunk | Uniform, default | Uniform, one chunk |
|---|---|---|---|---|
| all | 138, 16.3 s | 127, 14.2 s | 291, 26.5 s | 269, 24.4 s |
| engine calls outside CG (model, gradient, trial, references, forms) | 16, 4.7 s | 5, 2.9 s | 31, 5.0 s | 7, 2.8 s |
| the CG solve | 1, 1.3 s | 1, 1.3 s | 1, 0.9 s | 1, 0.9 s |
| the retraction | 58, 5.2 s | 58, 5.0 s | 105, 8.9 s | 105, 8.7 s |
| the frame at the new point | 33, 2.9 s | 33, 2.8 s | 108, 9.4 s | 108, 9.3 s |
| the rest (gauge projection, inner products, zero reference) | 30, 2.2 s | 30, 2.2 s | 46, 2.3 s | 48, 2.7 s |

- **One program per engine call gained a little everywhere it was tried.** Compiles fell by 9 to 11%, compile seconds by 6 to 15%, the first fit's wall time by 2 to 14%. The steady time
  was 15% (medium) and 20% (small) less on ragged and 33% less on small uniform; it was within 3% on large, and 10% more on medium uniform, where the number of CG iterations was also 10% higher.
- **It does not take the compiles from 300 to 30**, as the plan hoped. The engine's calls are few already. Two functions outside the engine, the retraction and the
  orthogonal frame at the new point, make 72% of the compiles of a ragged level and 79% of a uniform one, and half to three quarters of the seconds.
  Compiling each of those two as one program would save more than the setting does.
- In the small and medium ladders compiling is 70 to 80% of the wall time; in the large one 26 to 31%.
- Ragged and uniform reached the same training errors at each level, to two or three digits, on these problems. (The ledger of the design session had them apart; the
  target there had norm 3e17.) Uniform compiled twice as often and its steady time was 1.4 times that of ragged on the large ladder.

## V3. Which pair first

Time of one Hp with one step's pair changed, relative to the default; then the best combination found greedily. A step's row includes the default's own pair, so the spread
between a row's smallest entry and 1.00 shows the noise, up to about 5%.

**large jets exact uniform, W = 32768, chunk 0**: default 142.3 ms (again 141.2); greedy 0.976 of it with {'PWKCa,Caib,PWCb->WKCi': [0, 2], 'PWCa,Caib,PWKCb->WKCi': [0, 2]}

| step | (0, 1) | (0, 2) | (1, 2) |
|---|---|---|---|
| `PWKCa,Caib,P~WCi->PWKCb` | 1.04 | 1.04 | 0.99 |
| `PWCa,KCaib,P~WCi->PWKCb` | 1.02 | 1.02 | 1.00 |
| `PWCa,Caib,P~WKCi->PWKCb` | 1.02 | 1.03 | 1.00 |
| `Caib,P~WCi,PWKCb->PWKCa` | 1.04 | 1.00 | 1.04 |
| `KCaib,P~WCi,PWCb->PWKCa` | 1.02 | 1.00 | 1.03 |
| `Caib,P~WKCi,PWCb->PWKCa` | 1.02 | 1.00 | 1.01 |
| `PWKCa,Caib,PWCb->PWKCi` | 1.02 | 1.02 | 1.00 |
| `PWCa,KCaib,PWCb->PWKCi` | 1.01 | 1.02 | 1.00 |
| `PWCa,Caib,PWKCb->PWKCi` | 1.02 | 1.02 | 1.00 |
| `PWKCa,Caib,PWCi->PWKCb` | 1.00 | 1.01 | 1.00 |
| `PWCa,Caib,PWKCi->PWKCb` | 1.02 | 1.03 | 0.99 |
| `PWCa,KCaib,PWCi->PWKCb` | 1.01 | 1.01 | 0.99 |
| `Caib,PWCi,PWKCb->PWKCa` | 1.00 | 0.99 | 1.01 |
| `Caib,PWKCi,PWCb->PWKCa` | 1.02 | 1.00 | 1.02 |
| `KCaib,PWCi,PWCb->PWKCa` | 1.01 | 1.00 | 1.01 |
| `PWKCa,Caib,PWCb->WKCi` | 1.05 | 0.98 | 1.01 |
| `PWCa,Caib,PWKCb->WKCi` | 1.05 | 0.99 | 1.00 |
| `PWCa,KCaib,PWCb->WKCi` | 1.03 | 0.99 | 1.01 |
| `PWKCa,P~WCi,PWCb->KCaib` | 1.00 | 1.03 | 1.03 |
| `PWCa,PWKCi,PWCb->KCaib` | 1.00 | 1.01 | 1.01 |
| `PWCa,P~WCi,PWKCb->KCaib` | 1.00 | 1.04 | 1.03 |
| `PWKCa,PWCi,PWCb->KCaib` | 1.00 | 1.02 | 1.01 |
| `PWCa,P~WKCi,PWCb->KCaib` | 1.00 | 1.03 | 1.03 |
| `PWCa,PWCi,PWKCb->KCaib` | 1.00 | 1.01 | 1.02 |

**large jets gauss_newton ragged, W = 32768, chunk 0**: default 29.3 ms (again 28.6); greedy 0.988 of it with {'PWKCa,Caib,PWCb->WKCi': [1, 2]}

| step | (0, 1) | (0, 2) | (1, 2) |
|---|---|---|---|
| `PWKCa,Caib,P~WCi->PWKCb` | 1.07 | 1.07 | 1.03 |
| `PWCa,KCaib,P~WCi->PWKCb` | 1.08 | 1.05 | 1.03 |
| `PWCa,Caib,P~WKCi->PWKCb` | 1.07 | 1.03 | 1.09 |
| `Caib,P~WCi,PWKCb->PWKCa` | 1.02 | 1.02 | 1.08 |
| `KCaib,P~WCi,PWCb->PWKCa` | 1.03 | 1.05 | 1.07 |
| `Caib,P~WKCi,PWCb->PWKCa` | 1.02 | 1.03 | 1.02 |
| `PWKCa,Caib,PWCb->PWKCi` | 1.01 | 1.02 | 1.07 |
| `PWCa,KCaib,PWCb->PWKCi` | 1.02 | 1.02 | 1.05 |
| `PWCa,Caib,PWKCb->PWKCi` | 1.02 | 1.05 | 1.05 |
| `PWCa,Caib,PWKCi->PWKCb` | 1.01 | 1.02 | 1.05 |
| `Caib,PWKCi,PWCb->PWKCa` | 1.04 | 0.99 | 1.00 |
| `PWKCa,Caib,PWCb->WKCi` | 1.08 | 1.01 | 0.99 |
| `PWCa,Caib,PWKCb->WKCi` | 1.08 | 1.00 | 1.03 |
| `PWKCa,P~WCi,PWCb->KCaib` | 1.01 | 1.06 | 1.02 |
| `PWCa,P~WKCi,PWCb->KCaib` | 1.03 | 1.01 | 1.03 |
| `PWCa,P~WCi,PWKCb->KCaib` | 1.01 | 1.02 | 1.02 |

**large jets exact ragged, W = 32768, chunk 0**: default 77.3 ms (again 78.3); greedy 1.000 of it with {}

| step | (0, 1) | (0, 2) | (1, 2) |
|---|---|---|---|
| `PWKCa,Caib,P~WCi->PWKCb` | 1.08 | 1.06 | 1.07 |
| `PWCa,KCaib,P~WCi->PWKCb` | 1.05 | 1.05 | 1.06 |
| `PWCa,Caib,P~WKCi->PWKCb` | 1.05 | 1.04 | 1.04 |
| `Caib,P~WCi,PWKCb->PWKCa` | 1.05 | 1.00 | 1.06 |
| `KCaib,P~WCi,PWCb->PWKCa` | 1.03 | 1.01 | 1.05 |
| `Caib,P~WKCi,PWCb->PWKCa` | 1.02 | 1.01 | 1.04 |
| `PWKCa,Caib,PWCb->PWKCi` | 1.02 | 1.04 | 1.04 |
| `PWCa,KCaib,PWCb->PWKCi` | 1.02 | 1.04 | 1.05 |
| `PWCa,Caib,PWKCb->PWKCi` | 1.01 | 1.02 | 1.03 |
| `PWCa,Caib,PWKCi->PWKCb` | 1.02 | 1.06 | 1.04 |
| `Caib,PWKCi,PWCb->PWKCa` | 1.05 | 1.01 | 1.05 |
| `PWKCa,Caib,PWCb->WKCi` | 1.08 | 1.01 | 1.07 |
| `PWCa,Caib,PWKCb->WKCi` | 1.07 | 1.05 | 1.04 |
| `PWKCa,P~WCi,PWCb->KCaib` | 1.01 | 1.03 | 1.03 |
| `PWCa,P~WKCi,PWCb->KCaib` | 1.04 | 1.04 | 1.03 |
| `PWCa,P~WCi,PWKCb->KCaib` | 1.04 | 1.05 | 1.03 |
| `PWKCa,Caib,PWCi->PWKCb` | 1.03 | 1.04 | 1.05 |
| `PWCa,KCaib,PWCi->PWKCb` | 1.05 | 1.01 | 1.02 |
| `Caib,PWCi,PWKCb->PWKCa` | 1.04 | 1.04 | 1.09 |
| `KCaib,PWCi,PWCb->PWKCa` | 1.05 | 1.04 | 1.05 |
| `PWCa,KCaib,PWCb->WKCi` | 1.09 | 1.08 | 1.04 |
| `PWCa,PWKCi,PWCb->KCaib` | 1.03 | 1.03 | 1.04 |
| `PWKCa,PWCi,PWCb->KCaib` | 1.04 | 1.05 | 1.25 |
| `PWCa,PWCi,PWKCb->KCaib` | 1.04 | 1.24 | 1.03 |

**large jets exact ragged, W = 65536, chunk 8192**: default 246.3 ms (again 245.5); greedy 0.932 of it with {'PWKCa,Caib,P~WCi->PWKCb': [0, 1], 'PWCa,KCaib,P~WCi->PWKCb': [0, 2]}

| step | (0, 1) | (0, 2) | (1, 2) |
|---|---|---|---|
| `PWKCa,Caib,P~WCi->PWKCb` | 0.95 | 1.02 | 1.00 |
| `PWCa,KCaib,P~WCi->PWKCb` | 1.00 | 0.98 | 1.00 |
| `PWCa,Caib,P~WKCi->PWKCb` | 1.00 | 0.99 | 1.01 |
| `Caib,P~WCi,PWKCb->PWKCa` | 1.00 | 1.02 | 1.06 |
| `KCaib,P~WCi,PWCb->PWKCa` | 0.99 | 1.01 | 1.00 |
| `Caib,P~WKCi,PWCb->PWKCa` | 1.00 | 1.01 | 1.01 |
| `PWKCa,Caib,PWCb->PWKCi` | 1.01 | 0.98 | 1.00 |
| `PWCa,KCaib,PWCb->PWKCi` | 1.00 | 0.98 | 1.00 |
| `PWCa,Caib,PWKCb->PWKCi` | 1.00 | 0.98 | 0.99 |
| `PWCa,Caib,PWKCi->PWKCb` | 0.98 | 0.99 | 1.00 |
| `Caib,PWKCi,PWCb->PWKCa` | 1.01 | 1.00 | 1.02 |
| `PWKCa,Caib,PWCb->WKCi` | 1.01 | 1.01 | 1.01 |
| `PWCa,Caib,PWKCb->WKCi` | 0.99 | 1.02 | 0.99 |
| `PWKCa,P~WCi,PWCb->KCaib` | 1.00 | 1.00 | 0.98 |
| `PWCa,P~WKCi,PWCb->KCaib` | 1.00 | 0.99 | 1.00 |
| `PWCa,P~WCi,PWKCb->KCaib` | 1.01 | 1.00 | 1.00 |
| `PWKCa,Caib,PWCi->PWKCb` | 0.99 | 0.99 | 1.00 |
| `PWCa,KCaib,PWCi->PWKCb` | 0.99 | 0.98 | 1.00 |
| `Caib,PWCi,PWKCb->PWKCa` | 1.00 | 1.00 | 1.00 |
| `KCaib,PWCi,PWCb->PWKCa` | 0.99 | 1.00 | 0.99 |
| `PWCa,KCaib,PWCb->WKCi` | 0.99 | 1.00 | 1.00 |
| `PWCa,PWKCi,PWCb->KCaib` | 1.00 | 1.00 | 1.00 |
| `PWKCa,PWCi,PWCb->KCaib` | 1.00 | 1.00 | 1.00 |
| `PWCa,PWCi,PWKCb->KCaib` | 1.00 | 0.99 | 1.01 |

**large apply exact ragged, W = 16384, chunk 0**: default 9.8 ms (again 10.2); greedy 0.764 of it with {'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,KCaib,P~WCi->PWKCb': [1, 2]}

| step | (0, 1) | (0, 2) | (1, 2) |
|---|---|---|---|
| `PWKCa,Caib,P~WCi->PWKCb` | 0.96 | 1.01 | 0.81 |
| `PWCa,KCaib,P~WCi->PWKCb` | 1.01 | 1.00 | 0.90 |
| `PWCa,Caib,P~WKCi->PWKCb` | 1.01 | 1.02 | 1.04 |
| `Caib,P~WCi,PWKCb->PWKCa` | 0.97 | 0.96 | 1.00 |
| `PWCa,Caib,PWKCb->WKCi` | 1.01 | 1.05 | 1.04 |
| `PWCa,P~WCi,PWKCb->KCaib` | 0.99 | 1.04 | 1.05 |
| `KCaib,P~WCi,PWCb->PWKCa` | 1.01 | 0.99 | 0.99 |
| `Caib,P~WKCi,PWCb->PWKCa` | 1.04 | 1.00 | 1.01 |
| `PWKCa,Caib,PWCb->WKCi` | 0.99 | 1.08 | 1.02 |
| `PWCa,KCaib,PWCb->WKCi` | 1.04 | 1.01 | 1.05 |
| `PWKCa,P~WCi,PWCb->KCaib` | 0.99 | 1.01 | 1.03 |
| `PWCa,P~WKCi,PWCb->KCaib` | 1.02 | 1.03 | 1.00 |

- **With jets, no single pair and no combination was more than 10% faster than the default** (exact and GN, ragged and uniform). The best found was 7%, on the exact product in chunks of 8,192.
- **Apply without jets, exact product, 65,536 samples at once:** four of the twelve steps had a pair 10 to 14% faster, among them (1, 2) at `PWKCa,Caib,P~WCi->PWKCb` (0.86) and at `Caib,P~WCi,PWKCb->PWKCa` (0.87).
  That run was cut off by item 6 above before its greedy part, so its table is only in `results/logs/log_queue_v3_3.txt`.
- **The same product at 16,384 samples: 24% faster** with (1, 2) at the two `mu` steps `PWKCa,Caib,P~WCi->PWKCb` (0.81 alone) and `PWCa,KCaib,P~WCi->PWKCb` (0.90 alone).
  The first of them gains at both sample counts. It is the one place found where the default rule (smallest intermediate) leaves more than 10%.

## What was not run

- Budgets above 60 GB; other GPUs; mixed ranks or mode sizes; stacks K and C; entries batches; `hessian='switch'`; float32.
- Jets in the compile ledger (V4 is apply only, as asked).
- The fits of the five plans with B = 1.
