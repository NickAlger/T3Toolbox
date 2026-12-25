# The closing GPU measurements of the performance arc: results

Library commit `6f8814ebb`, four NVIDIA A100 80 GB, 192 cores, jax 0.10.2, float64, one job per GPU, 2026-12-25. "Yesterday": `gpu_validation_2026-12-24/RESULTS.md`, commit `0d5ff1e6e`,
another machine of the same GPU and 128 cores. Problems: *medium* d = 6, mode size 64, ranks 8; *large* d = 8, mode size 128, ranks 16; targets of norm 1 with mode index i scaled by
1/(i+1)^2; unit-norm Gaussian vectors; fits from zero. *jets*: probes with first-order jets. *GN*: Gauss-Newton. *Hp*: one Hessian product. Times are medians of 5 to 11 after a warm-up,
blocked until ready. How to rerun: `README.md`.

## Suspected fault in the library: what a model holds outlives the model

Under `use_jit=True`, `newton_cg` does not free a model before it builds the next, as its comment and `plan_within`'s account say. The arrays of every earlier model stay until Python's
garbage collector happens to run.

- **Cause.** `partition_static` (`t3toolbox/backend/base/common.py`) has an inner recursive function `walk` that refers to itself and to the list `dynamic`: a reference cycle, which holds every
  array of the flattened object. jax flattens a model with it at each compiled call (the gradient, the quadratic forms, CG). `rebuild_static` has the same shape of cycle through its iterator.
- **Smallest reproduction** (numpy, no jax needed): `repro_partition_static.py` prints "still alive, freed after gc.collect()". `repro_which_call.py` shows it call by call;
  `repro_two_models.py` counts, on a CPU with the collector off, 0, 1, 2, 3, 4, 5 earlier models alive at the successive builds, exact and GN, ragged and uniform; 0 every time with `use_jit=False`.
- **What it costs.** One extra copy, at least, of what a model holds, at a time that depends on the collector: three exact fits with jets went over a 16 GB budget (17.3, 19.0 and 19.5 GB, M4);
  the one-GPU fits of M6 peak 8 and 16 GB higher than yesterday. Plain calls do not show it, and it is intermittent: most cases of M4 did not hit it in their three steps.
- **Test of the diagnosis**, on a scratch copy where the two helpers let go of the arrays (`lib_fixed.sh`, three added lines): no earlier model alive at any build, and the real peak over the prediction
  went from 1.254 to 1.021, from 1.222 to 1.012 and from 1.359 to 1.013. A GN fit of 12 steps (large, jets, 65,536 samples) peaked at 5.55 GB in place of 6.97.

## M2. Peak device memory of one engine call, compiled against eager

"Inputs": the bytes on the device before the call (sample, `y`, frame, held variables). "Ratio, inputs taken off": compiled over eager of what the call itself adds. The GN products have the default hold list held.
Each row is two fresh processes.

| layout | size | call | samples | inputs GB | peak GB, compiled | peak GB, eager | ratio of peaks | ratio, inputs taken off | XLA's scratch + output GB | ms, compiled | ms, eager | eager / compiled time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ragged | medium | probe, `mu nu` | 300,000 | 1.23 | 1.74 | 1.88 | 0.93 | 0.79 | 0.50 | 4.3 | 7.1 | 1.7 |
| ragged | medium | probe, `mu nu` | 1,000,000 | 3.17 | 4.85 | 5.39 | 0.90 | 0.76 | 1.68 | 12.3 | 13.9 | 1.1 |
| ragged | medium | probe, `z` | 300,000 | 1.23 | 2.30 | 2.61 | 0.88 | 0.78 | 1.06 | 5.9 | 10.6 | 1.8 |
| ragged | medium | probe, `z` | 1,000,000 | 3.17 | 6.79 | 7.69 | 0.88 | 0.80 | 3.52 | 17.4 | 19.6 | 1.1 |
| ragged | medium | apply, `f g` | 300,000 | 1.23 | 1.96 | 1.93 | 1.02 | 1.05 | 0.54 | 9.1 | 16.2 | 1.8 |
| ragged | medium | apply, `f g` | 1,000,000 | 3.18 | 4.97 | 5.51 | 0.90 | 0.77 | 2.31 | 26.0 | 29.8 | 1.1 |
| ragged | medium | probe with jets, `f g` | 300,000 | 3.69 | 8.74 | 11.89 | 0.74 | 0.62 | 5.03 | 54.5 | 144.9 | 2.7 |
| ragged | medium | probe with jets, `f g` | 1,000,000 | 12.49 | 30.34 | 39.61 | 0.77 | 0.66 | 17.86 | 171.9 | 257.3 | 1.5 |
| ragged | medium | apply, GN product | 300,000 | 1.66 | 2.60 | 2.36 | 1.10 | 1.35 | 0.94 | 13.9 | 20.0 | 1.4 |
| ragged | medium | apply, GN product | 1,000,000 | 4.62 | 8.28 | 6.94 | 1.19 | 1.58 | 3.66 | 46.3 | 43.3 | 0.9 |
| ragged | medium | probe with jets, GN product | 300,000 | 6.52 | 13.24 | 12.66 | 1.05 | 1.09 | 6.71 | 67.7 | 208.0 | 3.1 |
| ragged | medium | probe with jets, GN product | 1,000,000 | 21.55 | 44.12 | 41.94 | 1.05 | 1.11 | 22.06 | 215.6 | 335.8 | 1.6 |
| ragged | large | probe, `mu nu` | 100,000 | 0.95 | 1.61 | 1.74 | 0.93 | 0.84 | 0.59 | 6.9 | 10.2 | 1.5 |
| ragged | large | probe, `mu nu` | 300,000 | 2.46 | 4.37 | 4.80 | 0.91 | 0.82 | 1.77 | 18.5 | 20.8 | 1.1 |
| ragged | large | probe, `z` | 100,000 | 0.95 | 2.29 | 2.25 | 1.02 | 1.03 | 1.32 | 9.2 | 12.8 | 1.4 |
| ragged | large | probe, `z` | 300,000 | 2.46 | 6.41 | 6.18 | 1.04 | 1.06 | 3.96 | 24.9 | 28.4 | 1.1 |
| ragged | large | apply, `f g` | 100,000 | 0.95 | 1.74 | 1.74 | 1.00 | 1.01 | 0.79 | 13.2 | 22.0 | 1.7 |
| ragged | large | apply, `f g` | 300,000 | 2.46 | 4.77 | 4.80 | 0.99 | 0.99 | 2.31 | 34.9 | 40.7 | 1.2 |
| ragged | large | probe with jets, `f g` | 100,000 | 3.58 | 11.12 | 10.72 | 1.04 | 1.06 | 7.53 | 68.2 | 188.6 | 2.8 |
| ragged | large | probe with jets, `f g` | 300,000 | 9.83 | 30.95 | 31.31 | 0.99 | 0.98 | 20.81 | 197.0 | 281.4 | 1.4 |
| ragged | large | apply, GN product | 100,000 | 1.35 | 3.06 | 2.14 | 1.43 | 2.15 | 1.72 | 21.6 | 25.9 | 1.2 |
| ragged | large | apply, GN product | 300,000 | 3.73 | 9.30 | 5.99 | 1.55 | 2.46 | 5.57 | 67.7 | 62.0 | 0.9 |
| ragged | large | probe with jets, GN product | 100,000 | 6.01 | 15.26 | 11.44 | 1.33 | 1.70 | 9.27 | 86.8 | 271.7 | 3.1 |
| ragged | large | probe with jets, GN product | 300,000 | 17.35 | 47.97 | 33.35 | 1.44 | 1.91 | 30.89 | 250.9 | 377.3 | 1.5 |
| uniform | medium | probe, `mu nu` | 300,000 | 0.92 | 1.82 | 2.63 | 0.69 | 0.53 | 0.86 | 8.2 | 11.9 | 1.4 |
| uniform | medium | probe, `mu nu` | 1,000,000 | 3.07 | 5.95 | 8.56 | 0.70 | 0.53 | 2.88 | 24.1 | 31.9 | 1.3 |
| uniform | medium | probe, `z` | 300,000 | 0.92 | 2.71 | 4.22 | 0.64 | 0.54 | 1.57 | 13.0 | 18.2 | 1.4 |
| uniform | medium | probe, `z` | 1,000,000 | 3.07 | 8.96 | 13.90 | 0.64 | 0.54 | 5.25 | 36.7 | 47.8 | 1.3 |
| uniform | medium | apply, `f g` | 300,000 | 0.92 | 1.79 | 2.67 | 0.67 | 0.50 | 0.86 | 15.6 | 21.1 | 1.4 |
| uniform | medium | apply, `f g` | 1,000,000 | 3.08 | 5.96 | 8.79 | 0.68 | 0.50 | 2.88 | 41.9 | 50.2 | 1.2 |
| uniform | medium | probe with jets, `f g` | 300,000 | 3.69 | 9.60 | 15.68 | 0.61 | 0.49 | 5.91 | 103.1 | 115.8 | 1.1 |
| uniform | medium | probe with jets, `f g` | 1,000,000 | 12.29 | 32.00 | 51.80 | 0.62 | 0.50 | 19.71 | 327.1 | 368.9 | 1.1 |
| uniform | medium | apply, GN product | 300,000 | 1.42 | 2.75 | 3.66 | 0.75 | 0.59 | 1.34 | 22.8 | 27.0 | 1.2 |
| uniform | medium | apply, GN product | 1,000,000 | 4.69 | 8.78 | 12.05 | 0.73 | 0.56 | 4.10 | 62.6 | 70.7 | 1.1 |
| uniform | medium | probe with jets, GN product | 300,000 | 6.60 | 12.21 | 15.71 | 0.78 | 0.62 | 5.61 | 128.8 | 139.1 | 1.1 |
| uniform | medium | probe with jets, GN product | 1,000,000 | 21.50 | 40.19 | 51.80 | 0.78 | 0.62 | 18.69 | 412.9 | 440.8 | 1.1 |
| uniform | large | probe, `mu nu` | 100,000 | 0.82 | 1.78 | 2.56 | 0.70 | 0.55 | 0.91 | 10.1 | 13.5 | 1.3 |
| uniform | large | probe, `mu nu` | 300,000 | 2.46 | 5.19 | 7.49 | 0.69 | 0.54 | 2.73 | 28.4 | 34.7 | 1.2 |
| uniform | large | probe, `z` | 100,000 | 0.82 | 2.55 | 3.70 | 0.69 | 0.60 | 1.42 | 15.3 | 20.2 | 1.3 |
| uniform | large | probe, `z` | 300,000 | 2.46 | 7.64 | 11.06 | 0.69 | 0.60 | 4.26 | 43.4 | 53.3 | 1.2 |
| uniform | large | apply, `f g` | 100,000 | 0.82 | 1.73 | 2.56 | 0.68 | 0.52 | 0.91 | 19.0 | 24.6 | 1.3 |
| uniform | large | apply, `f g` | 300,000 | 2.46 | 5.19 | 7.53 | 0.69 | 0.54 | 2.77 | 52.5 | 59.7 | 1.1 |
| uniform | large | probe with jets, `f g` | 100,000 | 3.28 | 8.55 | 14.16 | 0.60 | 0.48 | 5.27 | 118.7 | 130.3 | 1.1 |
| uniform | large | probe with jets, `f g` | 300,000 | 9.83 | 25.65 | 41.94 | 0.61 | 0.49 | 15.82 | 341.0 | 373.2 | 1.1 |
| uniform | large | apply, GN product | 100,000 | 1.28 | 2.68 | 3.48 | 0.77 | 0.63 | 1.41 | 29.4 | 35.2 | 1.2 |
| uniform | large | apply, GN product | 300,000 | 3.69 | 8.49 | 10.80 | 0.79 | 0.68 | 4.80 | 83.3 | 89.5 | 1.1 |
| uniform | large | probe with jets, GN product | 100,000 | 5.94 | 10.95 | 14.19 | 0.77 | 0.61 | 5.02 | 149.2 | 159.4 | 1.1 |
| uniform | large | probe with jets, GN product | 300,000 | 17.20 | 32.26 | 42.08 | 0.77 | 0.61 | 15.05 | 429.4 | 452.3 | 1.1 |

ragged, 24 cases: ratio with the inputs taken off 0.62 to 2.46 (median 1.02); of the whole peaks 0.74 to 1.55 (median 1.01); eager over compiled time 0.9 to 3.1 (median 1.5)
  probe_munu: 0.79 0.76 0.84 0.82
  probe_z: 0.78 0.80 1.03 1.06
  apply_fg: 1.05 0.77 1.01 0.99
  jets_fg: 0.62 0.66 1.06 0.98
  apply_gn: 1.35 1.58 2.15 2.46
  jets_gn: 1.09 1.11 1.70 1.91
uniform, 24 cases: ratio with the inputs taken off 0.48 to 0.68 (median 0.54); of the whole peaks 0.60 to 0.79 (median 0.69); eager over compiled time 1.1 to 1.4 (median 1.2)
  probe_munu: 0.53 0.53 0.55 0.54
  probe_z: 0.54 0.54 0.60 0.60
  apply_fg: 0.50 0.50 0.52 0.54
  jets_fg: 0.49 0.50 0.48 0.49
  apply_gn: 0.59 0.56 0.63 0.68
  jets_gn: 0.62 0.62 0.61 0.61

- **Ragged: about level at the median, and it depends on the call.** For the calls that want sums or probes compiled takes 0.62 to 1.06 times the eager memory; for a GN product with held variables 1.09 to 1.11 (medium, jets), 1.35 to 1.58 (medium, apply)
  and 1.70 to 2.46 (large). The CPU's 2.1 to 2.7 for all calls does not carry over. Of the whole peak, inputs included, the largest ratio is 1.55.
- **Uniform: compiled takes 0.48 to 0.68 of the eager memory in all 24 cases.**
- **Time.** Compiled is 1.1 to 3.1 times faster warm, except the ragged apply GN product at the larger sample count, where it is 7 to 9% slower. The gain shrinks as the samples grow (at these sizes the
  contractions dominate, not the dispatch).
- A fit does not see the GN product's ratio: CG is one compiled program whatever `Plan(compiled=)` says. The whole ragged ladders of M3 peak at 1.8 against 1.5 GB (medium) and 30.9 against 29.0 (large) with `compiled=True` and `False`.
- The outputs agree between the two ways to 4e-16, relative. XLA's own figure (scratch + output) plus the inputs accounts for the compiled peaks to within 0.5 GB.
- **Two controls** (`m2_block.py`): making python wait for each contraction leaves the eager peaks the same to 0.01 GB, so they are not an effect of asynchronous dispatch; switching off XLA's dot merger
  leaves the compiled peaks where they were (15.29 against 15.26 GB for the large GN product with jets), so it is not the cause of the larger ones. I did not find what is.

## M3. The compile ledger of whole ladders

Each level is fitted twice from the same start: "first fit" compiles, "steady" is the second fit (it compiled nothing). "Yesterday's library, today's machine" is a control: this machine compiles the same
programs 1.6 to 2.0 times faster than yesterday's, so compare seconds with that row, and compiles with either.

| ladder | layout | library and plan | compiles | compile s | first fit s | steady s | Newton | CG | peak GB |
|---|---|---|---|---|---|---|---|---|---|
| small | ragged | yesterday | 643 | 80.0 | 100.9 | 11.51 | 72 | 782 | 0.1 |
| small | ragged | yesterday's library, today's machine | 643 | 45.4 | 61.0 | 10.90 | 71 | 750 | 0.1 |
| small | ragged | today | 70 | 19.9 | 25.0 | 2.39 | 72 | 782 | 0.1 |
| small | ragged | today, `compiled=False` | 726 | 54.6 | 71.8 | 11.16 | 71 | 768 | 0.1 |
| small | uniform | yesterday | 1330 | 141.7 | 184.0 | 19.52 | 70 | 785 | 0.2 |
| small | uniform | yesterday's library, today's machine | 1330 | 72.2 | 98.8 | 13.33 | 70 | 739 | 0.2 |
| small | uniform | today | 70 | 26.4 | 34.7 | 2.77 | 70 | 754 | 0.2 |
| small | uniform | today, `compiled=False` | 1424 | 83.7 | 114.0 | 14.88 | 71 | 777 | 0.2 |
| medium | ragged | yesterday | 507 | 70.8 | 89.6 | 11.08 | 56 | 255 | 1.7 |
| medium | ragged | yesterday's library, today's machine | 507 | 35.4 | 48.3 | 9.42 | 55 | 232 | 1.7 |
| medium | ragged | today | 56 | 16.5 | 22.2 | 3.71 | 56 | 267 | 1.8 |
| medium | ragged | today, `compiled=False` | 575 | 41.5 | 57.1 | 10.72 | 57 | 277 | 1.5 |
| medium | uniform | yesterday | 1014 | 99.1 | 130.8 | 13.19 | 54 | 234 | 2.6 |
| medium | uniform | yesterday's library, today's machine | 1014 | 54.9 | 76.9 | 12.79 | 54 | 257 | 2.6 |
| medium | uniform | today | 56 | 21.6 | 30.7 | 4.59 | 54 | 256 | 2.2 |
| medium | uniform | today, `compiled=False` | 1089 | 60.9 | 84.7 | 13.15 | 55 | 244 | 2.5 |
| large | ragged | yesterday | 510 | 72.1 | 241.4 | 160.35 | 60 | 883 | 29.0 |
| large | ragged | today | 56 | 21.5 | 179.1 | 154.37 | 60 | 904 | 30.9 |
| large | ragged | today, `compiled=False` | 578 | 44.6 | 213.7 | 163.67 | 60 | 908 | 29.0 |
| large | uniform | yesterday | 1043 | 110.7 | 358.7 | 231.15 | 60 | 975 | 33.9 |
| large | uniform | today | 56 | 27.9 | 244.1 | 211.69 | 60 | 960 | 27.4 |
| large | uniform | today, `compiled=False` | 1120 | 69.4 | 308.9 | 229.23 | 60 | 983 | 33.8 |

By level:

| ladder | layout | library and plan | level | compiles | compile s | first fit s | steady s | Newton | CG | train error |
|---|---|---|---|---|---|---|---|---|---|---|
| small | ragged | yesterday | 2 | 151 | 16.5 | 20.8 | 2.21 | 15 | 82 | 1.2502e-01 |
| small | ragged | yesterday | 3 | 134 | 16.1 | 20.2 | 2.28 | 15 | 102 | 5.6173e-02 |
| small | ragged | yesterday | 4 | 112 | 14.1 | 18.1 | 2.34 | 15 | 145 | 2.2532e-02 |
| small | ragged | yesterday | 5 | 134 | 17.8 | 22.3 | 2.50 | 15 | 190 | 8.2048e-03 |
| small | ragged | yesterday | 6 | 112 | 15.5 | 19.5 | 2.18 | 12 | 263 | 9.4257e-04 |
| small | ragged | today | 2 | 14 | 3.7 | 4.7 | 0.40 | 15 | 82 | 1.2502e-01 |
| small | ragged | today | 3 | 14 | 4.1 | 5.1 | 0.42 | 15 | 109 | 5.6173e-02 |
| small | ragged | today | 4 | 14 | 3.8 | 4.8 | 0.47 | 15 | 141 | 2.2546e-02 |
| small | ragged | today | 5 | 14 | 4.1 | 5.2 | 0.54 | 15 | 184 | 8.2259e-03 |
| small | ragged | today | 6 | 14 | 4.1 | 5.2 | 0.56 | 12 | 266 | 9.4257e-04 |
| small | ragged | today, `compiled=False` | 2 | 174 | 10.4 | 14.1 | 2.35 | 15 | 82 | 1.2502e-01 |
| small | ragged | today, `compiled=False` | 3 | 149 | 10.9 | 14.2 | 2.21 | 15 | 109 | 5.6173e-02 |
| small | ragged | today, `compiled=False` | 4 | 127 | 9.4 | 12.7 | 2.23 | 15 | 145 | 2.2532e-02 |
| small | ragged | today, `compiled=False` | 5 | 149 | 11.9 | 15.7 | 2.47 | 15 | 197 | 8.2037e-03 |
| small | ragged | today, `compiled=False` | 6 | 127 | 11.9 | 15.1 | 1.90 | 11 | 235 | 9.4257e-04 |
| small | uniform | yesterday | 2 | 320 | 30.3 | 38.4 | 3.93 | 15 | 82 | 1.2502e-01 |
| small | uniform | yesterday | 3 | 287 | 31.1 | 39.5 | 3.28 | 15 | 92 | 5.6178e-02 |
| small | uniform | yesterday | 4 | 218 | 22.0 | 30.1 | 3.25 | 15 | 162 | 2.2531e-02 |
| small | uniform | yesterday | 5 | 287 | 32.4 | 42.5 | 4.02 | 15 | 210 | 8.1701e-03 |
| small | uniform | yesterday | 6 | 218 | 25.9 | 33.5 | 5.04 | 10 | 239 | 9.4257e-04 |
| small | uniform | today | 2 | 14 | 4.9 | 6.6 | 0.40 | 15 | 82 | 1.2502e-01 |
| small | uniform | today | 3 | 14 | 4.8 | 6.4 | 0.46 | 15 | 86 | 5.6186e-02 |
| small | uniform | today | 4 | 14 | 4.9 | 6.5 | 0.61 | 15 | 154 | 2.2529e-02 |
| small | uniform | today | 5 | 14 | 5.8 | 7.7 | 0.67 | 15 | 196 | 8.1728e-03 |
| small | uniform | today | 6 | 14 | 5.9 | 7.5 | 0.63 | 10 | 236 | 9.4257e-04 |
| small | uniform | today, `compiled=False` | 2 | 350 | 17.3 | 23.2 | 3.05 | 15 | 82 | 1.2502e-01 |
| small | uniform | today, `compiled=False` | 3 | 304 | 18.3 | 24.3 | 3.06 | 15 | 102 | 5.6177e-02 |
| small | uniform | today, `compiled=False` | 4 | 233 | 13.6 | 19.6 | 3.03 | 15 | 155 | 2.2533e-02 |
| small | uniform | today, `compiled=False` | 5 | 304 | 18.6 | 25.3 | 3.12 | 15 | 191 | 8.1748e-03 |
| small | uniform | today, `compiled=False` | 6 | 233 | 15.9 | 21.7 | 2.62 | 11 | 247 | 9.4257e-04 |
| medium | ragged | yesterday | 2 | 151 | 18.3 | 22.9 | 2.52 | 15 | 34 | 9.5989e-02 |
| medium | ragged | yesterday | 4 | 111 | 16.1 | 20.4 | 2.47 | 15 | 38 | 3.5196e-02 |
| medium | ragged | yesterday | 6 | 134 | 18.0 | 23.4 | 3.19 | 15 | 83 | 9.1811e-03 |
| medium | ragged | yesterday | 8 | 111 | 18.4 | 22.9 | 2.90 | 11 | 100 | 9.8836e-04 |
| medium | ragged | today | 2 | 14 | 4.0 | 5.1 | 0.62 | 15 | 34 | 9.5989e-02 |
| medium | ragged | today | 4 | 14 | 4.4 | 5.6 | 0.67 | 15 | 50 | 3.5183e-02 |
| medium | ragged | today | 6 | 14 | 4.1 | 5.7 | 1.05 | 15 | 81 | 9.1811e-03 |
| medium | ragged | today | 8 | 14 | 4.0 | 5.8 | 1.37 | 11 | 102 | 9.8836e-04 |
| medium | ragged | today, `compiled=False` | 2 | 174 | 11.5 | 15.3 | 2.48 | 15 | 34 | 9.5989e-02 |
| medium | ragged | today, `compiled=False` | 4 | 126 | 9.2 | 13.0 | 2.52 | 15 | 51 | 3.5183e-02 |
| medium | ragged | today, `compiled=False` | 6 | 149 | 11.2 | 15.4 | 2.89 | 15 | 79 | 9.1812e-03 |
| medium | ragged | today, `compiled=False` | 8 | 126 | 9.5 | 13.5 | 2.83 | 12 | 113 | 9.8836e-04 |
| medium | uniform | yesterday | 2 | 320 | 27.3 | 35.4 | 3.14 | 15 | 34 | 9.5989e-02 |
| medium | uniform | yesterday | 4 | 218 | 20.5 | 27.7 | 3.29 | 15 | 44 | 3.5186e-02 |
| medium | uniform | yesterday | 6 | 287 | 30.7 | 39.9 | 3.66 | 15 | 73 | 9.1818e-03 |
| medium | uniform | yesterday | 8 | 189 | 20.6 | 27.8 | 3.10 | 9 | 83 | 9.8836e-04 |
| medium | uniform | today | 2 | 14 | 5.0 | 6.9 | 0.58 | 15 | 34 | 9.5989e-02 |
| medium | uniform | today | 4 | 14 | 5.1 | 6.9 | 0.82 | 15 | 50 | 3.5184e-02 |
| medium | uniform | today | 6 | 14 | 6.0 | 8.7 | 1.51 | 15 | 88 | 9.1807e-03 |
| medium | uniform | today | 8 | 14 | 5.5 | 8.3 | 1.69 | 9 | 84 | 9.8836e-04 |
| medium | uniform | today, `compiled=False` | 2 | 350 | 16.4 | 22.2 | 2.97 | 15 | 34 | 9.5989e-02 |
| medium | uniform | today, `compiled=False` | 4 | 233 | 12.8 | 18.0 | 3.23 | 15 | 47 | 3.5185e-02 |
| medium | uniform | today, `compiled=False` | 6 | 304 | 18.3 | 25.1 | 3.67 | 15 | 73 | 9.1823e-03 |
| medium | uniform | today, `compiled=False` | 8 | 202 | 13.4 | 19.5 | 3.28 | 10 | 90 | 9.8836e-04 |
| large | ragged | yesterday | 4 | 153 | 19.4 | 28.1 | 5.89 | 15 | 88 | 1.7026e-01 |
| large | ragged | yesterday | 8 | 111 | 14.7 | 32.4 | 15.09 | 15 | 144 | 5.1585e-02 |
| large | ragged | yesterday | 12 | 134 | 19.6 | 60.4 | 38.97 | 15 | 227 | 1.7157e-02 |
| large | ragged | yesterday | 16 | 112 | 18.5 | 120.5 | 100.40 | 15 | 424 | 9.8081e-04 |
| large | ragged | today | 4 | 14 | 4.5 | 9.2 | 4.03 | 15 | 88 | 1.7026e-01 |
| large | ragged | today | 8 | 14 | 4.8 | 18.4 | 13.04 | 15 | 145 | 5.1187e-02 |
| large | ragged | today | 12 | 14 | 7.2 | 46.2 | 38.06 | 15 | 238 | 1.7169e-02 |
| large | ragged | today | 16 | 14 | 4.9 | 105.3 | 99.23 | 15 | 433 | 9.8065e-04 |
| large | ragged | today, `compiled=False` | 4 | 176 | 11.7 | 19.1 | 5.99 | 15 | 88 | 1.7026e-01 |
| large | ragged | today, `compiled=False` | 8 | 126 | 9.4 | 25.1 | 14.61 | 15 | 142 | 5.1225e-02 |
| large | ragged | today, `compiled=False` | 12 | 149 | 12.7 | 52.8 | 38.69 | 15 | 231 | 1.7111e-02 |
| large | ragged | today, `compiled=False` | 16 | 127 | 10.8 | 116.7 | 104.37 | 15 | 447 | 9.8074e-04 |
| large | uniform | yesterday | 4 | 328 | 27.9 | 41.2 | 9.04 | 15 | 88 | 1.7026e-01 |
| large | uniform | yesterday | 8 | 210 | 21.4 | 45.6 | 21.19 | 15 | 151 | 5.1274e-02 |
| large | uniform | yesterday | 12 | 287 | 34.4 | 100.9 | 62.72 | 15 | 243 | 1.7176e-02 |
| large | uniform | yesterday | 16 | 218 | 27.0 | 171.0 | 138.21 | 15 | 493 | 9.8061e-04 |
| large | uniform | today | 4 | 14 | 4.9 | 12.3 | 6.21 | 15 | 88 | 1.7026e-01 |
| large | uniform | today | 8 | 14 | 6.2 | 24.6 | 17.29 | 15 | 146 | 5.1437e-02 |
| large | uniform | today | 12 | 14 | 10.3 | 67.8 | 56.15 | 15 | 235 | 1.7266e-02 |
| large | uniform | today | 16 | 14 | 6.5 | 139.5 | 132.04 | 15 | 491 | 9.8061e-04 |
| large | uniform | today, `compiled=False` | 4 | 358 | 18.2 | 29.8 | 8.85 | 15 | 88 | 1.7026e-01 |
| large | uniform | today, `compiled=False` | 8 | 225 | 14.0 | 35.2 | 19.28 | 15 | 139 | 5.1575e-02 |
| large | uniform | today, `compiled=False` | 12 | 304 | 21.9 | 85.6 | 60.87 | 15 | 245 | 1.7069e-02 |
| large | uniform | today, `compiled=False` | 16 | 233 | 15.3 | 158.3 | 140.24 | 15 | 511 | 9.8061e-04 |

What compiles in one level (small ladder, ranks 3 to 4, 20,000 samples, 6 steps; `v4_names.py`; number and seconds):

| Where | Ragged | Ragged, `compiled=False` | Uniform | Uniform, `compiled=False` |
|---|---|---|---|---|
| all of `newton_cg` | 14 | 149 | 14 | 304 |
| the retraction | 1, 0.35 s | 71, 3.16 s | 1, 2.14 s | 116, 5.17 s |
| the frame at the new point | 1, 0.33 s | 35, 1.70 s | 1, 0.85 s | 114, 5.15 s |
| engine calls (model, gradient, trial, reference, forms) | 5, 2.1 s | 16, 3.1 s | 5, 1.7 s | 31, 3.0 s |
| the CG solve | 1, 1.1 s | 1, 0.88 s | 1, 0.6 s | 1, 0.59 s |
| the zero reference's frame | 1, 0.06 s | 4, 0.11 s | 1, 0.05 s | 27, 0.60 s |
| the rest (Riesz map, inner products, scaling) | 5, 0.5 s | 22, 1.0 s | 5, 0.8 s | 15, 0.7 s |

- **Compiles per ladder: 56 to 70, from 507 to 1,330**: 14 a level on both layouts, at every level.
- **Against yesterday's library on this machine**: compile seconds 2.1 to 2.7 times less, the first fit 2.2 to 2.9 times faster, the steady fit 2.5 to 4.8 times faster (small and medium). The steady gain is the larger surprise:
  the retraction and the frame now run as programs.
- **`Plan(compiled=False)` is slower in every ladder**, cold and warm: the first fit takes 2.6 to 3.3 times as long on small and medium, 1.2 to 1.3 times on large; the steady fit 2.9 to 5.4 times on small and medium, 1.06 to 1.08 on large.
- Compiling is still 70 to 80% of the first fit on small and medium, and 11 to 12% on large (26 to 31% yesterday).
- Training errors per level are yesterday's to 0.8%, and to four digits at the first level and nearly so at the last; the levels between stop at 15 Newton steps, unconverged. CG counts differ a little (the default trust radius changed since).
- d = 6 ragged runs clean without yesterday's workaround, here and in every medium run.

## M1. `measured_plan`

| budget GB | problem | samples | call s | compiles | compile s | `plan_within`'s B | what the search changed | Hp ms, `plan_within`'s | Hp ms, measured | gain | peak GB, `plan_within`'s | peak GB, measured |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | large apply gauss_newton ragged | 524,288 | 23 | 31 | 18 | 65536 | B 262144 | 115.8 | 98.5 | 1.17 | 7.95 | 14.81 |
| 16 | large apply gauss_newton uniform | 524,288 | 35 | 35 | 29 | 131072 | B None, chunk_ndim None | 146.2 | 134.1 | 1.09 | 8.59 | 12.23 |
| 16 | large jets exact uniform | 131,072 | 72 | 41 | 50 | 32768 | B 65536, over_orders loop | 564.5 | 510.7 | 1.11 | 10.28 | 13.13 |
| 16 | large jets exact ragged | 131,072 | 140 | 38 | 107 | 8192 | B 16384 | 488.0 | 461.8 | 1.06 | 10.50 | 13.42 |
| 60 | large apply gauss_newton ragged | 2,162,688 | 67 | 31 | 18 | 65536 | B 131072 | 476.6 | 417.5 | 1.14 | 24.57 | 27.39 |
| 60 | large apply gauss_newton uniform | 2,162,688 | 100 | 35 | 30 | 131072 | sites_at_once True | 621.8 | 555.8 | 1.12 | 36.51 | 36.51 |
| 60 | large jets exact ragged | 524,288 | 197 | 40 | 103 | 8192 | B 32768 longer hold | 1942.1 | 1156.5 | 1.68 | 32.86 | 51.13 |
| 60 | large jets exact uniform | 524,288 | 158 | 43 | 50 | 32768 | B 131072, over_orders loop longer hold | 2255.3 | 1831.1 | 1.23 | 33.29 | 53.88 |
| 16 | medium apply gauss_newton ragged `pairs=True` | 1,557,504 | 190 | 102 | 142 | 262144 | B 524288, first_pairs {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2]} | - | - | - | - | - |

**large apply gauss_newton ragged, 16 GB** (start: B = 65536, hold kept)

| setting | value | ms | memory GB | kept |
|---|---|---|---|---|
| start | 65536 | 115.46 | 7.95 | yes |
| chunk | 32768 | 103.44 | 6.50 |  |
| chunk | 131072 | 99.24 | 10.06 |  |
| chunk | 262144 | 97.89 | 14.81 | yes |

**large apply gauss_newton uniform, 16 GB** (start: B = 131072, hold kept)

| setting | value | ms | memory GB | kept |
|---|---|---|---|---|
| start | 131072 | 147.25 | 8.28 | yes |
| chunk | 65536 | 154.96 | 6.96 |  |
| chunk | 262144 | 144.25 | 11.18 |  |
| chunk | None | 134.78 | 12.16 | yes |

**large jets exact uniform, 16 GB** (start: B = 32768, hold kept)

| setting | value | ms | memory GB | kept |
|---|---|---|---|---|
| start | 32768 | 563.40 | 10.23 | yes |
| chunk | 16384 | 905.19 | 9.26 |  |
| chunk | 65536 | 538.41 | 13.12 | yes |
| over_orders | loop | 510.58 | 13.12 | yes |

**large jets exact ragged, 16 GB** (start: B = 8192, hold kept)

| setting | value | ms | memory GB | kept |
|---|---|---|---|---|
| start | 8192 | 488.42 | 10.49 | yes |
| chunk | 4096 | 529.16 | 8.97 |  |
| chunk | 16384 | 461.85 | 13.42 | yes |
| over_orders | scan | 570.41 | 14.75 |  |

**large apply gauss_newton ragged, 60 GB** (start: B = 65536, hold kept)

| setting | value | ms | memory GB | kept |
|---|---|---|---|---|
| start | 65536 | 476.57 | 24.56 | yes |
| chunk | 32768 | 426.97 | 23.11 |  |
| chunk | 131072 | 417.39 | 27.33 | yes |
| chunk | 262144 | 437.99 | 33.41 |  |

**large apply gauss_newton uniform, 60 GB** (start: B = 131072, hold kept)

| setting | value | ms | memory GB | kept |
|---|---|---|---|---|
| start | 131072 | 621.85 | 25.76 | yes |
| chunk | 65536 | 638.17 | 23.76 |  |
| chunk | 262144 | 647.66 | 30.00 |  |
| chunk | 524288 | 699.61 | 38.50 |  |
| sites_at_once | True | 555.50 | 26.75 | yes |

**large jets exact ragged, 60 GB** (start: B = 8192, hold kept)

| setting | value | ms | memory GB | kept |
|---|---|---|---|---|
| start | 8192 | 1938.69 | 32.86 | yes |
| chunk | 4096 | 2114.93 | 31.33 |  |
| chunk | 16384 | 1837.93 | 35.78 |  |
| chunk | 32768 | 1216.55 | 38.54 | yes |
| over_orders | scan | 1416.00 | 38.72 |  |
| hold | ['xi', 'mu', 'nu', 'eta', 'r', 'w_tilde', 'xi_tilde', 'mu_tilde', 'nu_L', 'nu_L_tilde'] | 1155.33 | 51.12 | yes |

**large jets exact uniform, 60 GB** (start: B = 32768, hold kept)

| setting | value | ms | memory GB | kept |
|---|---|---|---|---|
| start | 32768 | 2255.07 | 32.78 | yes |
| chunk | 16384 | 3607.43 | 31.81 |  |
| chunk | 65536 | 2147.67 | 35.67 |  |
| chunk | 131072 | 2084.30 | 40.92 | yes |
| over_orders | loop | 1982.08 | 40.76 | yes |
| hold | ['xi', 'mu', 'nu', 'eta', 'r', 'w_tilde', 'xi_tilde', 'mu_tilde', 'nu_L', 'nu_L_tilde'] | 1831.69 | 53.64 | yes |

**medium apply gauss_newton ragged, 16 GB, `pairs=True`** (start: B = 262144, hold kept)

| setting | value | ms | memory GB | kept |
|---|---|---|---|---|
| start | 262144 | 64.34 | 8.16 | yes |
| chunk | 131072 | 63.74 | 7.07 |  |
| chunk | 524288 | 61.18 | 10.34 | yes |
| first_pairs | {'PWKCa,Caib,P~WCi->PWKCb': [0, 1]} | 61.63 | 10.34 |  |
| first_pairs | {'PWKCa,Caib,P~WCi->PWKCb': [0, 2]} | 56.59 | 10.35 |  |
| first_pairs | {'PWKCa,Caib,P~WCi->PWKCb': [1, 2]} | 47.03 | 11.06 | yes |
| first_pairs | {'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,KCaib,P~WCi->PWKCb': [0, 1]} | 46.61 | 11.06 |  |
| first_pairs | {'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,KCaib,P~WCi->PWKCb': [0, 2]} | 42.77 | 11.05 |  |
| first_pairs | {'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,KCaib,P~WCi->PWKCb': [1, 2]} | 41.60 | 10.49 | yes |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,Caib,P~WKCi->PWKCb': [0, 1]} | 41.99 | 10.49 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,Caib,P~WKCi->PWKCb': [0, 2]} | 45.32 | 10.35 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,Caib,P~WKCi->PWKCb': [1, 2]} | 43.93 | 9.65 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'Caib,P~WCi,PWKCb->PWKCa': [0, 1]} | 41.64 | 10.49 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'Caib,P~WCi,PWKCb->PWKCa': [0, 2]} | 53.88 | 9.68 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'Caib,P~WCi,PWKCb->PWKCa': [1, 2]} | 50.39 | 9.68 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,Caib,PWKCb->WKCi': [0, 1]} | 41.84 | 10.49 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,Caib,PWKCb->WKCi': [0, 2]} | 48.38 | 9.64 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,Caib,PWKCb->WKCi': [1, 2]} | 49.55 | 9.41 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,P~WCi,PWKCb->KCaib': [0, 1]} | 42.84 | 10.68 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,P~WCi,PWKCb->KCaib': [0, 2]} | 40.74 | 10.52 |  |
| first_pairs | {'PWCa,KCaib,P~WCi->PWKCb': [1, 2], 'PWKCa,Caib,P~WCi->PWKCb': [1, 2], 'PWCa,P~WCi,PWKCb->KCaib': [1, 2]} | 41.23 | 10.62 |  |

- **It finds the larger chunk.** On ragged exact jets at 60 GB: 32,768 for `plan_within`'s 8,192, and the longer hold list: 1156 ms for 1942, **1.68 times faster**. The ladder is yesterday's (491, 464, 309 ms for 131,072 samples; here 485, 459, 304 per 131,072).
  At 16 GB the 32,768 chunk did not fit; it chose 16,384 (1.06). On the other cases the gain is 1.09 to 1.23.
- **A call took 23 to 197 s and 31 to 43 compiles**, a quarter to four fifths of it compiling. The four searches of applies 23 to 100 s, of jets 72 to 197 s. For the ragged jets case at 60 GB the search took as long as about 250 products save.
- `over_orders='loop'` won over `'scan'` on uniform with jets, by 5%, and `'scan'` lost on ragged by 16 to 24%. `sites_at_once` won once, by 11% (uniform apply, 60 GB).
- The fresh-process times agree with the table's to about 1%. Their peaks are the table's to 0.6 GB, except uniform applies at 60 GB, 36.5 GB for 25.8 and 26.8: that is this script, which moves the packed batch with
  `jnp.asarray` and so holds it twice for a moment (yesterday's `repro_device_put.py`).
- **The start decides what it can see.** For applies with GN on ragged, 16,384 was the fastest chunk of yesterday's ladder; from a start of 65,536 the search tries 32,768 and the larger ones, and never 16,384.
- **`pairs=True`, medium.** Apply GN: finished in 190 s, 102 compiles: 61.2 to 41.6 ms, **1.47 times faster** from the pairs alone, (1, 2) at the two `mu` steps, where yesterday's search of the exact product also gained.
  Exact jets: stopped from outside at 20 minutes, at candidate 75, on the last of its 24 steps, so it was about to finish. No pair gained 3% (295 ms; the best was 290). No compile took minutes at this size.

## M4. `plan_within` with jets

| budget GB | batch share | problem | samples | B | hold | yesterday: B, hold | batch | held | working | predicted | real peak | ratio | ratio yesterday | over budget | Hp ms | Hp ms yesterday | at B/2 | at 2B | plan_within s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.45 | large apply GN uniform | 220,007 | 32,768 | kept | 32768, kept | 1.88 | 0.47 | 0.73 | 3.08 | 3.15 | 1.024 | 1.220 | no | 68.8 | 69.3 | 0.96 | 1.13 | 13 |
| 4 | 0.45 | large jets exact ragged | 55,007 | 4,096 | given up | 2048, given up | 1.88 | 0.00 | 1.63 | 3.51 | 3.65 | 1.041 | 1.059 | no | 223.8 | 264.3 | 1.16 | 0.91 | 69 |
| 4 | 0.45 | large jets exact uniform | 55,007 | 16,384 | given up | 8192, given up | 2.15 | 0.00 | 1.75 | 3.90 | 3.92 | 1.005 | 1.020 | no | 473.5 | 419.8 | 0.88 | 0.64 | 28 |
| 4 | 0.45 | large jets GN ragged | 55,007 | 8,192 | given up | 4096, given up | 1.88 | 0.00 | 1.64 | 3.52 | 3.66 | 1.040 | 1.038 | no | 75.2 | 84.0 | 1.09 | 1.08 | 37 |
| 4 | 0.45 | medium apply exact ragged | 584,007 | 65,536 | kept | 65536, kept | 1.82 | 0.42 | 1.73 | 3.98 | 4.15 | 1.044 | 1.048 | YES | 49.1 | 50.4 | 1.07 | 1.28 | 15 |
| 4 | 0.45 | medium jets exact ragged | 146,007 | 16,384 | given up | 8192, given up | 1.81 | 0.00 | 1.48 | 3.29 | 3.51 | 1.064 | 1.063 | no | 119.9 | 137.1 | 1.12 | 1.06 | 55 |
| 4 | 0.45 | medium jets GN ragged | 146,007 | 32,768 | given up | 16384, given up | 2.01 | 0.00 | 1.38 | 3.39 | 3.59 | 1.060 | 1.064 | no | 50.4 | 46.9 | 1.01 | 1.12 | 28 |
| 16 | 0.45 | large apply GN ragged | 878,007 | 65,536 | kept | 65536, kept | 7.52 | 1.78 | 2.63 | 11.93 | 12.13 | 1.016 | 1.016 | no | 202.5 | 203.3 | 0.87 | 0.85 | 8 |
| 16 | 0.45 | large apply GN uniform | 878,007 | 131,072 | kept | 131072, kept | 7.52 | 1.89 | 2.90 | 12.31 | 12.32 | 1.001 | 1.220 | no | 255.3 | 255.8 | 1.06 | 1.12 | 9 |
| 16 | 0.45 | large jets exact ragged | 220,007 | 8,192 | kept | 8192, given up | 7.25 | 5.33 | 2.98 | 15.55 | 19.51 | 1.254 | 1.007 | YES | 812.8 | 783.0 | 1.09 | 0.99 | 47 |
| 16 | 0.45 | large jets exact uniform | 220,007 | 32,768 | given up | 32768, given up | 7.52 | 0.00 | 3.06 | 10.58 | 10.60 | 1.002 | 1.024 | no | 1061.1 | 1069.3 | 1.56 | 1.10 | 26 |
| 16 | 0.45 | large jets GN ragged | 220,007 | 16,384 | given up | 16384, given up | 7.52 | 0.00 | 3.27 | 10.79 | 10.93 | 1.013 | 1.010 | no | 283.1 | 284.2 | 1.02 | 0.77 | 35 |
| 16 | 0.45 | medium jets exact ragged | 586,007 | 32,768 | kept | 32768, given up | 7.25 | 5.30 | 2.82 | 15.38 | 15.62 | 1.016 | 1.004 | no | 464.7 | 451.3 | 1.03 | 0.95 | 32 |
| 16 | 0.45 | medium jets GN ragged | 586,007 | 65,536 | kept | 65536, given up | 7.25 | 5.30 | 2.67 | 15.23 | 15.48 | 1.017 | 1.002 | no | 161.6 | 170.6 | 1.05 | 0.93 | 18 |
| 16 | 0.45, W even | large jets exact ragged | 196,608 | 8,192 | kept | - | 6.44 | 4.74 | 2.98 | 14.16 | 17.29 | 1.222 | - | YES | 722.3 | - | 1.10 | 0.96 | 48 |
| 16 | 0.45, W even | large jets exact uniform | 196,608 | 32,768 | kept | - | 6.44 | 4.83 | 2.72 | 13.99 | 19.01 | 1.359 | - | YES | 846.0 | - | 1.60 | 0.95 | 18 |
| 16 | 0.45, W even | large jets GN ragged | 196,608 | 16,384 | kept | - | 6.44 | 4.74 | 2.93 | 14.11 | 14.29 | 1.012 | - | no | 245.7 | - | 1.04 | 0.71 | 26 |
| 16 | 0.45, W even | medium jets exact ragged | 524,288 | 32,768 | kept | - | 6.44 | 4.71 | 2.82 | 13.98 | 13.98 | 1.000 | - | no | 412.2 | - | 1.03 | 0.96 | 34 |
| 16 | 0.45, W even | medium jets GN ragged | 524,288 | 65,536 | kept | - | 6.44 | 4.71 | 2.72 | 13.88 | 13.88 | 1.000 | - | no | 144.0 | - | 1.05 | 0.83 | 20 |
| 16 | 0.7 | large apply GN uniform | 1,366,007 | 131,072 | given up | 131072, given up | 11.82 | 0.00 | 3.17 | 15.00 | 15.01 | 1.001 | 1.574 | no | 488.8 | 489.2 | 1.01 | 1.07 | 13 |
| 16 | 0.7 | large jets exact ragged | 342,007 | 8,192 | given up | 1, given up | 11.27 | 0.00 | 3.22 | 14.50 | 14.61 | 1.008 | - | no | 1216.1 | - | 1.10 | 0.95 | 72 |
| 16 | 0.7 | large jets exact uniform | 342,007 | 32,768 | given up | 1, given up | 11.81 | 0.00 | 3.06 | 14.88 | 14.89 | 1.001 | - | no | 1678.5 | - | 1.48 | 1.04 | 26 |
| 16 | 0.7 | large jets GN ragged | 342,007 | 16,384 | given up | 1, given up | 11.27 | 0.00 | 3.27 | 14.55 | 14.66 | 1.007 | - | no | 423.4 | - | 1.06 | 0.81 | 40 |
| 16 | 0.7 | medium jets exact ragged | 911,007 | 32,768 | given up | 1, given up | 11.27 | 0.00 | 2.92 | 14.19 | 14.18 | 0.999 | - | no | 701.5 | - | 1.05 | 0.98 | 51 |
| 16 | 0.7 | medium jets GN ragged | 911,007 | 65,536 | given up | 1, given up | 11.27 | 0.00 | 2.92 | 14.19 | 14.19 | 1.000 | - | no | 263.4 | - | 1.03 | 0.85 | 28 |
| 16 | 0.7, W even | large jets exact ragged | 327,680 | 8,192 | given up | 8192, given up | 10.74 | 0.00 | 3.22 | 13.96 | 13.97 | 1.001 | 1.001 | no | 1158.1 | 1160.3 | 1.10 | 0.95 | 72 |
| 16 | 0.7, W even | large jets exact uniform | 327,680 | 32,768 | given up | - | 10.74 | 0.00 | 3.06 | 13.80 | 13.82 | 1.001 | - | no | 1526.4 | - | 1.55 | 0.95 | 25 |
| 16 | 0.7, W even | large jets GN ragged | 327,680 | 16,384 | given up | 16384, given up | 10.74 | 0.00 | 3.27 | 14.01 | 14.02 | 1.000 | 1.000 | no | 403.3 | 404.4 | 1.06 | 0.77 | 40 |
| 16 | 0.7, W even | medium jets exact ragged | 851,968 | 32,768 | given up | 32768, given up | 10.47 | 0.00 | 2.91 | 13.38 | 13.38 | 1.000 | 1.000 | no | 651.1 | 653.6 | 1.06 | 0.98 | 53 |
| 16 | 0.7, W even | medium jets GN ragged | 851,968 | 65,536 | given up | 65536, given up | 10.47 | 0.00 | 2.92 | 13.38 | 13.38 | 1.000 | 1.003 | no | 244.2 | 244.6 | 1.03 | 0.92 | 29 |
| 60 | 0.45 | large apply GN uniform | 3,293,007 | 131,072 | kept | 131072, kept | 27.94 | 7.01 | 2.90 | 37.86 | 37.92 | 1.002 | 1.474 | no | 951.4 | 952.4 | 1.03 | 0.98 | 9 |
| 60 | 0.45 | large jets exact ragged | 824,007 | 8,192 | kept | 8192, given up | 27.11 | 19.94 | 2.99 | 50.03 | 50.48 | 1.009 | 1.003 | no | 3030.6 | 2914.7 | 1.09 | 0.96 | 50 |
| 60 | 0.45 | large jets exact uniform | 824,007 | 32,768 | kept | 32768, given up | 27.92 | 20.94 | 2.72 | 51.57 | 52.76 | 1.023 | 1.233 | no | 3659.1 | 3959.4 | 1.57 | 0.95 | 18 |
| 60 | 0.45 | large jets GN ragged | 824,007 | 16,384 | kept | 16384, given up | 27.38 | 20.13 | 2.94 | 50.46 | 50.77 | 1.006 | 1.002 | no | 1038.9 | 1028.9 | 1.03 | 0.72 | 26 |
| 60 | 0.45 | medium jets exact ragged | 2,197,007 | 32,768 | kept | 32768, given up | 27.38 | 20.04 | 2.85 | 50.27 | 50.41 | 1.003 | 1.000 | no | 1745.4 | 1695.1 | 1.02 | 0.96 | 30 |
| 60 | 0.45 | medium jets GN ragged | 2,197,007 | 65,536 | kept | 65536, given up | 27.38 | 20.04 | 2.70 | 50.12 | 50.28 | 1.003 | 1.000 | no | 609.7 | 641.0 | 1.06 | 0.83 | 21 |

uniform: 10 cases, real peak over prediction 1.001 to 1.359
ragged: 26 cases, real peak over prediction 0.999 to 1.254

- **No case has a chunk of one sample**; the five of yesterday have B = 8,192 to 65,536. The chunk doubled in the cases at 4 GB.
- **The hold list is kept** in all five jets cases at 60 GB and in 8 of 10 at 16 GB with the batch at 0.45. It is given up at 4 GB and with the batch at 0.7 of the budget, where there is no room for it.
- **The prediction is right to 0.999 to 1.064 in 33 of 36 cases.** The other three are over the budget, 1.22 to 1.36, all exact fits with the list kept, from the cycle described at the top. With the list given up a stale model weighs nothing, which is why yesterday did not show it.
- Uniform rows that were 1.02 to 1.57 are now 1.001 to 1.024, apart from that one.
- The medium apply exact control at 4 GB is still 4% over (4.15 GB): the allocator's rounding, as yesterday. Leaving about 0.5 GB aside covers it.
- **Keeping the list gained nothing here for ragged exact products with jets** (3031 ms for 2915 given up, 813 for 783, 465 for 451) and little for GN (610 for 641, 162 for 171); uniform exact gained 8%. This is less than the sixth that the docs state for GN.

## M5. A ragged fit with many modes

Mode size 12, ranks 3, 3,000 samples, 4 Newton steps from zero, GN. No numbers from yesterday.

| kind | d | samples | `compiled` | compiles | compile s | trace s | first run s | second run s | third run s | Newton | CG | last objective | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| apply | 32 | 3,000 | True | 14 | 7.9 | 1.2 | 10.4 | 0.53 | 0.49 | 4 | 6 | 1.5395e-34 | 0.12 |
| apply | 32 | 3,000 | False | 176 | 12.4 | 0.5 | 17.3 | 3.43 | 3.26 | 4 | 6 | 1.5395e-34 | 0.12 |
| apply | 64 | 3,000 | True | 14 | 14.1 | 2.3 | 18.5 | 0.97 | 0.98 | 4 | 8 | 1.7386e-77 | 0.13 |
| apply | 64 | 3,000 | False | 176 | 15.6 | 0.8 | 23.8 | 6.18 | 6.07 | 4 | 8 | 1.7386e-77 | 0.13 |
| jets | 32 | 3,000 | True | 14 | 22.1 | 3.9 | 28.0 | 0.70 | 0.66 | 4 | 14 | 2.3265e-29 | 0.21 |
| jets | 32 | 3,000 | False | 202 | 20.8 | 1.4 | 34.5 | 10.73 | 10.67 | 4 | 14 | 2.3265e-29 | 0.21 |
| jets | 64 | 3,000 | True | 14 | 46.5 | 7.8 | 58.1 | 1.35 | 1.30 | 4 | 7 | 2.2350e-70 | 0.42 |
| jets | 64 | 3,000 | False | 202 | 32.6 | 2.5 | 59.4 | 20.54 | 20.81 | 4 | 7 | 2.2350e-70 | 0.42 |

- **First run: level at d = 64 with jets (58.1 against 59.4 s), and `compiled=True` faster in the other three** (28.0 against 34.5 s; applies 10.4 against 17.3 and 18.5 against 23.8). Compiling does cost more at d = 64 with jets (46.5 against 32.6 s), but running operation by operation costs 20 s a fit.
- **Second run: 6 to 15 times faster with `compiled=True`.** So with `compiled=False` a fit gains nothing here even if it is run once.
- The values are tiny (a unit vector's apply falls off with d); both ways take the same path and reach the same objective.

## M6. One GPU against four

| kind | Hessian | samples | B | GPUs | when | Hp ms | build+gradient ms | s per warm Newton step | warm fit s | first fit s | CG | peak GB per GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| apply | gauss_newton | 4,194,304 | 65536 | 1 | yesterday | 921.0 | 638.1 | 6.45 | 38.68 | 59.0 | [4, 5, 6, 6, 5, 5] | 45.15 |
| apply | gauss_newton | 4,194,304 | 65536 | 1 | today | 922.6 | 610.1 | 6.30 | 37.82 | 43.7 | [4, 5, 6, 6, 5, 5] | 53.28 |
| apply | gauss_newton | 4,194,304 | 65536 | 4 | yesterday | 233.0 | 241.2 | 2.03 | 12.16 | 43.4 | [4, 5, 6, 6, 5, 5] | 13.27, 13.29, 13.29, 13.29 |
| apply | gauss_newton | 4,194,304 | 65536 | 4 | today | 231.6 | 202.1 | 1.65 | 9.91 | 21.1 | [4, 5, 6, 6, 5, 5] | 15.30, 15.34, 15.34, 15.34 |
| jets | exact | 786,432 | 16384 | 1 | yesterday | 2750.4 | 833.2 | 10.50 | 41.98 | 100.7 | [1, 1, 4, 4] | 50.98 |
| jets | exact | 786,432 | 16384 | 1 | today | 2752.1 | 804.8 | 10.75 | 42.98 | 70.6 | [2, 3, 3, 3] | 66.87 |
| jets | exact | 786,432 | 16384 | 4 | yesterday | 658.7 | 441.7 | 3.41 | 13.62 | 109.5 | [2, 1, 4, 4] | 18.31, 18.28, 18.28, 18.28 |
| jets | exact | 786,432 | 16384 | 4 | today | 653.5 | 335.6 | 2.67 | 10.68 | 57.8 | [2, 3, 3, 3] | 18.31, 18.28, 18.28, 18.28 |

- yesterday, apply: Hp 3.95 times faster on four GPUs, build+gradient 2.65, warm fit 3.18; objectives apart by at most 1.5e-13, relative
- yesterday, jets: Hp 4.18 times faster on four GPUs, build+gradient 1.89, warm fit 3.08; objectives apart by at most 1.2e-14, relative
- today, apply: Hp 3.98 times faster on four GPUs, build+gradient 3.02, warm fit 3.82; objectives apart by at most 1.5e-13, relative
- today, jets: Hp 4.21 times faster on four GPUs, build+gradient 2.40, warm fit 4.02; objectives apart by at most 3.5e-15, relative

`tests/test_samples_on_devices.py` on the four real GPUs: 12 passed, 72 subtests, 6 minutes (yesterday 14 and 84; the tests of the weights that depend on the sample are gone).

- **Hp 3.98 and 4.21 times faster on four GPUs, a warm fit 3.8 and 4.0 times** (yesterday 3.95, 4.18, 3.2 and 3.1): the part that did not depend on the samples shrank when the retraction and the frame became programs.
- The objectives agree to 1.5e-13 and 3.5e-15. The CG counts of the jets fit differ from yesterday's (the trust radius) but are the same on one and four GPUs, where yesterday's were not.
- **Peaks on one GPU are higher than yesterday, 53.3 GB for 45.2 and 66.9 for 51.0**: by what a model holds, as the cycle described at the top would do (these two I did not rerun on the scratch copy). On four GPUs applies went from 13.3 to 15.3 GB; the jets fit did not change.

## Not run

- `measured_plan(pairs=True)` with exact jets to its end; the time of a product under the plan of the apply search with pairs.
- Entries; stacks; float32; budgets other than those above; M2 for exact products.
