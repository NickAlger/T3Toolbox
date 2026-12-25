# The measuring harness: specification

For the agent building it. Read this whole page first.

## Purpose

T3Toolbox (repo `<the repository>`, branch `graded-messages`; `CLAUDE.md` at its root gives the vocabulary:
the batch groups `W`, `K`, `C`, ragged and uniform layouts, the sampling engine) is about to get performance options:
chunking of the sample stack, the order of contractions, and others. Before anything is decided we measure the engine
as it is, on synthetic problems, on a rented machine with four A100 GPUs that is paid by the hour. **Your job is the
harness: code that measures one case in one process and writes one JSON line, plus a runner.** It must be correct and
robust when it reaches the GPU machine, so it is tested here on the laptop CPU at tiny sizes first. No timings from
the laptop are wanted as results.

What to measure and on which cases (the battery) is decided by the orchestrating session, which writes the case lists.
You provide the case schema, a smoke list and the machinery.

## Ground rules

- **Do not modify the repository.** Everything lives in `<this folder>/`.
- The library to import is the scratch copy `<a copy of the library with the prototype hooks>` (put it first
  on `PYTHONPATH`). It is the branch's library plus four prototype hooks (below). Do not edit it; if you need a hook
  changed, say so in your report.
- Python: `python` (jax 0.10.2, numpy 2.4). The GPU machine will have the
  same jax version.
- The laptop has 13 GB shared with other work: keep every run under about 2 GB and a couple of minutes; one run at a
  time. Do not spawn sub-agents. Do not run the repository's test suite.
- The drive is exFAT: no symlinks, no file modes to rely on. Run scripts as `python file.py`.
- Facts about the engine and the fitting layer, read from the code today, are in
  `scouts/01_engine_execution.md` and `03_optimization_loop.md`. Read
  both before designing: they name the functions and line numbers you need (`fit_variables`, `sampling_variables`,
  `_HOLD_LIST`, `LocalModel.hvp`, `HeldVariables`, the batch classes, `pack_batch`).
- `prototypes/p1_scan_chunks.py` is a working example of a scan over chunks around the engine, on ragged raw data,
  with `memory_analysis`.

## The prototype hooks (already in `proto_lib`; `rules.py` here sets them)

`rules.set_hooks(first_pair=, carrier=, form=, sites=)`, called once per process before anything is traced:

| Field | Values | What it changes |
|---|---|---|
| `first_pair` | `'default'`, or a key of `rules.FIRST_PAIR_RULES` | which pair every three-operand contraction does first |
| `carrier` | `'default'`, or a key of `rules.CARRIER_RULES` | which jet a product carries, among jets tied in slots |
| `form` | `'default'`, `'loop'`, `'scan'` | products of jets by a Python loop or a scan |
| `sites` | `'scan'`, `'vmap'` | per-site maps on uniform jax: one site at a time, or all at once |

`contractions.PROTO_LOG` collects `(step string, shapes, pair)` for every hooked contraction traced.

## A case

One JSON object. Fields (give every field a default; unknown fields are an error):

| Group | Field | Meaning |
|---|---|---|
| problem | `kind` | `'probe'`, `'apply'`, `'entries'` |
| | `layout` | `'uniform'` (the main one) or `'ragged'` |
| | `d`, `N`, `n`, `r` | number of modes; mode size; Tucker rank; interior TT rank (boundary legs 1). One value each, the same at every mode |
| | `n_pad`, `r_pad` | uniform only: padded widths, at least `n`, `r`; default equal to them |
| | `order` | the jet shape, a list: `[]`, `[2]`, `[1, 1]` |
| | `leaf_slots` | jet sizes of the input sample, a list as long as `order`; default 2 on each jet axis (a line) |
| | `dtype` | `'float64'` or `'float32'` |
| | `seed` | |
| sample layout | `chunk` | samples per chunk, `B` |
| | `n_chunks` | chunks per device, `A` (1: no scan) |
| | `n_shards` | devices, `S` (1: no sharding) |
| operation | `op` | below |
| | `driver` | `'whole'`, `'scan'`, `'scan2'`, `'shard'` |
| | `inner` | for `'scan2'`: the inner number of sub-chunks `A2`; the inner chunk is `B / A2` |
| variant | `first_pair`, `carrier`, `form`, `sites` | the hooks |
| | `backend` | `'jax'` (jit) or `'numpy'` or `'jax_eager'` |
| | `matmul_precision` | `null` or a value of jax's `jax_default_matmul_precision` |
| control | `min_time`, `min_reps`, `compare_float64`, `count_equations` | measuring options |

Always enable `jax_enable_x64` and control precision by the dtype of the arrays.

## The problem

Synthetic, well scaled, built through the library so that the objects are exactly what a fit would hand the engine:

- A random T3 of the given shape and ranks, then its base point (orthonormal frame and centers) through the manifold
  geometry, on the requested layout. On uniform, pad to `n_pad`, `r_pad`.
- A sample with unit-norm rows for probe and apply (random integer indices for entries), data `y` random normal.
  Build the batch with the library's batch classes (packed for uniform).
- A direction: any coordinates of the right shape (for instance the Riesz image of the gradient on one chunk).
- **Sample layout: chunk-major.** Generate the `S * A` chunks as separate batches of `B` samples and stack every array
  on new leading axes `(S, A)`. A scan over the leading axis then hands the engine one ordinary batch per step, with
  no slicing inside. Held variables that a scan emits are chunk-major in the same way.

## Operations (`op`)

Each is one engine call through the fitting layer's funnel (`bfit.fit_variables`, or `sv.sampling_variables` if that is
cleaner), as the optimizer makes it. Read `LocalModel` in `backend/optimization/fitting.py` for the exact `want` and
arguments of each.

| `op` | Engine call | Needs |
|---|---|---|
| `build` | `f`, returning the hold list (`xi, mu, nu, eta, r`, as the kind holds them) | nothing |
| `value` | `f` only, nothing returned for holding | nothing |
| `fg` | `f, g` in one call | nothing |
| `grad` | `g` | held |
| `gn` | `JtJp` | held, direction |
| `gn_nohold` | `JtJp` | direction |
| `exact` | `JtJp, Kp` in one call | held, direction as coordinates and as core directions |

For the ones that need held variables, run `build` first (not timed) with the same driver. Anything the optimizer does
around the engine call that does not scale with the samples (lifting a direction to core directions, the Riesz map) is
done once outside the timed function and passed in.

## Drivers

| `driver` | What |
|---|---|
| `whole` | one call on one batch of `B` samples; requires `A = S = 1` |
| `scan` | `lax.scan` over the `A` chunks: sums accumulate in the carry, outputs that keep `W` are stacked |
| `scan2` | two levels. Outer scan over `A`. Inside one outer chunk: stage 1 computes, for all `B` samples at once, the sweep-type variables (the chains and leaves) that the block readouts read, as outputs; stage 2 is an inner scan over `A2` sub-chunks of `B / A2` samples that computes the blocks from them as held variables. For `grad` and `gn`. Find a legal split with `sv.computed_names` and the `HeldVariables` slots. **Do this last; if the engine refuses the split, stop and report what it refused.** |
| `shard` | `jax.shard_map` over the leading shard axis on a mesh of `S` devices, the `scan` driver inside each device, `psum` on the sums; outputs that keep `W` stay sharded. Inputs are placed with their sharding before timing |

## What one case records

| Field | How |
|---|---|
| `compile_s` | wall time of `jit(fn).lower(*args).compile()` |
| `xla_temp_bytes`, `xla_argument_bytes`, `xla_output_bytes` | `compiled.memory_analysis()`; `null` where unavailable |
| `n_equations` | traced equations, scan bodies counted once; only if `count_equations` |
| `first_call_s` | the first call after compiling |
| `steady_median_s`, `steady_min_s`, `steady_reps` | repeated calls, each ended by `block_until_ready`, until `min_time` seconds and `min_reps` calls |
| `samples` | `S * A * B` |
| `gpu_peak_bytes`, `gpu_bytes_in_use` | `device.memory_stats()` where available |
| `n_compiles`, `compile_events_s` | backend compiles counted through `jax.monitoring` during the case |
| `checksums` | for every output array: its 2-norm and the sum of its entries, as float64 |
| `rel_err_vs_float64` | if `compare_float64` and the case is float32: run the same problem in float64 in the same process and record, per output, the largest relative difference |
| `error` | on any exception, its type and message (an out-of-memory failure is a result, not a crash of the battery) |
| `env` | jax and numpy versions, device kind and name, host name, time |

For `backend: 'numpy'` and `'jax_eager'` there is no compile step: record the timings and checksums only.

## The step-level experiment (`steps.py`)

Separate from the engine: time one contraction under each first pair. A step case has a class and sizes:

| Class | Grouped string | Operands |
|---|---|---|
| `sweep` | `'PWCa,Caib,P~WCi->PWCb'` | carried `F + W + (a,)`, core `(a, n, b)`, leaf `F_leaf + W + (n,)` |
| `trunk` | `'PWCa,Caib,PWKCb->PWKCi'` | left `F + W + (a,)`, core, right `F + W + K + (b,)` |
| `readout` | `'PWKCa,P~WCi,PWCb->KCaib'` | three sample operands, summed over `W` |

called through `contractions.jet_contract` with `lens`, `order` and `over_orders`, so jets are covered. Fields: `W`,
`a`, `n`, `b`, `order`, `leaf_slots`, `K`, `dtype`, `backend` (`numpy`, `jax` jit, on whatever device the process
sees), `first_pair`, `carrier`, `form`. Record the timings as above, the pairs actually taken (`PROTO_LOG`), and for
each traced contraction `rules.pair_costs` of the pair taken.

## The runner (`run.py`)

`python run.py --cases FILE.jsonl --out RESULTS.jsonl --device gpu:K | cpu [--timeout SECONDS]`

- one subprocess per case, with `CUDA_VISIBLE_DEVICES` set for `gpu:K` (all devices for a sharded case, given as
  `--device gpu:0,1,2,3`), and `XLA_FLAGS=--xla_force_host_platform_device_count=S` for a sharded case on `cpu`;
- skips a case whose key (a hash of its JSON) already has a line in the output, so a stopped run resumes;
- a per-case timeout; a failed or timed-out case writes a line with `error`;
- the persistent compilation cache stays off (compile time is one of the measurements);
- an option to set `XLA_PYTHON_CLIENT_PREALLOCATE=false` for the cases where peak memory is the point.

## Local check (`smoke.jsonl`, `check_smoke.py`)

A smoke list at tiny sizes that reaches every `op`, every driver, the three kinds, both layouts, each hook value at
least once, `order` `[]`, `[2]` and `[1, 1]`, float32 with `compare_float64`, a sharded case on four pretend CPU
devices, and the step cases. `check_smoke.py` reads the results and asserts **plan invariance**: all cases that share a
problem and an `op` have the same checksums to 1e-9 relative (float64), whatever the driver and the hooks. A failure
there is a finding to report, not something to paper over.

## Deliver

The files, a `README.md` with the commands, and a report: what works, what the engine refused, any place where the
spec was changed and why, and the smoke results. Also a `pod_setup.sh` that installs `jax[cuda12]==0.10.2`, `numpy`
and `opt_einsum` with pip into the machine's Python, prints the GPUs jax sees, and runs the smoke list on one GPU.
