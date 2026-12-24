# The measuring harness

Measures the sampling operations of a fit on synthetic problems, one case per process, one JSON line per result.
What is measured and why: `SPEC.md`. Below, `PY` is the interpreter (laptop: `python`).

| File | What |
|---|---|
| `problem.py` | the case schema with its defaults (`DEFAULTS`); the synthetic problem |
| `kernels.py` | the engine call of each `op`; the drivers `whole`, `scan`, `scan2`, `shard` |
| `measure.py` | one engine case in this process: compile, timings, memory, checksums |
| `steps.py` | one contraction under each first pair; one case, or a whole list in one process |
| `run.py` | the runner: a process per case, resumes, timeouts |
| `rules.py` | sets the prototype hooks of `../proto_lib` |
| `smoke.jsonl`, `check_smoke.py` | the harness's own test |
| `pod_setup.sh` | installs jax on the GPU machine and runs the smoke list there |

## Commands

```bash
# the smoke list and its check (about 6 minutes on the laptop)
PY run.py --cases smoke.jsonl --out results/smoke_cpu.jsonl --device cpu --timeout 300
PY check_smoke.py results/smoke_cpu.jsonl --cases smoke.jsonl

# a list on one GPU; sharded cases on four; peak memory as the point
PY run.py --cases cases/E1_chunk.jsonl  --out results/E1.jsonl --device gpu:0
PY run.py --cases cases/E8_shard.jsonl  --out results/E8.jsonl --device gpu:0,1,2,3
PY run.py --cases cases/E6_memory.jsonl --out results/E6.jsonl --device gpu:0 --no-preallocate

# one case, printed
PYTHONPATH=../proto_lib JAX_PLATFORMS=cpu PY measure.py --case '{"kind": "apply", "op": "fg", "order": [2]}'

# a step list in one process (run.py takes step lists too, one process per case)
PYTHONPATH=../proto_lib JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 PY steps.py --cases cases/S_steps_jax_float64.jsonl --out results/S.jsonl

# on the GPU machine, with bench/ and proto_lib/ side by side
bash pod_setup.sh
```

Lists on different GPUs can run at the same time, each with its own `--out` file (two runs must not share one).

## Reading a result

- **Failures are results**: `error`, `error_phase` (`problem`, `held`, `compile`, `calls`, `checksums`, `process`, ...),
  and every field measured before it. A case with any line in the output, failed or not, is not run again: delete the
  line to repeat it. An unusable device stops the run and records nothing.
- **`tucker_ranks`, `tt_ranks`** are the ranks used: those asked for, cut to minimal ranks, which a fit has.
  `padded_widths` are the array sizes, not cut. `n_data` and `n_unknowns` say whether the problem is determined.
- **One problem, many layouts**: the `S A B` samples depend only on the problem fields, the seed and their number.
- **`compile_s`** includes tracing, given alone as `lower_s`. `n_compiles` and `compile_events_s` are the whole process's,
  the held variables' build included. `steady_n_compiles` should be 0.
- **`gpu_peak_bytes`** is the process's peak, which jax cannot reset. For an operation with held variables the build ran
  before it: `gpu_peak_before_bytes` is the peak until then, and a peak equal to it says only that the operation needed
  no more. Of several devices, the largest. `xla_*_bytes` are of one device.
- **`first_pairs`**: how many three-operand contractions were traced with each first pair; zeros when no rule is set.
- **`rel_err_vs_float64`**: per array, the largest difference over the largest entry of the float64 result. The float32
  problem is the rounded float64 one, so the rounding of the inputs is in it.
- In a step result `contractions` has the costs of all three pairs for each traced contraction; `pair` is null under
  `first_pair: default`, where the library or jax chooses. `proto_log` is the library's own log.
- `scan2` with `op: gn` computes `JtJp` as the gradient seeded by `M J p`; see `kernels.two_stages`.
