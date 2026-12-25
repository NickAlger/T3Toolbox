# The closing GPU measurements of the performance arc: how to rerun each

Library commit `6f8814ebb`; four NVIDIA A100 80 GB, 192 cores (Xeon Platinum 8470), jax 0.10.2, numpy 2.5.5; 2026-12-25. Results: `RESULTS.md`; raw lines:
`results/*.jsonl`; full output: `results/logs/`. Yesterday's lines, for comparison: `results/yesterday/`, from `gpu_validation_2026-12-24/`.

Environment of every run: `JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.95 PYTHONPATH=<library>`, and
`CUDA_VISIBLE_DEVICES=k` for a one-GPU job. Run from this folder, with `mkdir -p results/logs`.

The whole session: `bash make_queues.sh; bash chain.sh` (the paths `/root/work/...` in `worker.sh` and `chain.sh` are the rented machine's).
`make_queues.sh` holds every command line. `python3 tables.py m1|...|m6` prints the tables from the raw lines; `python3 make_results.py` writes `RESULTS.md` from them and `results_text.md`.

| Measurement | Script | One case |
|---|---|---|
| M1 `measured_plan` | `measured_plan_gpu.py` | `--kind jets --layout ragged --budget 60e9 --step search`, then `--step within`, then `--step measured`; `--pairs 1` for the pairs |
| M2 peak of one call | `m2_peak.py` | `--case jets_gn --size large --layout ragged --W 100000 --compiled 0` |
| M2 controls | `m2_block.py` | the same with `--block 1` (eager, waiting for each contraction); or under `XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0` |
| M3 the ledger | `v4_ledger.py` | `--ladder medium --layout ragged --compiled 1` |
| M3 what compiles, from where | `v4_names.py` | `--layout ragged --compiled 1` |
| M3 control: the library of 2026-12-24 | that day's `v4_ledger.py` and `problems.py`, unchanged, in `old/`, with `PYTHONPATH` at commit `0d5ff1e6e` | `results/v4_old.jsonl` |
| M4 `plan_within` | `v1_plan_within.py` | `plan ...` then `run ...` with the same arguments |
| M4 where the peak grows | `m4_trace.py` | `--hessian exact --layout ragged --W 196608 --B 8192` |
| M4 on a scratch copy without the reference cycle | `lib_fixed.sh`, then `extra.sh` | `results/v1_fixed.jsonl.run`; the traces are in `results/logs/queue_extra_*.txt` |
| The cycle, on a CPU | `repro_partition_static.py`, `repro_which_call.py`, `repro_two_models.py exact ragged` | `JAX_PLATFORMS=cpu` |
| M5 many modes | `m5_many_modes.py` | `--kind jets --d 64 --compiled 0` |
| M6 four devices | `v2_devices.py` | `--kind apply --hessian gauss_newton --W 4194304 --B 65536 --devices 4` (needs four GPUs) |

`problems.py` holds the test problems, as on 2026-12-24 but without the workaround for six modes. `worker.sh GPU QUEUE` runs command lines off a queue.
`fetch.sh HOST PORT KEY` copies the raw results back.

## Added when this folder was put in the repository (2026-12-25)

A dated record: the scripts ran against the library at commit `6f8814ebb` on a rented machine with four A100 80 GB
(its paths are in the scripts). The fault it found, a finished model's arrays not freed, was fixed the same day
(`48cc846c7`); `results/v1_final.jsonl.run` and the `log_final_*` files are the three over-budget cases rerun with that
fix. What was decided from these results: `../PLAN.md`, section "State on 2026-12-25", and the closing page
`../REPORT_2026-12-25.html`.
