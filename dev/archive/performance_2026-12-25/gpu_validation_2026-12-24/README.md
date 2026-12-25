# The performance settings on real GPUs: how to rerun each check

Library commit `0d5ff1e6e`; machine: four NVIDIA A100 80 GB, 128 cores, jax 0.10.2, numpy 2.5.5, python 3.12 (December 2026). The results are in
`RESULTS.md`; the raw lines in `results/`.

Environment of every run: `JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=<library>`, and `CUDA_VISIBLE_DEVICES=k` for a
one-GPU job. Run from this folder, with `mkdir -p results`.

| Check | Script | Run | Raw results |
|---|---|---|---|
| V0 the settings' tests | `v0_tests.sh` | `bash v0_tests.sh 0`; the devices test alone: `bash v0_tests.sh 0,1,2,3 samples_on_devices` | `v0_0.txt`, `v0_0,1,2,3.txt` |
| V1 `plan_within` against the real peak | `v1_plan_within.py` | `plan`, then `run` with the same arguments (two processes); the cases are in `queue_v1` | `v1.jsonl`, `v1.jsonl.run` |
| V1 what makes the difference | `v1_trace.py`, `v1_where.py`, `repro_double_input.py`, `repro_device_put.py` | see each docstring | `logs/` |
| V1 time against chunk size | `v1_chunks.py` | the list is in `chain.sh` | `v1_chunks.jsonl` |
| V2 one GPU against four | `v2_devices.py` | `--devices 1` and `--devices 4`, with `XLA_PYTHON_CLIENT_MEM_FRACTION=.95` | `v2.jsonl` |
| V2 what a user meets | `v2_awkward.py` | four GPUs visible | `v2_awkward.txt` |
| V3 which pair first | `v3_first_pairs.py` | the list is in `chain.sh` | `v3.jsonl` |
| V4 the compile ledger | `v4_ledger.py` | the list is in `queue_v4` | `v4.jsonl` |
| V4 what compiles, and from where | `v4_names.py` | `--layout ragged --chunk 0` | `logs/` |

- `problems.py`: the test problems, shared. It switches off one check of the library that misreads ragged tensors with six modes
  (`repro_d6.py`, `repro_d6_eager.py`; see `RESULTS.md`). Remove those lines once that is fixed.
- `worker.sh GPU QUEUE`: takes command lines off a queue file, one job per GPU at a time. `chain.sh`, `last.sh`: the order of the session.
- `tables.py v1|v2|v3|v4|chunks`: prints the tables of `RESULTS.md` from `results/`.
- `last2.sh`: the chunk ladder with XLA's dot merger off. `v3_slow_compile.py`: the first pairs that take minutes to compile.
- `queue_v1` is the list as first written. Added during the session: the jets cases at batch share 0.7 again with `--multiple 65536`, because the plans
  for an odd number of samples came out with B = 1; two of those five were run as `plan` only.
- `RESULTS.md` is written by `make_results.py` from `results_text.md` and the tables. `results/logs/` has the full output of every run.

## Added when this folder was put in the repository (2026-12-24)

A dated record: the scripts ran against the library at commit `0d5ff1e6e`, on a rented machine with four A100 80 GB
(its paths are in the scripts). `problems.py` switches one check of the library off for six modes; that fault was
fixed the same day (`4b17aa2e5`), as was the retraction's loss of accuracy with the norm (`cf6565cd0`), which is why
every target here has norm 1. What was decided from these results: `../PLAN.md`.
