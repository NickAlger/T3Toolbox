# Ragged against uniform on one fit: the check of 2026-12-24

Why this exists: a whole-fit run of the design session reached a training error of 0.70 on the ragged layer and 0.97
on the uniform one (same problem, same data). The maintainer asked whether that was a bug. The answer, with the
numbers, is in `../PLAN.md`, section "The ledger question": a bug in the retraction shared by both layers (fixed the
same day, tests `tests/backend/test_retraction_scale.py`) and a test problem with too few effective samples.

These are the scripts and raw results of that check, kept as a dated record. They run against the library as it was
on that day.

| File | What it does |
|---|---|
| `layers_check.py` | one fit (one layout) on a synthetic apply problem, through a rank ladder from zero or from one random start; prints and saves, per level, the training error, a validation error on fresh samples without noise, the error of the target's T3-SVD truncation, and every Newton step's record. Options: `--unit 1` scales the target to norm 1, `--decay 2` scales every mode by diag(1/i^2) |
| `show_rows.py`, `cmp.py` | print the saved Newton steps of runs side by side |
| `retract_check.py` | the retraction alone: how much the retracted tensor changes when its inputs change by 1e-13, at a given norm (args: d N n r step norm) |
| `svd_check.py` | `t3svd` alone on a random T3: round trip, truncation, a sum truncated back |
| `tails.py` | how heavy-tailed the data is: `(sum y^2)^2 / sum y^4` over the sample count |
| `pod_queue.sh`, `pod_small.sh` | the queues run on a machine with four A100 (paths of that machine) |
| `results.tar.gz` | the saved runs: `runs_*` the first pass, target as `TuckerTensorTrain.randn` gives it (norm 3e17); `runs2_*` the same with the target at norm 1; `runs3` the smaller problem with 12,500 to 1,000,000 samples; `sweep_*`, `f_rows` two layers from one common start over sizes, compiled on a GPU and in plain numpy; `fix_cmp` one unscaled fit before the fix and after |

Tags of the runs (`pod_queue.sh`): A15, A60 noise 1e-3 with 15 and 60 Newton steps per level; C no noise, 100 steps;
D60, D0 with decay 2; E1, E2 other draws of the data; F one common random start at the true rank; a trailing `u`
means the target at norm 1.
