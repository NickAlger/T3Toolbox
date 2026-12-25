# The performance design session of 2026-12

The record of the session that produced `../PLAN.md`: a first draft of the design (2026-12-23), a battery of
measurements on four A100 80 GB GPUs (2026-12-24, jax 0.10.2), and the design's second draft. Nothing here is library
code. The numbers are one machine's; what they are evidence for, and their limits, is in `findings.html`, section E.

| File | What |
|---|---|
| `findings.html` | **start here.** Findings B1 to B20, the maintainer's questions against the data, the second draft, the limits |
| `first_draft.html` | the first draft: what the code did on 2026-12-23 (section A), what an option is (section B). Its sections C to G are superseded by `findings.html` |
| `RESULTS_LOG.md` | every table of the GPU session in the order it arrived; later entries correct earlier ones (the reruns with XLA's dot merger off) |
| `results.tar.gz` | the raw result lines, one JSON object per case: `gpu_*.jsonl` (first pass), `nomerge_*.jsonl` (reruns), `E6_memory`, `E8_shard*`, `F*` (follow-ups), `S_steps_*` (single contractions), `ledger*` (whole fits), `cpu.jsonl`, and the compiled programs of one case at two chunk sizes (`hlo_*`) |
| `harness/` | the harness: `README.md` (commands, how to read a result line), `SPEC.md` (what it measures), `cases*.py` (the battery), `pivot.py`, `analyze_steps.py`, `analyze_model.py` (tables), `fit_ledger.py` (the compile ledger of a whole fit), `pod_*.sh` (how the machine was driven), `p1_scan_chunks.py`, `p3_hooks_check.py` (two prototypes) |
| `harness/prototype_hooks.diff` | the four hooks the harness sets, as a diff against the library at commit `8417861b2`: the first pair of a contraction, the carried jet, loop or scan over the orders, sites at once. The harness imports a copy of the library with this diff applied |
| `scouts/` | four reports read from the code on 2026-12-23, with file and line references of that day, and the scripts behind their counts |

To rerun a table: unpack `results.tar.gz` into a folder and give `harness/pivot.py` the files, for example
`python harness/pivot.py RESULTS/nomerge_*.jsonl --tag E2 --where op=gn --rows kind,r,n,order --cols first_pair --value us`.

Once the settings of `../PLAN.md` are in the library, the hooks are no longer needed and the harness can import the
library itself: that port is part of the plan's slice 4.
