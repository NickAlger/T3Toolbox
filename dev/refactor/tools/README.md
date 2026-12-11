> The gate script `run_gate.sh` and its helpers `timed.py` and `versions.py` moved to `tools/` at the repository
> root on 2026-12-07; where this folder's notes write `dev/refactor/tools/run_gate.sh`, read `tools/run_gate.sh`.

# Tools of the refactor

The gate script and the small helpers that the slices of the refactor used. They were moved here from the
old notes folder on 2026-12-05 (their paths were adjusted; each still finds the repository root from its
own location). What each is for and how the gate was used is described in `../10_PROCESS.md`, section 8.

| File | What it does |
|---|---|
| `run_gate.sh` | The gate: the full suite, the doctests, the documentation build and the other steps, strictly one after another, each timed. Read its header for the options. |
| `timed.py` | Runs one step for the gate and records its wall time and peak memory. |
| `versions.py` | Prints the versions of Python, numpy, jax and the test tools into the gate's log. |
| `inventory.py`, `inventory_names.json` | Counts and lists uses of the old sampling names across the tree (the names were frozen at slice P0). |
| `tally.py` | Compares two `pytest -v` logs test by test (outcomes and subtest counts). This is slice K1's version and carries K1's table of renamed tests. |
| `any_table.py` | Lists the `typ.Any` annotations in the signatures changed since a base commit. The audit of `typ.Any` (start of the matcher arc, `../08_ROADMAP.md`) begins from this. |
| `kept_text_check.py` | Shows which top-level statements of the library changed text since a base commit, to confirm that untouched functions were left untouched. |
| `BASELINE_laptop.md` | The suite's time and memory on the maintainer's laptop at the start of the laptop work. |

Other slice-specific scripts (batteries, mutation runs, witnesses) stayed with their slices' records under
`dev/archive/graded_messages_2026-12-05/implementation/`. They assume their old location and are kept as
records, not as tools.
