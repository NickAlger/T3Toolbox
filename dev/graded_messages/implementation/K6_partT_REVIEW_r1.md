SIGN OFF

# K6 part T: build review, round 1

The reviewer of K6's build (Claude), 2026-12-04. Reviewed: the working tree on `k6-wip` (19 files against `HEAD`
`4c26e338`: eleven test files, two pages, six examples; nothing under `t3toolbox/`), frozen at 17:37 CT into
`scratchpad/k6_build_reviewer/T/` (`b_snap.sh`); the handover `K6_partT_HANDOVER.md`; against decision 163 and note
§5.2 / prose §4. The comparison's "before" is my own part A record (`runs/A*`, `K6_partA_REVIEW_r1.md` §4).

**Verdict: SIGN OFF, no finding.** Part T can be committed as it stands, and part R built on it.

## 1. What I ran, and what it showed

| check | result |
|---|---|
| no library change | `diff -r` of `t3toolbox/` between my frozen A and T: identical |
| the suite on T, `-n 2 -v`, with my witness (`b_suite.sh`) | **2,055 passed, 7 skipped, 1 xfailed, 95,790 subtests**, exit 0 (44:15) |
| tally by node and subtest label (`r2_tally.py`), my A log against my T log | **2,063 SAME**: nothing NEW, GONE, RELABELLED, FEWER; no outcome changed. Against the builder's `k6/partT_suite_v.log.gz`: 2,063 SAME |
| **the value witness** (`b_witness.py compare runs/A runs/T`): per node, every outermost call of a K6 function by its old or new name, normalized to (operation, kind, order, the arguments' hash) -> the result's hash or raise type, with which result leaves are inputs | **0 DIFFER, 0 ONLY, 0 REORDERED, 0 WORDS**; 184 nodes SAME-VALUES (converted: the same calls, the same kinds, the same results, through the new names), 20 SAME (part A's own tests, untouched), 1,859 with no K6 call; **13,530 calls on each side** |
| the old names left | at run time on T (the witness): 58 calls in **8 nodes, exactly the nodes of the handover's §3**, each by its subject: the unknown kinds and the entries kind refused (raises), the short scales the new faces would count, the jit test's "a packed probe array" cases (F7's acceptance), and in `test_slot_by_slot_and_the_round_trip` **the entries kind only** (12 calls); statically (`k6/k6_sites.py` on T): the same 17 call lines, none in examples or pages |
| mutants on the identical library, kill sets before and after the conversion (`b_mutants.py`, 11 mutants of the new functions, targets the six converted test files of values: `test_jets`, `test_data_preparation`, `test_sampling_typed`, `test_type_laws`, `test_block_sums`, `test_frontend_sampling`) | 11 of 11 killed on both trees; **no kill lost**; every mutant gains killers on T (the converted tests now exercise the new functions: 1 to 6 more killing nodes each) |
| the two pages (`python -m doctest -v`), on A and on T | `fitting_and_optimization.md` 114 and 115 passed (the table line added), `numerical_contracts.md` 26 and 26 |
| the six examples, on A then on T, serially (`b_examples.sh`; the seconds masked) | all twelve runs rc 0; three byte for byte (`_flat`, `fit_hilbert_uniform_probe_derivatives_newton_cg`, `fit_shared_factors_jetted_probes`), three the same but for the seconds (the total fit time; `fit_probe_display` the per-iteration time column, 3 lines). Outputs: `scratchpad/k6_build_reviewer/examples/` |

## 2. Read by hand

- **The 34 variable-kind sites** (handover §2, `k6/partT_progress.md`): every dict is keyed `'probe'` to the probe
  function and `'apply'` to the apply function (every dict literal of the diff read); the entries norms go to
  `entries_data_block_norms(y)` by an explicit `if kind == 'entries'`; `sweep_models` keeps the file's own key
  expression; `_derivative_data._scale` keeps its packed branch. The witness confirms each site's kind at run time
  (a wrong key would show as another kind or a raise).
- **The entries kind of the converters' round-trip loop** (`test_jets.py`, `test_slot_by_slot_and_the_round_trip`):
  `dict(TO_TAYLOR, entries=lambda order, y: jets.derivatives_to_taylor('entries', order, y))` calls today's function,
  and the test's assertions on its result stand: **an honest keep, not a stand-in** (decision 163 (2)). The witness
  shows those 12 calls on the old function with the entries kind, the same values as on A.
- **`test_jax_absent`'s two scripts** (no witness reaches a subprocess): the requests script calls
  `probe_taylor_to_derivatives` where it called the probe kind; `_JETS_SCRIPT` keeps today's round trip for the entries
  kind only (`if kind == 'entries':`) and otherwise reads both converters, the norms (entries by name), both rescalings
  and the frontend's from dicts keyed right. Both nodes pass on T.
- **The examples and the pages**: each call takes the name of the kind it passed (four apply examples, two probe); the
  seven renamed docstring and comment lines (decision 165) name the right function; the one split comment reads
  correctly; the pages' helper keeps its `kind` and reads a two-entry table.

## 3. Notes (no finding)

- Part R inherits the old-name calls of the eight nodes listed in handover §3 (its table); my witness records of T
  (`runs/T.gw*.jsonl`, `runs/T_v.log.gz`) are part R's "before" for values: R should change only raises (each a
  table row) and keep every value.
- The machine: no other heavy process during this suite (a small `check_howdoi.py` of another session).
