NOT YET: review incomplete (the runs are not yet read; findings 1 to 6 so far, none blocking)

# K1 part 3, build review, round 1

Reviewer 7 (Claude), 2026-12-01. The working tree on `k1-wip` (uncommitted part 3, against `HEAD` `e4845f98`), the
handover `K1_part3_HANDOVER.md`, `k1/prose_edits.md` §2 as signed off, rulings 47 to 53. My plan:
`k1/REVIEWER7_PLAN.md`. Every number below is from a run of mine unless it says otherwise.

## 1. My dense model against the built functions

`PYTHONPATH=<repo> python -B k1/reviewer_tools/part3_pins.py --api new --old-jets <a6167bdb's jets.py>`:
**3,337 checks, 0 failed.** (Output kept in scratch.) What passed:
- **The three metrics** against loops over every index (float64, no broadcasting in the oracle):
  - probe ragged (lists and tuples in, a tuple out) and packed (one array out, bitwise the ragged mode by mode,
    padding exactly zero);
  - apply;
  - entries (the block as a Python float and as a 0-d array);
  - for each: no weight, block, full exact, full with size-1 `W`, `K` or `C`, or all three, and both weights, at
    three scales.
  - The configurations: `d = n + 1 = F = W = N_i = 3` at `(2,)`; `K = (2,)` and `C = (3,)` with ragged `N_i` at
    `(2,)`; `(2, 1)` with `K = F[0]`; `()`.
  - Modes whose full weights have different size-1 patterns are accepted and read by position.
- **The four converters** against `dual[k] = M[order-k] jet[order-k]` and `jet[k] = dual[order-k] / M[k]`:
  - full weights exact, all-1 in the middle, or `K` of 1;
  - the pairing law keeping `K + C`, and the round trip, at each configuration;
  - the zero weight: the dual jet is zero at the slot; the inverse gives `nan` for `0/0` and `inf` otherwise, with
    nothing raised or warned under `np.errstate(divide='raise', invalid='raise')` and warnings as errors;
  - a float32 weight whose square underflows (`1e-23`) divides by zero silently, in float32.
- **The derivative functions** at `(2,)`, `(2, 1)`, `(1, 2)`, `()`:
  - `derivative_block_weight_to_taylor` on `(d,)+F` and `F` against factorials written out, its input untouched;
  - `prepare_*` with and without a block weight and validation data: `y`, validation and the block weight against
    loops;
  - the objective on derivatives reproduced with a full weight passed unchanged;
  - P3-4 (writable, fresh each call) and P3-5 (a float32 mode makes the table float32; all-float32 data give a
    float32 table and float32 data);
  - the order-`()` tables (probe ones `(d,)`, apply a 0-d one);
  - the coincidence the text names (apply `F + W` with `W = n + 1`, read as a probe table).
- **P3-1:** 300 pairings of the new `data_metric` against part 2's module loaded beside it. Ragged with a tuple and
  with a mode-leading weight, packed, apply, entries; `r` and the weight int64, float32, float64 or absent; five
  scales. **Bitwise, the type and every dtype included**, and the same on jax.

What it does not cover: jets `(1,)` and `(3,)` for the converters; `d = 1`; the metrics under jit (the jax rows
below do that); a full weight of the packed probe metric with a size-1 `K`.

Also on the built tree:
- `metric_dtype_matrix.py --api new`: 408 checks, 0 failed.
- `part3_math.py`: 35 checks, 0 failed.
- **The battery:** `battery.py <scratch>/bat/part3 part2`, then `--compare bat/start367 bat/part3 --expect part0`
  against my record of `367f3e3e`: **8,435 keys bitwise, 2,805 notes equal, PASS**. This includes the oracle's
  `y_block_sumsq` and `f_resolution`, the battery's only path through `data_metric`.

## 2. Refusals, the dtype matrix, jax

`part3_refusals.py -v`: **1,385 checks, 0 failed.**
- 144 refusal and acceptance rows, each with the exception TYPE.
  - A container of the wrong kind is a `TypeError`: a tuple block weight; a mix of forms in the probe metric; a
    packed jet or `y` in a probe converter or `prepare_probe_derivative_data`, naming `unpack_vectors`; an apply jet,
    weight or `y` given as a tuple.
  - A shape is a `ValueError`: E3b's `(n+1,)` at `d = n + 1`; `(1,)+F`; a size-1 slot axis of `r`; a full weight's
    rank, jet axis, edge, or a middle axis neither 1 nor full; a packed full weight's mode axis, edge or jet axis of
    1; the scale; `derivative_block_weight_to_taylor`'s rank `m + 2` and `F + (1,)`.
  - What must pass passes.
- 22 `check_data` rows: the new rule; the kept phrases "the data y", "(mode %d) has shape" and "of the type of z";
  the modes' `C` pattern naming `np.broadcast_to`; `check_weight` unchanged (an edge of 1 and a probe
  `blocks_to_weight` weight still pass).
- 192 dtype pairings, bitwise the rule written out, for the three metrics, the forward converters and the inverse
  (cast first). M8's trap rows: float32 out of float64 data and a float32 weight, in every public function.
- The jax rows: a jax block weight beside numpy data gives jax float32 in all eleven calls; each runs under `jax.jit`
  with the block traced, equal to numpy; a jax full weight, scale, validation or `y` alone gives jax; the data traced
  in the metric, in `prepare_*` and in `check_data`.

## 3. The text

`part3_textcheck.py` against `367f3e3e`:
- **Units:**
  - added: the ten functions and eight private helpers;
  - deleted: the pair and `_omega_squared`;
  - changed: exactly part 3's list (the module docstring, `_metric`, `data_metric`, `derivatives_to_taylor`,
    `taylor_to_derivatives`, `prepare_derivative_data`, the three checkers, `_check_of_type_of_z`, `__all__`; in
    `fitting.py` only `LeastSquaresBatch`; in `sampling_variables.py` only the two annotations).
  - `data_metric`'s docstring is byte for byte the base's.
  - `__all__` holds the ten, and every name in it exists.
- **Prose:** of §2.0 to §2.7's blocks, 159 Afters are FOUND and 18 Befores ABSENT; 3 Befores are KEPT (also in an
  After). The one MISSING block is §2.0's `_metric` fragment, which my tool cannot match across the signature lines
  between its header and its docstring. Read by hand: the new sentence is there, as written.
- **The ten signatures are exactly the signed-off text**, columns and blank lines included; `check_data`'s two-line
  `y` comment is exact. Their comment columns are those I measured in the prose (52/69, 48/63, 48, 55/70, 55).
- **The module docstring's 92 kept lines** are found byte for byte, in order. No line of it is over 120; no `>>>`
  line follows prose without a blank line.
- Python 3.9 syntax holds for every changed file (`ast.parse(..., feature_version=(3, 9))`).
- `git grep` finds no use of the pair or `_omega_squared` in `t3toolbox`, `docs`, `examples`. In `tests` only two
  docstrings name them (finding 4).

- `k1/kept_text_check.py a6167bdb`: the changed statements are exactly part 3's list (jets 11 changed, 19 added, 3
  removed; `fitting.LeastSquaresBatch` docstring and `check`; `sampling_variables` the two annotations).
- `k1/diff_audit.py a6167bdb --part 3` (output in scratch, `reviewer7/part3_audit.txt`): FAIL (6) on bookkeeping only.
  - The four BTW-UNPAIRED entries: the module docstring, the old `jet_to_dual_jet` example and two `test_type_laws`
    tests. Each passes the same table positionally to the new function. Read: paired in substance.
  - Two B-NOREASON: `test_engine_data_space.py:597, 599`, the new "packed `y` alone" case's `block_weight=block`, with
    no reason line (finding 5).
  - The 39 STALE-REASON are parts 1 and 2's lines.

## 4. The code, read as a maintainer

- Every check sits where the docstrings say, in four private readers (`_read_scale`, `_read_block_weight`,
  `_read_jet_axes`, `_read_full_weight`) shared by the ten functions. Nothing is checked twice or computed and unused.
- The rulings of entry 53 are tested:
  - an integer jet with no weight gives the default float in both converters (`test_jets.py:235-248`);
  - `derivative_block_weight_to_taylor(order, None)` is a `TypeError` (`:285`);
  - P3-4 and P3-5 (`:319-329`).
- The 0-d fix has no missing sibling. `_metric`, the forward converters, both branches of `_turned_back`,
  `_scale_slots` and `derivative_block_weight_to_taylor` all return arrays; checked by hand on 0-d input.
- Part 2's carried items are in the tree:
  - the annotation in `sampling_variables` and `computed_names`;
  - `r_block_sumsq` in `TestAgainstTheReference.PLAIN`;
  - the packed `y` alone with junk.
- Every new row of `test_dispatch.py` sits in a green node (`_jets_and_preparation_cases`,
  `test_one_dispatch_over_all_the_inputs_of_a_call`, `test_a_numpy_float64_array_with_a_jax_array_when_x64_is_off`),
  with the block weight an argument of its own. The rows of `test_jax_absent.py` are in `_JETS_SCRIPT` (green).
- `typ.Any`: `jets` 47 -> 58 lines. The public ones are the four the texts allow. The private helpers' `order`
  ("as given") and the single-array arguments of `_read_full_weight` / `_apply_pair` could be precise; left to the
  audit after K7, not a finding.

## 5. Findings

1. **Should fix.** `jets.py`, `derivative_block_weight_to_taylor` and `_prepare_derivative_data` through
   `_taylor_weight`, at `order = ()`.
   - **Evidence**, a run:
     - `derivative_block_weight_to_taylor((), np.array([2, 3]))` returns the caller's own array (`out is b`), int64;
     - `prepare_probe_derivative_data((), y, b)` returns `b` itself;
     - `prepare_apply_derivative_data((), y, np.asarray(2))` returns int64.
   - **The texts say otherwise:** "The result is in the table's floating precision (the default float for an integer
     table)"; and `prepare_probe_derivative_data`: "The block weight returned is a new array, in the block weight's
     floating precision". With jets both hold (the product with the factorials makes a new float array).
   - **Why it matters:** a user who zeroes a block in the returned table (what `equalizing_weight`'s docstring tells
     them, and what P3-4 was made for) changes their own input.
   - **To resolve:** return `xnp.asarray(block_weight, dtype=<its floating dtype, default float>)` as a copy when
     `m = 0`, in the new functions (not in the shared `_taylor_weight`, which the old function keeps); add a test at
     `()` with an integer table.
2. **Minor.** The messages of `_read_full_weight` and `_read_block_weight` for the entries kind say "the jet axes
   exact" and "at the jet shape ()". The entries kind has no jets. To resolve: say what is exact for entries (nothing
   but the rank).
3. **Minor.** Lines over 120: `jets.py:1784` (121). Four new lines of `test_dispatch.py` outside its case table
   (121 each: the mixed-input dict entries, one `assertLess`). The handover's claim holds for the case table only.
4. **Minor.** Stale test docstrings:
   - `tests/test_jets.py:12-13` still describes `TestDualJet` as testing `jet_to_dual_jet` / `dual_jet_to_jet`, and
     does not name `TestTheDerivativeBlockWeight`;
   - `test_data_metric.py:244` names `jet_to_dual_jet` (history; may stay).
5. **Minor (bookkeeping).** The weights audit's two B-NOREASON (`test_engine_data_space.py:597, 599`) need a line in
   `k1/full_weight_reasons_part2.tsv` (or a part-3 file).
6. **Observation, not for part 3.** A tuple given as apply data is a `TypeError` in the new functions and a
   `ValueError` in `check_data` and the engine (P3-3, accepted). For K3/K7.

## 6. NOT YET ESTABLISHED (the review stopped here: the agent's run had to end)

- **The `-v` suite run** was started at 03:56:26 CT, after the last edit to the tree (`tests/test_data_metric.py`,
  03:53:28), detached, `-n 2`.
  - Log: `scratchpad/reviewer7/runs/part3_suite_v.log`. It was at 57% when I stopped.
  - The same script then runs the gate's `doctest-modules`, `doctest-quickstart`, `doctest-pages`, `examples` and
    `sphinx` into `scratchpad/reviewer7/runs/gate/`.
  - `runs/all.end` appears when everything is done.
- **Still to do:**
  - gzip the log into `k1/part3_suite_v.log.gz`;
  - `reviewer_tools/part3_red.py k1/part2_suite_v.log.gz <log> --red k1/part2_EXPECTED_RED.txt` (expected: 172 nodes,
    no NEW RED, no CAUSE MOVED), then `k1/part3_EXPECTED_RED.txt`;
  - `k1/tally.py`;
  - the gate's results against `k1/part2_outside_suite.txt`, then delete `gate/sphinx_html` and
    `gate/sphinx_doctrees`.
- **The mutations:** `reviewer_tools/part3_review_mutants.py <repo> <scratch> --tests tests/test_jets.py
  tests/test_data_metric.py tests/test_type_laws.py`. P1 to P26 are filled from the built text, each checked to occur
  once.
  - Also `part2_review_mutants.py --only M8 --tests tests/test_data_metric.py`;
  - `--only M18,M20 --tests tests/test_engine_data_space.py`;
  - a sample of the implementer's nine.
  - P4, P19, P20 and P21 are the siblings of the implementer's survivor: the full weight's mode axis, edge, jet axes
    and rank.
- **Module doctests:** run by the gate step above. That output is the check that each doctest's output, refusal
  messages included, is pasted from a real run.

## 7. Added after the hand-back: the suite run finished

- **The suite:** `k1/part3_suite_v.log.gz`. 645 failed, 1,798 passed, 5 skipped, 1 xfailed, 89,641 subtests passed,
  in 25 min. Part 2 had 645 failed, 1,795 passed.
- **The red is part 2's:** `part3_red.py` gives 172 = 172 red nodes; no new red, none green, none gone, no change of
  failing subtests, **no cause moved**. Recorded in `k1/part3_EXPECTED_RED.txt`, which states it equals part 2's
  list.
- **The tally:**
  - 34 nodes differ, all in the rewritten files (new, renamed or recounted tests, listed in `part3_EXPECTED_RED.txt`);
  - FAILED 198 and SUBFAILED 1,327 in both logs.
- **Still not done:**
  - the gate steps (doctests of the modules, the quickstart and the pages; the examples; Sphinx), still running into
    `scratchpad/reviewer7/runs/gate/` when I wrote this;
  - the mutations.
