# Reviewer 7: preparation for K1 part 3's build review

Reviewer 7 (Claude), 2026-12-01, while the fifth implementer builds part 3. Only `367f3e3e` was read (a `git archive`
in `scratchpad/reviewer7/tree/`); the working tree was not looked at. No test was run.

## 0. Orientation

Read: `K_BRIEF.md`, `BRIEF.md`, `CLAUDE.md`, the plan (§1, §2, §3.3, §5, §7 K1, §8, §12), the note (§0, §2, §3,
§4.3 to §4.5, §6, §7, §10, §11), `prose_edits.md` §2 whole, `K1_part3_PROSE_NOTE.md`, the two prose reviews, rulings
22 to 52, the carryover. Traced at `367f3e3e`:
- `TuckerTensorTrain.probe` (`tucker_tensor_train.py:3660`) -> `jets.check_sample` -> `probing.t3_probe` -> the engine
  (`sampling_variables`, its `_data_space_arrays`, `_check_y`, `_check_full_weight`, `_check_block_weight`);
- `probe_corewise_transpose` (`:3817`) -> `t3_probe_corewise_transpose` (the held `Jp`, `JtJp`);
- the data-space steps of `sampling_steps.py:905-1050` (`_modes`, `_with_K`, `_weighted_sum`, `w_tilde_step`), each
  through `jets._metric` / `jets._flipped`;
- `jets.py` whole in code (the helpers, `_metric`, `data_metric`, the pair, `blocks_to_weight`, the derivative
  functions, `_check_of_type_of_z`, the checkers);
- `backend/fitting.py:174` and `:362` (the batch's `data_metric`; the oracle's `<y, M y>` sum, the one oracle path
  through `jets.data_metric`).

## 1. My tools (`k1/reviewer_tools/`), and what each showed on `367f3e3e`

| Tool | What it does | On `367f3e3e` |
|---|---|---|
| `part3_pins.py --api old` | my loops (`np.ndindex`, float64) against today's one-weight functions | **1,613 checks, 0 failed** |
| `part3_pins.py --api new [--old-jets OLD/jets.py]` | the ten built functions by their signed-off signatures against the same loops; laws; P3-1 in-process | not runnable until the build |
| `part3_refusals.py` | 144 refusal/acceptance rows (exception TYPE checked), 22 `check_data` rows, a 192-pairing dtype matrix, M8's trap, the jax rows | `check_data` rows: the 11 rows of part 3's new rule fail, the 11 others pass (the table has teeth) |
| `part3_textcheck.py` | units (`jets`, `backend/fitting`, `sampling_variables`) against `367f3e3e`; §2.0 to §2.7's blocks FOUND / ABSENT; the ten signatures EXACT; the 92 kept module-docstring lines; `>>>` after prose | on the base: all 92 kept lines found in order; every Before block found in the base (STALE 15, KEPT 3), i.e. the before-texts are today's |
| `part3_red.py P2LOG P3LOG` | part 3's red against part 2's: NEW RED, GREEN NOW, GONE, SUBTESTS, CAUSE MOVED; marks red nodes in files part 3 edits | part 2's log against itself and its list: 172 = 172, no difference |
| `part3_review_mutants.py` | driver for P1 to P18 (intent written; the texts are filled from the build) | - |
| battery (`k1/battery.py`, form `part2`) | `scratchpad/reviewer7/bat/start367`: 8,435 arrays | **bitwise equal, every key, to reviewer 6's part-2 record** (the battery is deterministic) |

The model has teeth: `--api old` with today's metric squaring the weight once fails 889 checks; with the flip removed,
200; with the `k!` divided instead of multiplied, 84. Smoke-tested (harness debugging only, NOT evidence about the
build) against the implementer's throwaway prototype injected into `jets`: pins 3,337 / 0, refusals and dtypes 1,357 /
0; with part 2's mutant M8 patched into `_metric`, 256 dtype checks fail, the M8 trap rows among them (the inverse's
row does not: it casts the dual jet itself before `_metric`).

Earlier tools still apply: `metric_dtype_matrix.py --api new` (408 / 0 on `367f3e3e`), `part3_math.py` (35 / 0),
`engine_dense_pins.py`, `engine_refusals.py`, `part2_review_mutants.py` (M8, M1, M12 against the metric tests).

## 2. What part 3's review must establish

From the carryover (reviewer 6's list), each with how I will check it:

1. **P3-1 first:** `data_metric` through `_metric` bitwise the old one, dtype included.
   - `part3_pins.py --api new --old-jets scratchpad/reviewer7/tree/t3toolbox/backend/jets.py`: 300 pairings (ragged
     with a tuple and a mode-leading weight, packed, apply, entries; `r` and the weight int64 / float32 / float64;
     five scales), plus jax;
   - `metric_dtype_matrix.py --api new`;
   - the battery (below).
   - `_omega_squared` and the pair gone with no caller: `git grep` over `t3toolbox tests docs examples`.
2. **Each new function against §2.2 to §2.5 and §2.9:** signatures exact (`part3_textcheck.py sigs`); every check and
   its exception type (`part3_refusals.py`); the forms; the dtype rule; the inverse casting first; the dispatch over
   every array input; `np.errstate` in the inverse.
3. **The mathematics** against loops: `part3_pins.py --api new`. Sizes coincide (`d = n + 1 = F`, `W = F`, every
   `N_i` equal, `K` = a jet size), the tables are asymmetric, and the jets are `()`, `(2,)`, `(2, 1)`, `(1, 2)`.
4. **P3-4 and P3-5** shown by a test of the part's own (the battery cannot: it has no `prepare_*` row but the
   translated old-form run, which calls the old function), and listed in the handover's departures.
5. **The texts:** `part3_textcheck.py units | prose | sigs | kept`; `data_metric`'s docstring byte for byte; the
   doctest outputs pasted from the build's run (I rerun the module doctests); the blank line before each doctest.
6. **The tests:** the rewrites §2.8 lists, `:936` with the four converters among them; M8 caught by the part's own
   metric tests (`part2_review_mutants.py --only M8,M1,M12 --tests tests/test_data_metric.py tests/test_jets.py`, after
   checking that the three texts still occur once in `_metric`); my P1 to P18 against the part's tests;
   `test_dispatch` rows with a jax block weight beside numpy data; `check_data`'s kept messages.
7. **The red:** `part3_red.py k1/part2_suite_v.log.gz <part 3 -v log> --red k1/part2_EXPECTED_RED.txt` shows no NEW
   RED, no GREEN NOW, no CAUSE MOVED; the tally with `k1/tally.py`; the log's validity (the mtimes of the changed
   files before the run's start).
8. **`typ.Any`** only for the probe metric's `r`, full weight and return, and `check_data`'s `y`. At `367f3e3e`,
   `grep -c 'typ\.Any'` gives `jets` 47, `backend/fitting` 26, `sampling_variables` 31.

What I add, reading fresh:

9. **The battery, part 2 to part 3: bitwise in every key** (`battery.py --compare bat/start367 bat/part3 --expect
   part0`). Part 3 changes no engine or oracle arithmetic. `data_metric` reaches the battery only through the
   oracle's `<y, M y>` sums (`backend/fitting.py:362`: `y_block_sumsq`, `f_resolution`). So these rows are the
   battery's whole evidence for P3-1. The battery has **no direct `data_metric` row**, so ruling 47's "on the battery's
   rows" holds only through them, and my in-process comparison (item 1) carries the rest.
10. **Red nodes in the files part 3 edits:** 19 in `test_dispatch.py` and 1 in `test_jax_absent.py` are red since part
    2. An edit inside one of them would be hidden until part 4. Today's rows of the pair are all in green nodes:
    - `_jets_and_preparation_cases`, read by `test_jit_jets_and_data_preparation`;
    - `test_one_dispatch_over_all_the_inputs_of_a_call` and
      `test_a_numpy_float64_array_with_a_jax_array_when_x64_is_off`;
    - `test_jax_absent.py:179-197`, in a green node's script.

    Check that the new rows land there too. `_check_jit_cases` holds each argument numpy in turn, so a new row that
    takes the block weight as its own argument tests the dispatch over it for free. A block weight closed over in a
    lambda would not.
11. **The texts outside the suite:**
    - Run the gate's `doctest-modules`, `doctest-quickstart`, `doctest-pages` and `examples` steps on the built tree.
    - Compare with `k1/part2_outside_suite.txt`: the same 35 failed examples of `docs/fitting_and_optimization.md`
      and the same 4 examples, each with the same cause.
    - Reviewer 6's scan of `check_data`'s new rule covered `tests/` only. A page or an example whose `y` has a size-1
      `W` would show here, and nowhere else.
12. **Sphinx:** the new docstrings carry cross-references (`ut3_operations.unpack_vectors`,
    `fitting.LeastSquaresBatch.check`) and numpydoc sections, which autoapi renders. `-W` runs only at part 5's gate,
    so a broken reference would wait three parts. I ask whether the handover ran Sphinx; if not, I check that each
    target exists and run Sphinx myself if the machine is mine.
13. **`check_weight` unchanged** by the private flag of `_check_of_type_of_z` (two rows: an edge of 1, a probe
    `blocks_to_weight` weight, both still passed). Its docstring changes by the one sentence of §2.5 only.
14. **Python 3.9 syntax** (`ast.parse(..., feature_version=(3, 9))` on every changed file); **no `check_*` call** from a
    `jets` function (`test_no_backend_module_calls_a_checker`).

## 3. Questions on the signed-off texts and the design (none blocking)

- **Q1. The inverse's dtype with no weight and an integer dual jet** is not fixed by the texts. §2.9 says "casts the
  dual jet to the metric's dtype"; by the metric's rule that is the default float when nothing is floating, and the
  forward converter gives float64 for an integer jet. But "divides ... when a weight is given" reads as no cast, and the
  old `dual_jet_to_jet` kept an integer. Minor: whichever the build does, its test should pin it. My dtype matrix
  checks only the values there.
- **Q2. `derivative_block_weight_to_taylor(order, None)`** is outside the signature (`NDArray`, not `Optional`). At
  `order = ()` the rank check `ndim == m` passes for `None` (`np.ndim(None) == 0`). I will see what the build does;
  `prepare_*` never passes `None`.
- **Q3. One mistake, two exception types** (P3-3, accepted; an observation for K3/K7, not part 3). A tuple given as
  apply data raises:
  - a `TypeError` in the new metrics and converters;
  - a `ValueError` in `check_data` (`_check_of_type_of_z`) and in the engine (part 2).

  A user catching one type misses the other.
- Read as a user, the recipe for derivative data is right:
  - **Case 2:** `[1, 10, 10, 10] -> [1, 10, 20, 60]`.
  - **Case 3:** the `k!` table; the objective identity holds.
  - **The relative-weight caution:** both directions, checked by reviewer 6 and again by my objective rows.
  - **`equalizing_weight(data_block_norms('probe', order, y_taylor))`:** a block weight of the exact shape
    `(d,) + F`, also for a stacked `y`. `data_block_norms` sums over `W` and `C`; checked on `367f3e3e`: `(2, 3)`.

  I found nothing false in §2.

## 4. Order of the review

1. P3-1 (items 1, 9).
2. `part3_pins.py --api new` and `part3_refusals.py` (items 2 and 3).
3. The texts (5, 12).
4. The tests and the mutants (6).
5. The red (7, 10, 11): the suite's `-v` log is the implementer's; I rerun what I need when it is my turn.
6. The rest (4, 8, 13, 14).
