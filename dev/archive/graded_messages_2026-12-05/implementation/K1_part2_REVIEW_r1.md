NOT YET: review incomplete

# K1 part 2, build review, round 1

Reviewer 5 (Claude), 2026-12-01. The built part on `k1-wip` (uncommitted, against `HEAD` `e13699e5`), judged against
the note (§2.2 part 2, §4.2, §4.3, §6), `k1/prose_edits.md` §3 and my plan `k1/REVIEWER5_PLAN.md`, with my own tools
(`k1/reviewer_tools/`). Written as I go.

## 1. My dense pins against the built engine

`PYTHONPATH=<repo> python -B engine_dense_pins.py --api new`: **1,210 checks, 0 failed.** The same cases passed with
`--api old` on `a68a8989` before the build, and six mutants of that engine failed them.

What passed, against my dense model, which uses no library code:
- the variables `r`, `w_tilde` (turned), `f`, `r_block_sumsq`, `Jp_norm_sq`, and every entry of every block of `g`,
  `JtJp` and `Kp` (`Kp` as `sum M r d2z[p, e]`);
- seven configurations: probe manifold `(2,)`; probe corewise `(2, 1)` with `C = K = (2,)`, `y`'s `C` of 1 and
  `sum_over_samples=False`; probe manifold `(2,)` with `C = K = (2,)` and `False`; apply manifold `(2, 1)` with
  `C = K = (2,)` and `y`'s `C` of 1; apply corewise `(2,)` with `K`; entries manifold with `C = K = (2,)` and `y`'s `C`
  of 1; entries corewise with `False`;
- each on the ragged layout and on the uniform one. On uniform, every padded axis has one more slot, junk
  `1e3 * randn` sits in every padded slot of every core and direction and in the edge padding of the sample, `y` and
  the full weight, and every output's padding is required to be exactly 0;
- the weights: none, block, full, full with `W` of 1, full with one of two `W` axes 1, full with `C` of 1, both, both
  with `W` and `C` of 1, an entries block as a Python float, and, for probe on uniform, `1e200` in the full weight's
  padding;
- coinciding sizes: `d = 3 = n + 1`, `F = W = (3,)` or `(3, 2)`, every `N_i = 3`; block tables random.

What it does not cover:
- `Vc` (the probe `z` route through the Tucker centers; it reads no weight);
- held variables, apart from what the engine computes itself;
- float32 and jax (the dtype matrix covers them, §3);
- the twin `_Jp.w_tilde` seeded from a *held* `Jp` (the transposes' route). It is pinned only where `JtJp` runs from a
  direction;
- `inf` or `nan` in the padding (K5's).

Added after the build, to cover one of these gaps: **the held-`Jp` route with both weights.** `JtJp` computed from a
held `Jp` (no direction), with a block and a full weight, matches my dense `JtJp` on configurations 0, 2, 3 and 5,
ragged and uniform, under every weight case: 11,172 block entries, worst relative error `9.7e-16`. That is the route
the transposes take (they pass no weight). The held `Jp` there is the engine's own output, so this pins the twin
`_Jp.w_tilde` with weights, not a held vector of an arbitrary origin.

## 2. The refusal table

`engine_refusals.py --api new`: **160 rows, 0 failed.** Every refusal of note §4.2's table raises at the engine's
entry with the expected exception (`ValueError`, or `TypeError` for a block weight given as a tuple, a list or a nested
Python list). Every legal shape is accepted, including:
- a full weight with `W`, `C`, or `W` and `C` of 1, against `K`;
- the packed and the ragged forms on the uniform layout;
- an entries block given as a Python float;
- at `(2, 1)`, one of two `W` axes of 1 in a full weight.

The messages, read for one row of each kind:
- each names the object (`y`, `the full weight`, `the block weight`), the mode, the shape it has, and the shape `z` has
  there;
- the block weight's message names the kind, the jet shape and the block shape (the E3b `(d,)` at `(2,)` included);
- the modes' disagreement names `np.broadcast_to` on both layouts, for `y` (`C` pattern) and for the full weight (`W`
  and `C`), and on the uniform layout the ragged form is refused by the engine's own check, not by `pack_vectors`:
  the checks now run before the packing (`sampling_variables.py`, the packing moved after `_check_y` /
  `_check_full_weight`). My plan's Q1 is resolved.

The `want=('z',)` column: every refusal is made whatever is wanted, as before (the check is on entry).

## 4. The text

`part2_textcheck.py --base HEAD units | rules | prose`:
- **Units:** in `sampling_variables` the changes are the module docstring, the four `Rule` rows, `_ARGUMENTS`,
  `_UNIFORM_MASKS`, `HeldVariables`, `_check_stacks` (docstring), `computed_names`, the engine, and
  `_check_data_space` replaced by the reader and three checkers. In `sampling_steps`: the comment, `_modes`, `_with_K`,
  `_weighted_sum`, the four steps and `r_step`. In `jets`: `_metric`, added. In `fitting`: the bridge. The tool printed
  five units as OUTSIDE its list; each is one of these assignments (`_RESIDUAL_ROWS`, `_DOT_SUM_ROWS`, `_ARGUMENTS`,
  `_UNIFORM_MASKS`) or the steps' comment, which the tool names by statement number. No other unit changed, and no new
  line is over 120 columns.
- **`Rule` rows:**
  - 69 rows. Their `ast`s are identical but for `'weight'` -> `'block_weight', 'full_weight'` in the four rows.
  - Every other `Rule` line is byte for byte.
  - The four rows are in the overflow form: `reads` at column 60; on the continuation line `_NONE` at 91 and the flag
    at 110.
  - The docstring tables: 138 rows; only the `reads` cell of the six rows changed, and the `Type` column is kept.
  - `_ARGUMENTS` has both names. `_UNIFORM_MASKS` has `'full_weight'` in `'weight'`'s place and no entry for the block
    weight.
- **Prose of §3:** all 15 Before-blocks are gone. 20 of the 26 After-blocks are found as written by the tool. The six
  it does not find I read by hand, and each is present as written:
  - the five table rows: in the docstring they are not adjacent, so the tool cannot find them as one block, but each
    row is present (`rules`, above);
  - the three checkers' and the reader's docstrings, `_modes`' docstring: the prose writes `def name(...):` over a
    signature that spans several lines.
- **The re-fills beyond the signed-off prose** (handover §4 item 3), each checked against the base:
  - the module docstring's `reads` bullet: the prose's after-line ends at "its first" and drops "read is the TT store
    it". Keeping those words forces the re-fill to the paragraph's end, and the words are all kept;
  - `computed_names`' "the two weights" line: re-filled with the next line only;
  - `Jp_norm_sq_step`'s third docstring line: split before "not.";
  - the shape comments of `_modes`, `_with_K` and `w_tilde_step`: wrapped onto a continuation line;
  - `_ARGUMENTS`' first comment fragment: moved to its own line, the other three comment lines byte for byte;
  - the held-`Jp` paragraph: the prose's short line "vector itself). The transposes" kept.

  Each is forced or minimal, and no other line of a changed docstring moved.
- **Signature comment columns:** each header that changed is aligned in one column, the steps at 48 and `_metric` at
  60. In `_modes` the return comment sits in a second column (74), because its return type is long. That is the house
  form's grouping for a long type.

## 10. The tally, the run's validity, the syntax

- My own tally of `k1/part1_suite_v.log.gz` against `k1/part2_suite_v.log.gz`: 1,896 -> 1,900 nodes.
  - One node lost by rename: `test_a_packed_object_has_an_edge_of_1_or_N`.
  - Five new: `TestAZeroBlockDeletesTheBlock`, the block-shape test, the modes test, the finite-junk test, and the
    renamed test.
  - 172 nodes red, exactly the node set of `part2_EXPECTED_RED.txt`. My first parse missed two nodes whose failing
    subtests carry a `msg` label (`SUBFAILED[capped]`); with that fixed, it is 172.
  - Six nodes green with other subtest counts, as the handover lists.
  - Part 1 had no red node.
- Validity: the last library or test edit was `sampling_variables.py` at 01:05:46. The run started at 01:05:55 by the
  handover; the log file's mtime (01:32:48) less the run's 1,532.7 s gives 01:07:15 at the latest. Either way the run
  started after the last edit. Valid.
- Every changed library and test file parses under Python 3.9's grammar (`ast.parse(..., feature_version=(3, 9))`,
  run in the `tttt` environment, Python 3.9.19).

## 3. The dtype

`metric_dtype_matrix.py --api new`: **408 checks, 0 failed.**
- `jets._metric` on all 192 pairings agrees **bitwise**, dtype included, with my model of the signed-off rule:
  - `r` int64, float32 or float64;
  - the block weight and the full weight each int64, float32, float64 or absent;
  - `gamma` absent, a Python number, a float64 scalar or a float32 0-d array.

  A float32 block weight with float64 data gives float32. Integer data with no floating weight gives the default
  float.
- `data_metric` is still today's bitwise on every single-weight pairing.
- The engine's result dtype (apply and entries; cores float32 or float64; each weight in four dtypes, both included)
  is the lowest floating precision of every counted input. An entries block given as a Python float does not raise
  float32 data.
- jax: a jax block weight with everything else numpy gives a jax result, and `jax.jit` over the block weight runs.
  The engine reads the backend off both weights (`tree_contains_jax` now includes them).

## 9. The implementer's decisions (handover §4)

- **`data_metric` is not routed through `_metric`** (item 1). The numbers are fine: the dtype matrix shows the two are
  bitwise equal on every single-weight pairing, so routing it would change nothing. The text is not.
  - `_metric`'s docstring (prose §3.9, signed off) says "the only place in the library where the weights are squared
    and multiplied".
  - `_omega_squared` (`jets.py:554`, unchanged) still says it is "the one place the squared weight of the full form
    is made", and `data_metric`, `jet_to_dual_jet` and `dual_jet_to_jet` square weights through it.

  So two docstrings in one module each claim to be the one place, and one of the claims is false on this tree.
  Finding 1.
- **The steps' block weight annotated `typ.Optional[NDArray]`** (item 2). This is true on every engine path. The steps
  receive `values['block_weight']`, which is in `floating` whenever a row in the closure reads it, so it always passes
  through `_cast` (`xnp.asarray(..., dtype)`). A Python-number entries block therefore arrives as a 0-d array. The
  held-`Jp` route (`_Jp.w_tilde`) reads the same `values` entry; a held `w_tilde` makes the closure read no weight at
  all. `_metric` keeps `Union[NDArray, float]` because it is called directly too (by part 3's metrics). Accepted.
- **`diff_audit.py`'s BTW-REASON** (item 8): two sites. I read both against the diff:
  - `test_engine_data_space.TestTheCheck.test_other_forms_raise`: its placed "good" weight is a refused form now, and
    the block-shape cells moved to the new `test_the_block_weight_has_the_block_shape_exactly`;
  - `test_sampling_definitions.Problem.data`: ruling 38; the blocks are placed by the file's own loop, with the same
    shape (`(d,)+F+(1,)*len(W)+(1,)` for probe) and the same values.

  Both reasons are true. The rule is narrow: it passes a removal only against a reason line keyed by file, scope and
  value.
- **The loop variable `checker`** (item 10): no behaviour change. The structural test that forbids a backend call
  named `check` is right to catch a local named so.
- **The checks before the packing** (item 4): verified in §2.

## 11. The `typ.Any`s left

The handover's list (§4b) is complete for the signatures part 2 touched. Every entry is a per-mode object in two forms
(`y`, `full_weight`, the steps' `value` / `r` / `Jp`, the checkers' `value`) or is unchanged. Python could express
them today as `typ.Union[typ.Sequence[NDArray], NDArray]`. Ruling 34 left that union to K2's `PerSite` on purpose, so
this is not a finding. `_metric` and the steps' block weight are now precise.

## 5. The red

**The prediction.** I ran `red_scan.py` in its predict mode on the base: a `git archive` of `a68a8989`, with the
plugin loaded, `-n 2`, the whole suite, 33 min. The base suite is green: 1,890 passed, 5 skipped, 1 xfailed, 90,398
subtests passed. The plugin checked every engine call against my own reading of the new rule, the oracle's weight
taken as the bridge passes it. `red_compare.py` against `part2_EXPECTED_RED.txt` sorted the 172 recorded red nodes:
- **170 EXPLAINED:** a refused `y` or full weight reached the engine through the oracle in that node on the base.
- **1 DIRECT,** `test_least_squares_oracle.py::TestTheEngineAdditions::test_computed_names_is_what_the_engine_runs`.
  It calls the engine directly in the bridge's form, `full_weight=b.weight`, against the oracle's query, so for probe it
  is refused just as the oracle is (handover §4 item 6). The handover names it.
- **1 UNEXPLAINED by the plugin,** `test_jax_absent.py::...test_requests_for_jax_run_on_numpy_with_a_warning`. It runs
  a subprocess, which the plugin does not reach; its recorded cause (the subprocess's traceback ends at the check)
  agrees with M2's precedent.
- **0 predicted-but-green.** Every node where the prediction saw a refused object reach the engine through the oracle
  is red. The prediction did not see `test_block_sums.TestSharedData` reach the engine at all, which confirms the
  handover's correction of §3.11: it asks only for `y_block_sumsq`, which the oracle computes without the engine.

**Per subtest:**
- 84 red nodes are red only in some subtests. In 77 of them the predicted subtests are exactly the recorded ones, by
  count.
- In the other 7, the prediction has one more entry: an oracle call outside any subtest. In each of the 7 the record
  says "the node fails too" (or the node is red as a whole), so the subtests after the node-level raise never ran on
  part 2's tree. On the base, nothing stops, so the prediction sees them all.

So the red is exactly the prose's §3.11, with the two corrections the handover names, and nothing else.

**The repair run** (`red_scan.py` in its repair mode, on part 2's working tree, the 172 red nodes, `-n 2`). Every
engine call made through the oracle that the new rule refuses was retried with the same values written out to `z`'s
full shape (`np.broadcast_to`, in jax for a jax array). The retry happened in 37,366 calls, in 169 nodes.
- **170 of the 172 nodes go green, every subtest.** That includes the three oracle sweeps, the exact-Hessian and
  switch tests, the jitted dispatch rows and the translated old-form fits.
- The 2 that stay red cannot be repaired by design: `test_jax_absent` (a subprocess) and the direct
  `test_computed_names_is_what_the_engine_runs` (not through the oracle).

So **no assertion hidden behind a red node is wrong**. Part 2's engine, given the old objects written out to the new
rule's shapes, passes every assertion the red nodes contain. That is the check the note leaves to part 4's green run,
done now for every node but those two.

(The tool needed two rounds of my own fixes before it said this. First, a dict comparison with arrays in the retry.
Then two cases: a written-out full weight whose modes kept different `W` patterns, and the broadcast of a traced jax
array. The final version writes every axis out. 17 nodes were rerun after the second fix: 15 green, the 2 above red.)

## Not yet done (the review stops here; the verdict waits on these)

- **§6 the battery:** not rerun. I started `battery.py` on a `git archive` of `282b46a9` (`old`), then on the working
  tree (`part2`), then `--compare --expect part2`; I stopped it during the `old` record when I had to hand over. I
  read `compare_part2` in the diff and found no path that skips a row silently:
  - an engine row that raises on one tree changes the key sets, which is a mismatch;
  - a whole part that raises is recorded as an error note, compared;
  - only keys containing `/both/` or `/both float32` get a tolerance.

  The rerun is the next step:
  `PYTHONPATH=<old282> python -B k1/battery.py <scratch>/bat/old old`, then `... part2` on the repo, then
  `--compare ... --expect part2`.
- **§7 the bridge through the oracle:** rests on the battery's oracle rows (apply and entries `blocks_to_weight`
  weights bitwise; probe refused). Not yet checked by me.
- **§8 mutations:** the driver `k1/reviewer_tools/part2_review_mutants.py` is written. Each of its 12 patterns occurs
  exactly once in the built text. It has not been run. Run it with `--tests tests/test_engine_data_space.py` (and the
  part's engine files for M1, M2 and M9).
- **Findings so far:** one, minor. **Finding 1 (minor):** `jets._metric`'s docstring says it is "the only place in the
  library where the weights are squared and multiplied", while `_omega_squared` (`jets.py:554`) still calls itself
  "the one place the squared weight of the full form is made" and still squares weights for `data_metric` and the
  dual-jet pair. To resolve: route `data_metric`'s inner loop through `_metric` now (bitwise the same by my dtype
  matrix; `_omega_squared` then serves only the dual-jet pair), or say in `_metric`'s docstring that this holds once
  part 3 is built. Nothing else found against the code so far.
