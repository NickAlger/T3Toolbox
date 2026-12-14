NOT YET: two should-fix findings (the handover's account of 2026.5.0; the translation's `k!` table with no weight untested at order >= 2), two minor

# K1 part 4, build review round 1

## 0. Findings

1. **Should fix (for the orchestrator; the handover, and the release-notes line it proposes). 2026.5.0 did not refuse
   a packed old-form probe dataset on a uniform start: it ran it, to the ragged dataset's numbers bitwise** (§5,
   measured on `git archive v2026.5.0`, plain probe and probe derivatives). The refusal was the branch's (on
   `282b46a9`, `prepare_batch` checked the packed array against `N_i`), never released. So part 4 restores the released
   behaviour: departure 1 of `K1_part4_HANDOVER.md` ("was refused by 2026.5.0 ... a change of behaviour of the
   2026.5.0 call form") is false, and no release-notes line is due for it (against 2026.5.0 nothing changes; against
   the branch, a regression of P16's era is repaired). Resolve: correct the handover's departure 1 and drop or reword
   the release-notes proposal; the test `test_a_packed_old_probe_dataset_on_a_uniform_start_is_the_ragged_one` is right in
   what it asserts, but its docstring (`tests/test_optimizers_frontend.py:1559-1560`) carries the same false history
   ("a change of the old call form's behaviour: 2026.5.0 refused a probe dataset given packed"): correct it too.
2. **Should fix. The translation's block weight for a derivative kind with no weight (the `k!` table, D12) is not
   tested at an order where it matters.** Mutant R10 (`t3toolbox/optimizers.py:246`: with no weight, `block = None`
   in place of the `k!` table) survives `tests/test_optimizers_frontend.py` whole (67 passed, the 19 pins and
   `test_each_old_form_is_the_new_form` included): every no-weight derivative case there is at order 0 or 1, where
   `k! = 1`. At order 2 the mutant changes the old-form fit (my check `scratchpad/reviewer9/nk2.py`, probe and apply
   derivatives at order 2, no weight: the built tree bitwise `282b46a9`'s losses, the mutant's differ by 60%). The code
   is right; nothing would catch it being wrong. Resolve: one old-form case at order 2 with no weight in
   `test_each_old_form_is_the_new_form` (`batch.block_weight` equal to the `k!` table, written out by the test), or a
   pinned run.
3. **Minor. The harness's placement of `C` on a full weight is never run** (`tests/_fits.py` `shared_over`,
   `at_element`, their `full_weight=each(...)`): no test passes a full weight through them (the harness's weights are
   all block weights now, which correctly bypass them). Mutant R11 (`shared_over` leaving the full weight without `C`)
   survives `tests/backend/test_curvature.py`, the only user. Before K1 the same branch carried every weighted stacked
   harness fit's placed weight. Resolve: one stacked harness fit with a full weight (e.g. per sample), or a direct
   test of the two helpers on a full weight; or say in the harness's docstring that the branch is unused.
4. **Minor. One stale sentence:** `tests/test_data_preparation.py:10-11`, the module docstring's item 1 still says
   the norms are "placed by ``blocks_to_weight``, ``check_weight`` accepts them"; the test now uses the batch's `check`
   with the norms as its block weight (`r9_sites_scan.py`, TEXT).

Nothing else found. Every fit gives the numbers it gave before K1 (§1); no test was made easier (§2); the helper, the
batch, the translation's mapping, the scan, the audits, the texts and the gate hold (§3 to §11).

Reviewer 9 (Claude), 2026-12-01, from 08:09 CT. The built tree: `k1-wip`, `HEAD` `914ee32d` plus the working tree
(part 4, uncommitted). A copy of it for my tools: `scratchpad/reviewer9/built/` (taken 08:10, after the tree's last
write at 06:33). The trees compared: `282b46a9` (before K1; `scratchpad/reviewer9/old282/`), `914ee32d` (part 3),
`v2026.5.0` (the release; `scratchpad/reviewer9/v265/`). My plan: `k1/REVIEWER9_PLAN.md`; tools `k1/reviewer_tools/r9_*`.

## 1. Every fit gives the numbers it gave before K1 (my record, `r9_record.py`)

My record of `282b46a9` (13,246 arrays, 3,898 notes; written before the build) against the built tree through the new
API (`rec/old` vs `rec/new`): **PASS.** Every key and every note equal, but the two P4-5 rows (below).

| family | bitwise | to tolerance | worst | why not bitwise |
|---|---|---|---|---|
| oracle, single weight or none (`none`, `block`, `full_entry`, `full_W1`; manifold, corewise, uniform; `C` = `()`, `(2,)` shared, `(2,)` separate; full, drawn, sums alone; `data_metric`) | 7,160 | 0 | | |
| oracle, both weights (`both_W1`, `both_entry`) | 1,182 | 2,542 | 8.8e-16 | `b² f²` against `(b f)²` (rounding class) |
| oracle, an old full weight with a size-1 jet axis or edge, written out (`full_struct1`) | 1,265 | 19 | 2.8e-16 | 12 are the uniform `y_block_sumsq` (one reduction over the padded array); 7 are apply `(2,)`'s `Jp_norm_sq`: the engine regroups a reduction when the jet axis is full (part 2's engine, not part 4's code) |
| oracle, the uniform layer's own sums, single weight | 242 | 46 | 1.4e-16 | one reduction over the padded array |
| `take` (`W = (3, 4)`, full weights `(3,4)`, `(3,1)`, `(1,4)`, `(1,1)`; drawn `data_metric`; drawn sums; `n_measurements`; `check`) | 264 + 110 (both) | 66 (both) | 5.7e-16 | both weights |
| `pack_batch` of a full weight (the packed array, `N` = 6, 8) | 36 | 0 | | |
| backend optimizers on the harness's patterns, single weight or none (derivative fits of the three kinds, with and without a block weight, `n` = 0, 1, 2; uniform; corewise; exact with a trust region; `gradient_descent`; plain probe with a block weight, a full weight per sample, per coordinate; `mc_sgd` and `adam` through the default draw; apply per sample; the stacked local model, shared and separate `y`) | 150 + 5 | 0 | | |
| the same with both weights (`newton_cg`, `mc_sgd`, `adam`) | 5 | 8 | 1.9e-14 | both weights; the same iteration counts and stop reasons |
| frontend, the 2026.5.0 call form (every old weight form: plain probe `(d,)`, `[w]`, extra rows, none; probe derivatives at `n` = 0, 1, 2 with matrix, bare vector, `d = n + 1`, column, row, none; apply and entries derivatives with and without; uniform `x0` with ragged data; `val_sample`/`val_data` records; `mc_sgd`; `adam`; a stacked `x0`, which raises on both trees) and the new form with a full weight (ragged, uniform with both, `mc_sgd`) | 144 + 7 | 0 | | |

So: every row with one weight or none is **bitwise**, the optimizer runs included (losses, gradient norms, CG counts,
stop reasons, the dense result, the validation records). To rounding, with a reason, only: both weights; the uniform
layer's own sums; seven `Jp_norm_sq` of an old size-1 jet axis written out (an engine regrouping, values equal to 3e-16).

**The P4-5 rows** (`--pairs`): a packed old-form probe dataset on a uniform `x0` raises on `282b46a9`; on part 4 it
runs, bitwise the ragged dataset's run (plain probe and probe derivatives). See §5.

**What my record does not cover:** jax (one compilation is in `r9_batch_methods.py`; the jitted query is the
battery's); `K` stacks at the oracle; corewise uniform frames at the oracle (the uniform corewise geometry is covered
through the backend optimizers only by the implementer's battery); the display's records but through `val_verbose`;
`order = (1, 1)` beyond the oracle's `apply`; `d` other than 3.

## 5. The translation; what 2026.5.0 did with packed old-form probe data

Measured at the source (`git archive v2026.5.0`, `scratchpad/reviewer9/packed_265*.py`): **2026.5.0 accepted a packed
old-form probe dataset on a uniform start, and ran it to the ragged dataset's numbers bitwise** (plain probe with a
per-mode weight: the four losses equal, the dense result equal; probe derivatives at order 1 with a matrix weight:
equal). The branch refused it from some point before K1 (`282b46a9`: `ValueError` "the data y of the probe kind (mode
0) has shape (30, 6) ...", `prepare_batch` checking the packed array against `N_i`). Part 4 runs it again, bitwise the
ragged run (same on the branch's numbers, which differ from 2026.5.0's by rounding from earlier slices: 7131.13384684489
against ...484). So the handover's departure 1 is wrong in its history: part 4 does not change 2026.5.0's behaviour, it
**restores** it (finding 1).

## 2. No test turned green by being made easier (`r9_red_textdiff.py`)

The 172 nodes (`k1/part3_EXPECTED_RED.txt`, the same as part 2's), against part 4's `-v` log and against their text at
`282b46a9`, `ast`-normalized for K1's intended renames (the weight keywords, attributes and parameter names; the
batch's and oracle's constructions; `blocks_to_weight(k, o, b, y)` as `b`; the derivative helpers; docstrings set
aside for §7): **all 172 PASSED** in the implementer's log (my own `-v` run: §8). Their text: 151 the same as before K1
(with one level of same-file helpers and the module names they read), 6 changed on purpose (§6.2's list:
`test_block_sums` `test_engine_and_oracle`, `TestTheScale`; `test_oracle_data_space` `TestFResolution`,
`TestPacking.test_garbage...`, `TestUnbiasedOverEverySubset`; the translation's length-one test), 15 changed otherwise,
all read:

- `test_curvature`'s four (`_w2r`): the helper that forms `omega^2 r` now forms `b^2 f^2 r` from the two fields (the
  block row left-aligned): the same numbers for the same batch.
- `test_optimizer_display`'s three: `_batch(block_weight=)`; the zero-weighted outlier's per-sample weight written
  out on the jet axis and the edge, the zero written on every slot of the sample (`a[(slice(None),)*m + (bad,)]`, where
  the old size-1 jet axis carried it to every slot): the same weight; the per-table weight's edge written out.
- `test_dispatch.test_jit_ragged_local_model_parameterized_kind`: the old placed weight, broadcast and scaled, becomes
  the block row broadcast to `y`'s shape and scaled, as the full weight with the block weight `None`: the same numbers.
- `test_least_squares_oracle`'s five: the engine rows and the test's own two oracles take the two fields
  (`oracle_sweeps/oracle.py`'s `weighted_two`, loops and `np.repeat`, no library code).
- `test_oracle_data_space.TestAZeroWeightDeletesASample`: the body moved into a helper `assert_deletes`, every
  assertion and tolerance the same, run with no block weight (the old case) and with one.
- `test_optimizers_frontend`'s frontend-only fit: `prepare_probe_derivative_data` in place of the old pair.
- `test_jax_absent`: the subprocess script calls the batch's `check`.

Then every test of the 19 test files part 4 touches (`--files`, green ones included): 540 the same, 1 converted, 17
changed on purpose, 55 to read (beyond the 15 above: the rewritten checker, metric, take, pack and oracle-sum tests,
which the handover's §2 lists), 6 new, 5 gone (§6.2's renames: `check_weight`'s three, `TestBatchMethod`'s two). Read:
`TestFResolution` (the count 120 -> 150 is the fifth trial, both weights; the patterns drawn once for the `d` modes, the
rule; a `y` constant over `W` is refused for good: meant), `TestSharedData` (the count by `|W|` kept for a full weight
with `W` of 1 whose squares are the old `y`'s, and the refusal of `y` with `W` of 1 for `y_block_sumsq` alone),
`test_jets.TestCheckers`' three rewrites (the rule computed in the test from the shapes, not by the library: legal
exactly when every axis outside `W` and `C` has `z`'s size), `TestTheOraclesOwnSums` (inf/nan: §3).

**Is any property tested before K1 no longer tested?** One: **the harness's placement of `C` on a weight**
(finding 3). Before K1 every weighted stacked harness fit sent its (placed) weight through `shared_over` /
`at_element`; now the block weight correctly bypasses them, and no test passes a full weight to `shared_over` or
`at_element`, so their full-weight branch is never run (mutant R11, §9). The other losses are the meant ones (a `y`
shared by the samples; `pack_data`'s join rule; `check_weight`'s "each axis 1"; `data_metric` on the batch).

## 3. The oracle's helper (`r9_data_sums.py`)

On the built tree: **3,266 checks, 0 failed** (my loops against the oracle: `<y, M y>` per `C`, `y_block_sumsq`, `f`,
`r_block_sumsq`, `f_resolution`; probe `()`, `(2,)`, apply `()`, `(2,)`, entries; `C` = `()`, `(2,)` shared and
separate; none, block, full per entry, full with `W` of 1, both; a scale; ragged manifold, corewise, uniform `N = 8`,
uniform stacked included). Junk in the padding of a packed `y` and full weight (`1e3`, `1e300`, `inf`, `-inf`, `nan`;
the sample ragged and packed): `y_block_sumsq` finite and equal; `f_resolution` finite and equal with junk in `y` and
`f` from a held `r`; float32 `y` beside a float64 full weight with `1e200` padding: finite, float32. The refusals, each
beside its good input, through `('y_block_sumsq',)` alone and `('f_resolution',)` alone: all raise as they must
(the block weight's tuple a `TypeError`). And by a separate script (`scratchpad/reviewer9/edges.py`): `d = 1` and
`W = ()` ragged and uniform against loops; integer `y` and full weight; a jax full weight or block weight beside numpy
`y` gives jax outputs.

The code (`backend/fitting.py:358-457`) reads: the block weight checked first; then `y` and the full weight by
`jets._check_against_z` against shapes read off the frame (ragged frame: mode by mode against `N_i`, a mode-leading
array included, so a padded `y` on a ragged frame is refused; uniform frame: a ragged object mode by mode against `N_i`,
a packed one whole against `(d,)+F+W+C+(N,)`); then `pack_if_ragged`; then `_selected` (`where`, the zero of the array's
dtype, a host-numpy prefix mask); then one product. Check, pack, mask, multiply. No loop over the modes on the uniform
path. In `query` the terms are computed once; `y_block_sumsq` sums the last `|W| + |C| + edge` axes, `<y, M y>` every
axis but the `C` group found from the end.

**Promises about junk:** no test asserts a finite `f` or `f_resolution` with junk in a full weight's padding
(`TestTheOraclesOwnSums`' docstring says why: the engine's `f` masks by a product until K5); the helper's docstring
says only that "nothing of their padding is read"; the oracle's class docstring that the oracle's own sums mask by
selection and what the engine computes is masked by a product. Nothing promises more than the code does.

## 4. The batch's methods (`r9_batch_methods.py`)

627 checks, 0 failed (`take` against index loops with `W = (3, 4)`, the block weight the same object; `check`'s
table, each refusal isolated; `data_metric` against loops, an `r` with `K`; `pack_batch` against loops, its refusals
with the message naming `np.broadcast_to`; the pytree and one trace across draws; the six re-exports).

## 6. The scan and the audits

- `python3 k1/part4_sites.py .` on the built tree: **`sites left to change: 0`, exit 0.** `r9_keep_check.py` on its
  `--detail` output: 4 KEEP sites outside the file their reason names, all `F.old_vocabulary(..., weight=)` called from
  `test_optimizers_frontend.py` (the harness's 2026.5.0 vocabulary: right). The added keep row (`test_dispatch.py`,
  `case.weight`) is an engine test case's own field: right.
- `r9_sites_scan.py . --part3 part3tree`: **PLACED 0** (no `full_weight=` or `block_weight=` fed by a one-weight
  placer); KW** 22, each read (the oracle's own `args`; the engine rows of `test_least_squares_oracle` with both
  fields; the sweeps' old-form `kw`; engine-level tests): right; POS 98: every renamed helper keeps the weight at the
  position the part-3 definition had it (`_kind_setup` 8, `_pd` 5, `_batch` 5, `_uniform_shared_problem` 3, `fit`,
  `derivative_fit`), the rest the 2026.5.0 helpers and the one-weight functions of `jets` (part 5's); TEXT 12: the
  pages' prose `pack_data` (P19's), tests that name the deleted functions in comments, and **one stale sentence**
  (finding 4).
- The weights audit (`k1/full_weight_reasons_part4.tsv`, 159 generated lines): I read every line whose kind is apply
  or entries and every `full_weight=` line of the "all three" sites against its code (the `per_sample` and the
  `np.arange(10.0)` docstring examples, `np.ones((1, 2))` per base point, `0.5 + rng.random(40)` per sample,
  `test_sampling_typed`'s and `test_transposes_typed`'s per-entry weights at `:289` and `:244`, the oracle-data-space
  rows written out from old patterned weights, `TestSharedData`'s `y` as the full weight): each is one value per
  entry, per sample or per base point, never a block table passed as a full weight. Every removed `blocks_to_weight` is
  paired with a `block_weight=` (`W-BLOCK 78`), so no apply or entries block table became a full weight. What the audit
  cannot see, read by hand: `_old_fit` (§5: `block_weight=` the broadcast row; the derivative kinds through
  `prepare_{probe,apply}_derivative_data`; the old packed dataset unpacked first), `pack_batch`, `shared_over` /
  `at_element` (the block weight left alone).

## 7. The text

- Every After block of `prose_edits.md` §8 (42) is found verbatim (whitespace-normalized) in the built files, the
  lines marked "to be pasted" aside; every Before block of the changed texts (13) is gone. The transitional sentences
  ("The batch's one weight", "Until the batch takes the two weights", the bridge's comment, `full_weight=batch.weight`)
  are gone (grep).
- No added line over 120 columns (`git diff -U0`); every changed `.py` parses as Python 3.9. The batch's two field
  groups and the constructor as §8.1.3, columns aligned. The doctests not preceded by a blank line are output lines
  only (`fitting.py`: `[0. 3.]`, `[2.]` of the new `take` example). The changed modules' doctests run (34 passed:
  `fitting`, `uniform_fitting`, `jets`, `t3toolbox/fitting`, `t3toolbox/optimizers`, `ut3_operations`), and the two
  pages each on its own (both pass; `numerical_contracts.md`'s printed numbers unchanged by the rewrite).
- `_check_data_space`'s `n_W`, `n_C` and `xnp`, and `_selected`'s `xnp`, have no comment (trivial scalars and the
  backend module; `CLAUDE.md` allows it "within reason").

## 10. A fresh read of `backend/fitting.py`

`check` reads the block shape's `d` off `len(shape)` and calls `_read_block_weight` with `None` too (it passes);
`take` passes the block weight through (the same object, my tool); `data_metric` dispatches by kind; `query` checks
`y is None` before the terms; the terms are once; the dispatch of `f_resolution` reads both weights and `y`. At the
edges (`edges.py`): `d = 1`, `W = ()`, integer data, jax weights beside numpy data: right. The two classes the design
reviews found: the rule is enforced on the path that does not reach the engine (§3: every refusal through
`('y_block_sumsq',)` alone), and the shapes are read off the frame, not the sample (a ragged `y` wider than `N_i`
within `N` beside a packed sample is refused, my tool; a padded `y` on a ragged frame is refused). Nothing in `take`,
`check`, `data_metric` returns its input where a text promises a new object.

## 11. `typ.Any`

The handover's list is right (the batch's `sample`, `y`, `full_weight`; `data_metric`'s `r` and return;
`_check_of_type_of_z`'s `sample`, `value`; `_check_against_z`'s `value`; `_check_data_space`'s `value`;
`_take_data_space`'s `value`). Each could be written today as `typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]]`
(the sample with the entries index besides), the union alias put to the maintainer; none is precise in another way. No
finding: ruling 34 leaves it to K2.

## 8. The gate, by my own runs

- **The suite `-v`, `-n 2`, my run** (started 08:10 CT, after the tree's last write at 06:33; nothing written during
  it; `scratchpad/reviewer9/runs/suite_v.log.gz`): `1908 passed, 5 skipped, 1 xfailed, 1 warning, 90811 subtests
  passed` in 38 min, nothing failed. (The implementer's log has 90,809 subtests: its run started 06:31, before the two
  last test writes at 06:31 and 06:33, one of which added the case its handover names; my run settles it.) **All 172
  recorded nodes PASSED.** Against part 3's log (`k1/part3_fixed_suite_v.log.gz`), node by node: 188 nodes differ:
  the 172 red to green, 11 new (6 new tests, 5 renamed), 5 gone (the 5 renamed: `check_weight`'s three,
  `TestBatchMethod`'s two); the handover's 190 adds the subtest-count changes, which my node-level count does not see.
- **The pages, each on its own:** 47, none failing; the quickstart passes; the changed modules' doctests 34 passed
  (the full module-doctest step I take from the implementer's gate, its run after the tree's last write).
- **The examples** (my run, `scratchpad/reviewer9/ex_new/`) against my record of `282b46a9` (`r9_examples_compare.py`;
  outputs in `k1/reviewer_tools/r9_examples_282b46a9/`): all 14 exit 0; 8 identical, 5 equal but the wall-time lines,
  `fit_probe_display` equal but the per-row seconds at the end of each display row (checked by a diff with the seconds
  masked). Every printed loss, count, stop reason and error is the same as before K1.
- **Taken from the implementer's logs, checked against the tree's last write (06:33):** Sphinx `-W` (run after the
  suite, before 07:43; 0 warnings) and the slow tier (`k1/part4_slow.log.gz`, ended 08:08:47 after 25.9 min:
  52 passed, 13,076 subtests). I did not rerun them.

## 9. Mutations

Mine (`r9_mutants.py`, each in a fresh scratch copy, `python -B`; the part's tests: `test_oracle_data_space`,
`test_block_sums`, `test_least_squares_oracle`, `test_data_metric`, `backend/test_uniform_fitting`,
`backend/test_optimizer_display`, `test_type_laws`, `-n 2`):

| mutant | my tools | the part's tests |
|---|---|---|
| R1 the helper checks nothing | data sums 83 failed | 10 failed |
| R2 the helper does not check the block weight | 68 failed | 3 failed |
| R3 the selection replaced by a product | 24 failed | 4 failed |
| R4 `take` keeps the full weight ungathered | batch methods 61 failed | 83 failed |
| R5 `_BATCH_LEAVES` without the full weight | (my pytree test, jax: run apart) | 1 failed |
| R6 `data_metric` with the apply metric for probe | batch methods raise | 12 failed |
| R7 `f_resolution` keeps the axis before `C` | 210 failed | 78 failed |
| R8 a packed object on a uniform frame read mode by mode against `N_i` | 46 failed | 123 failed |
| R9 the uniform terms not broadcast to `z` | 8 failed (uniform stacked) | 7 failed |
| R10 the translation drops the `k!` table with no weight | not my tools' | **0 failed** (`test_optimizers_frontend.py`): finding 2 |
| R11 `shared_over` leaves the full weight without `C` | not my tools' | **0 failed** (`backend/test_curvature.py`): finding 3 |

The implementer's eighteen (`k1/part4_mutations.txt`) overlap mine on the sums' broadcast (Q1, R9), `take` (Q2, R4),
the selection (Q3, Q4, R3), the helper's checks (Q7 to Q9, R1, R2); I did not rerun a sample of them.
