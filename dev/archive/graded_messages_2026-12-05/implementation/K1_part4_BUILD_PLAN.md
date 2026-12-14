# K1 part 4: the build plan (the seventh implementer)

2026-12-01, on `k1-wip` (`HEAD` `20388d14`, part 3 built in the working tree, its review being finished). Nothing
under `t3toolbox/`, `tests/`, `docs/` or `examples/` changed; no test run. Read: `K_BRIEF.md`, `BRIEF.md`, the plan's
§1, §2, §3.1, §4.3, §4.4, §6 to §8, the design note (§0, §2, §3, §4.6 to §4.11, §5 to §8, §10, §11), `prose_edits.md`
§8, `K1_part4_PROSE_NOTE.md`, the carry-over, the red records, the part 2 and 3 handovers, `K_ARC_DECISIONS.md` 22 to
61, and the code named in the brief, whole. Checks run: `scratchpad/implementer6/check_section8.py` on §8 (every
Before found; four `jets.py` Befores now at other lines), `k1/part4_check_math.py` with the prototype (0 failed), an
`ast` scan of `tests/` and `examples/` for the part's sites (`scratchpad/implementer7/sites.py`), one probe of the
prototype (finding 1).

## 1. §8 read by its builder

Everything in §8 can be built as written except the two points marked "should fix"; the rest are precisions.

1. **Should fix (§8.1.8, §8.11 (c)): the oracle's own sums do not check the block weight.** P4-3's reason (a query of
   `y_block_sumsq` alone never reaches the engine, so the oracle's own computation must not be looser than the engine)
   holds for the block weight too, and `_metric` left-aligns whatever it is given: a block weight `(d,)` at
   `order=(2,)` (block shape `(d, 3)`) is applied per mode over all slots, silently, ragged and packed (checked on the
   prototype: both accepted, `y_block_sumsq` of shape `(2, 3)`). Proposal: the helper also reads the block weight with
   `jets._read_block_weight(block, (d,)+F | F | (), kind, order, 'LeastSquaresOracle.query')`, `d` from
   `frame_shape(frame)`; its docstring's second paragraph says "``y``, the full weight and the block weight are first
   checked by the engine's rule (... the block weight exactly the block shape)". Static, free under `jit`.
2. **Should fix (§8.1.8): which function checks the shapes in the helper.** `jets._check_of_type_of_z` reads `W` and
   every `N_i` off the sample, so on a uniform frame it checks a ragged `y` against `N_i` only if the sample is ragged
   and a packed one against `N` only if the sample is packed; under D1 the two may be mixed (the engine reads the edges
   from the frame, `sampling_variables.py:1962-1970`). And the prototype packs a ragged `y` before checking it against
   `N`, so a mode wider than its `N_i` but within `N` would pass (G1). Proposal: split `_check_of_type_of_z` into its
   reading of `z`'s shapes off the sample (kept, with §8.4.5's signature and docstring) and a private rule core that
   takes the expected shape of each array and the axes that may be 1 (one rule and one wording for `check_data`, the
   batch's `check` and the oracle's sums). The helper passes shapes read off the frame: per mode `F+W+C+(N_i,)` for a
   ragged object (either layout), one shape `(d,)+F+W+C+(N,)` for a packed one on a uniform frame (no loop over its
   slices); checked first, packed after. A private function of `jets` that §8 does not name: the orchestrator's to
   accept; the alternative is a third copy of the rule in `backend/fitting.py`.
3. **Minor (§8.1.8, §8.1.9).** The helper's list does not say where `C` sits; the reductions locate it from the end
   (before the edge for probe, last for apply and entries): form-free, and on the ragged layer the same axes today's
   code sums, so bitwise. When both sums are wanted the terms are computed once (§8.1.9 says "once each").
4. **Minor (§8.11 (b)), sites it misses:** `tests/backend/test_zero_reference.py` (one `derivative_fit(..., weight=)`);
   `test_jets.TestFrontendReach` must gain the six re-exports of P4-1 in `from_jets` (and its docstring's count, twelve);
   `test_least_squares_oracle.py`'s own one-weight oracles `y_metric_y`, `y_block_metric_y` (`:96-113`) take the two
   weights (through `oracle_sweeps/oracle.py`'s two-weight functions). My choice, by D5's reason: the test-local
   helpers that take a block table as `weight=` (`test_curvature`'s `_deriv_fit`, `_pd_fit`, `_plain_fit`,
   `_shared_fit` and their two `_away_from_singular` twins, `test_uniform_curvature`'s `_kind_setup`, `_pd`,
   `_exact_models`, `_shared_exact_models`, `_uniform_shared_problem`, `test_optimizer_display`'s `_batch`) are renamed
   to `block_weight=` too; the 2026.5.0 helpers (`old_vocabulary`, `old_model`, `_fmodel`, old-form calls) keep `weight`.
5. **Minor (§8.8.2):** "in the order of §5's list" is not an order of the import lines. I take the docstring's
   (`derivative_block_weight_to_taylor`, `prepare_probe_derivative_data`, `prepare_apply_derivative_data` after
   `taylor_to_derivatives`; the three metrics after them), each old name kept at the end of its group, so that part 5
   deletes lines and moves none.
6. **Minor:** §8.4.4 (two), §8.4.5 and §8.4.6 quote `jets.py` at lines moved by part 3's fixes (the text is found
   verbatim elsewhere); §8.11 (b)'s line numbers likewise. I build by text.
7. Checked and true of the code I will write: the batch's texts (§8.1.3 to §8.1.6; the four `data_metric`, `check`,
   `take` examples by hand: `[0.5, 2.0, 4.5]`, `[4.0, 16.0, 36.0] [1.0, 4.0, 9.0]`, the block weight `(10,)` refused,
   `0.5` passed through), `pack_batch` (its refusal order; `(2, 3, 1, 6)`), the translation (§8.7, `k1/part4_check_math.py`
   3a to 3f), the pages (`y3` and the `taylor_to_derivatives` output are ragged).

## 2. The order of the build

Each step leaves `import t3toolbox` working. Texts pasted from §8 (as revised by its review), never retyped.

| step | what | red / green at its end |
|---|---|---|
| 1 | the backend together, since each reads the others' fields: `backend/fitting.py` (fields, `__init__`, `_BATCH_LEAVES`, `data_metric`, `check`, `take`; `_y_metric_y_terms` with findings 1 to 3, the four helpers deleted, the bridge gone, the reductions in `query`); `jets.py` (§8.4: `check_weight` deleted, `_check_of_type_of_z` with `size_one` and the rule core); `uniform_fitting.py` and `ut3_operations.py` (§8.2, §8.3); the texts of `backend/optimizers.py` and `optimizer_display.py` (§8.5, §8.6). Module doctests run and their outputs pasted | the five modules' doctests green; every fit through the harness, the translation, and every test that passes `weight=` red (`TypeError`); `test_oracle_data_space.py` fails at collection (it imports `pack_data`) |
| 2 | the translation (§8.7: block weights, `prepare_{probe,apply}_derivative_data`, P4-5's unpacking, `ut3_operations` imported) and `t3toolbox/fitting.py` (§8.8: six re-exports, the list, one word) | targeted: `TestTheTranslation` (19 pins) and the four red examples green |
| 3 | the two pages (§8.9), each run on its own, outputs pasted | both pages green |
| 4 | `tests/_fits.py` (`fit`, `derivative_fit` by keyword; `shared_over`, `at_element` on `y` and the full weight only; `old_vocabulary` mapping its 2026.5.0 weight to the block weight; the module docstring) | targeted run of the harness's heavy files: most of the 172 nodes green |
| 5 | the tests of §8.11 (b) with finding 4, file by file, and part 4's new tests (note §6.3: `check`'s refusals of each weight; `take` against index loops; `pack_batch`'s three refusals and finite junk; `y_block_sumsq` and `<y, M y>` with `inf` and `nan` in the padding of a packed `y` and full weight; the oracle's refusals of a `y` with a `W`, jet or edge of 1 and of a block weight of another shape for `y_block_sumsq` alone; the named laws with two weights; one old-form weighted call per kind against the new form built by hand) | targeted run of every touched file: green. **The suite turns green here** |
| 6 | the evidence (section 3), then `K1_part4_HANDOVER.md` | |

## 3. Every fit gives the numbers it gave before K1

- **The battery** (`k1/battery.py`, `new` form; the batch is two-weight from part 4, and the old names it does not call
  in that form still exist): `old` regenerated from a `git archive` of `282b46a9` (`python -B`), `new` on part 4's tree,
  `--compare --expect new`. **Its rounding tags never match** (`'uniform/y_block_sumsq'` against keys like
  `oracle/probe()/uniform/C0/none/full/y_block_sumsq`): fixed first (a key with `/uniform/` ending in either name), or
  the uniform rows would be judged bitwise. Rows added before `old` is regenerated (the script is the same on every
  tree): the batch's `data_metric`, `take`'s full weight, `pack_batch` with a full weight; short backend `newton_cg`
  runs of the harness's patterns (derivative fits of the three kinds with no weight and with a block weight, a stacked
  shared fit, a uniform derivative fit, a full weight per sample, both weights); the old form for `apply_derivatives`
  and `entries_derivatives` with weights and for a uniform `x0` with packed probe data (P4-5). Expected: bitwise but
  the "both" rows, the uniform probe `y_block_sumsq` and `f_resolution` (rounding) and the jitted row. The engine rows
  also against part 3's tree (`part2` form), bitwise: part 4 does not touch the engine.
- **`TestTheTranslation`'s 19 pins**, unchanged (rtol 1e-8), and its structural test reading `batch.block_weight`.
- **The examples and the pages that were red:** each of the 14 examples' output on `282b46a9` and on part 4, compared
  line by line (the printed numbers equal); the pages' pasted outputs equal to the old ones where they print numbers.
- **The tests' own numbers:** audit (a), no assertion or tolerance changed outside the refusal tests of note §6.2.
- `k1/part4_check_math.py` pointed at the library's helper as the second implementation the loops pin.
- **The slow tier, serially,** in part 4 (my recommendation): this is the first tree since part 1 on which the weighted
  and derivative fits run, through part 2's engine with a block weight for the first time.

## 4. The weights audit

`k1/diff_audit.py <part 3's commit> --part 4 --reasons k1/full_weight_reasons_part4.tsv` (the file written by a copy of
`k1/part2_reasons.py`). Expected: every removed `blocks_to_weight(k, o, b, y)` paired with `block_weight=b` (the hand-
built batches of `test_fitting`, `test_dispatch`, `test_optimizer_display`, `test_data_metric`, `test_type_laws`,
`test_sampling_typed`, `test_block_sums`, the two pages, the docstrings of `backend/fitting.py`); reason lines for the
harness's internals (`np.asarray(weight)` becomes the parameter), for every renamed harness or helper keyword (one
reason per callee: "a block table, D5"), and for every `full_weight=` (per entry, per sample, an old full-form weight
written out on a structural axis), the apply and entries ones marked. **What it cannot see**, read by hand and listed
in the handover: the library's code (`_old_fit`, `pack_batch`), what `shared_over` and `at_element` now leave alone
(the block weight gains no `C`), attribute reads (`batch.weight` becoming `batch.block_weight`, where
`test_curvature`'s expressions lose their reshapes), weights built in another module (`tests/_derivative_data.py`,
`oracle_sweeps`), and constructions through a subclass or a variable (`test_optimizers`' `_BareBatch` and siblings).

## 5. Risks, and the checks I add

- **Cases hidden behind red nodes** since part 2 (note §2.2): the battery's new fit rows and the slow tier.
- **`y` exact at the oracle's own sums** may refuse tests other than `TestSharedData` (a validation batch, a display
  test): the targeted run says; each is rewritten written out, with a refusal test, never weakened.
- **Masking by selection:** the zero of the array's dtype, the mask before `_metric` casts (a float64 `1e200` becomes
  `inf` in float32), a host mask under `jit`: a float32 packed `y` with float64 junk, and a jitted `y_block_sumsq`
  query in `test_dispatch`.
- **A wrong conversion that gives the same numbers** (apply and entries: block passed as full): the audit's reasons.
- **P4-5's unpacking** changes the path of a packed old-form probe dataset: a test on a stacked uniform `x0` against
  the ragged call.
- **Mutations** (scratch copy, `python -B`): note §6.4's part-4 rows, §8.11 (c)'s four, and finding 1's check removed.
- **Context:** the build is large; I keep `K_IMPLEMENTER_CARRYOVER.md` current at each step's end.
