NOT YET: review incomplete (one item left: the floor runs of K1's changed test files, (c))

# K1 part 5, build review round 1, and K1 as one change

Reviewer 10 (Claude), 2026-12-01, from 11:33 CT. Tree: `k1-wip`, the built part 5 uncommitted over `166edc35`/`3b1e1bc5`
(library and tests as `git diff HEAD`: 21 files, 321 insertions, 978 deletions). My snapshot of the tree for static
work: `scratchpad/reviewer10/built/` (copied at 11:33, before anything else ran).

## Established by my own runs

1. **The public surface** (`r10_surface.py`): against `ff31188e`, exactly the four names removed from
   `t3toolbox.backend.jets` and `t3toolbox.fitting`, nothing else in the twelve modules (`rec/surface_built.json`);
   with my earlier diff `282b46a9` -> `ff31188e`, K1's surface is the plan's (§2.3, §4.3, §5 marked K1) plus the
   ruled `flat_draw(batch, batch_size)`.
2. **Part 5 changed what it says and nothing else.** A unit-by-unit `ast` comparison of the nine library modules
   against `ff31188e`:
   - `jets.py`: gone exactly `_taylor_weight`, `_mode_weights`, `_check_pair`, `data_metric`, `blocks_to_weight`,
     `derivative_weight_to_taylor_weight`, `_taylor_weights`, `prepare_derivative_data`; changed only the module
     docstring (the four edits of §9.1 and "still" dropped), `_taylor_block_weight` (the fold), `_metric` (the callers'
     sentence, review finding 6 wording), and annotations only in `_read_jet_axes`, `_read_full_weight`, `_probe_pairs`,
     `_apply_pair`, `_turned_back`, `_prepare_derivative_data` (comment columns moved with them; no comment text
     changed but the new return-tuple lines);
   - `sampling_steps._modes`: its return annotation only; `backend/fitting._y_metric_y_terms`: "a later slice ends it"
     gone, the line shortened, nothing re-filled;
   - `apply`, `entries`, `probing`, `manifold`, `tucker_tensor_train`: 22 changed lines, all §9.3's, the kind's metric
     right at each (7 apply, 3 entries, 6 probe; 6 lines name the batch's method only);
   - no unused import in `jets.py`; `t3toolbox/fitting.py`'s unused `annotations`, `dc`, `fb`, `breg` predate K1;
   - no name of the four, of the deleted helpers, of a part or of a K slice in `t3toolbox/`, `docs/*.md`,
     `docs/contributor/*.md`, `docs/*.rst` or `examples/` (grep).
3. **The fold is bitwise** (my own script, `scratchpad/reviewer10/fold.py`): `derivative_block_weight_to_taylor` and
   both `prepare_*`'s block weight on `ff31188e` and on the built tree, 216 cases (orders `()` to `(4, 3)` and
   `(1, 0, 2)`, lead 0 and 1, float64, float32, float16, int64, numpy and jax): every array equal in dtype, shape and
   bytes.
4. **The numbers before K1**, on the built tree:
   - `r9_record.py`: against `282b46a9` PASS (10,565 bitwise, 2,673 rounding <= 8.8e-16, 8 optimizer rows <= 1.9e-14),
     pairs bitwise; **against `ff31188e` every one of 13,246 keys bitwise**;
   - `r10_record_ext.py`: numpy 4,320 keys and jax 510 keys PASS against `282b46a9`, and bitwise against `ff31188e`;
   - `r10_rule_table.py`: 1,308 verdicts, every place agrees.
5. **The re-based refusal of a weight that grows `r`** (my prose finding 2): rows in
   `test_data_metric.TestTheThreeMetrics.test_the_refusals`; my mutant of `_read_full_weight` (an axis may differ when
   either side is 1) now fails 8 subtests of `tests/test_data_metric.py`.
6. **(b) the whole-K1 audit of the kind and the order, FAIL (8):** not part 0's entries. Part 0's own record
   (`k1/part0_audit.txt`) is a PASS with no entry of the class `COUNT`; the eight of `k1/k1_audit_part0_whole.txt` are
   all `COUNT` (the number of batch constructions in a scope before K1 and after it), which a whole-K1 run must
   produce wherever parts 1 to 5 rewrote a test. I read each new construction: `backend/fitting.py` `data_metric`'s
   doctest and `uniform_fitting.pack_batch`'s (literal kinds and orders matching their data, printed by real runs);
   `test_uniform_fitting.TestPackSampleAndData.test_the_forms` (literals matching the sample and data built beside
   them); `test_block_sums...test_shared_by_the_stack_and_by_the_samples`, `test_data_preparation...block_shape`,
   `test_dispatch.check`, `test_jets...test_no_weight_returns_the_factorials` (the scope's own loop variables `kind`,
   `order`, from which the sample and the data are built); `test_oracle_data_space...without_it` (0 after: its
   constructions moved into a helper called with the loop's `kind`, `order`). None can pair a wrong jet shape with its
   data. The handover's §3 says they are "the same COUNT/ORPHAN classes part 0's review read": not so (finding 2).

7. **(a) the weights audit.**
   - **Part 5's 23 entries, read against their sites.**
     - The 14 entries "removed with their subject" are what the scan's TESTDEL verdicts say: the deleted functions'
       doctests, the two deleted `blocks_to_weight` tests, the old rows of `test_dispatch`, and `test_type_laws`'
       `blocks_to_weight` subTest.
     - **The 7 positional block weights:** I listed every call of the three metrics and the four converters in the
       seven re-based test files, by `ast`, with the expression in the block position and in the full position.
       Every block table of a re-based test sits in the block position: `test_data_metric:199-205`,
       `test_dispatch:554`, `:593-606`, `:695-706`, `test_type_laws:99-102`, `:181`, `:187`. Every full weight sits
       in the full position. The `test_sampling_typed` re-bases pass the table by keyword or through `prepare_*`.
     - **`test_block_sums.weight_forms`' "per block"**, placed by `reshape`: read. The placed table feeds only the
       dense oracle (`oracle.py`'s `np.repeat` sums); the engine gets it back as `block_weight` (`engine_weight`, the
       reshape inverted).
     - **The `B-NOREASON`:** `test_the_batch_method`'s unchanged `block_weight=b`.
   - **The plugin `k1/part5_witness.py`** binds each call's arguments by `inspect.signature`, so a positional table is
     read as what its position makes it. It recomputes each call with the old one-weight function, the table placed
     by `blocks_to_weight`, and compares values, dtype and shape. Bitwise is required; rounding (1e-14 in float64)
     is allowed only where both weights are given. Its run log (79 passed, 1,913 subtests) and totals (592 bitwise,
     43 rounding, 5 dtype, 0 differs) are consistent with that code. I did not rerun its planted fault.
   - **For K1 as a whole:**
     - the per-part reason files of parts 1 to 4 were each read by that part's reviewer (decision 66 for part 3's
       four positional entries);
     - part 5's are read above.
     - **The structural argument that closes the rest.** Since part 3 a full weight has exactly `r`'s rank. So a
       block table (`F`, or `()`) handed over as a full weight is refused wherever the data have a sample axis or a
       stack axis. It is legal, and gives the same numbers, only where `r`'s whole shape is the block shape: an apply
       datum with `W = C = ()`, or one entries datum. No fit has such data.

     I judge this enough. What is missing is only the tool's positional binding (the handover's §8), which would
     mechanize the reading done here.
8. **The tally of the whole of K1** (`k1/tally_k0_to_k1_chain.txt`, planted chain first):
   - The 18 renames are the same tests under their part's name (a class renamed: `TestTheWeightIsOfTheTypeOfZ` to
     `TestTheTwoWeights`; or a subject moved: `check_weight`'s rows onto the batch's `check`, the oracle's
     constructor test onto the batch's), each reviewed in its part.
   - The 11 part-5 deletions: each subject is gone. Their properties that still hold are tested elsewhere:
     - the rank, mode-count, packed/ragged and scale refusals: rows of `test_the_refusals`;
     - "a weight never grows `r`": the new rows, item 5;
     - the result's structure: the against-loops tests;
     - the derivative-data trio: `TestTheDerivativeBlockWeight` (factorials written out; the objective on
       derivatives with a full weight passed through; the forms and the validation data).
   - The other 14 deletions are part 3's `TestDualJet` and one `check_data` test, plus part 0's one; they were
     reviewed in those parts.
9. **The gate taken from the builder's logs, after checking times.** Every changed library, test and doc file was
   last written at 10:06:44; the builder's steps all ran later:
   - module doctests 323 passed (10:44);
   - the quickstart;
   - the pages one by one, 47 files, 0 failures;
   - the 14 examples (10:54);
   - Sphinx `-W`, 0 warning lines (to 11:07);
   - the slow tier, 52 passed, 13,076 subtests (to 11:30).

   The examples against `282b46a9` (`k1/part5_examples_compare.txt`): 7 identical, 6 equal but for timings, and
   `fit_probe_display` differing only in the display's per-row seconds column, which r9's compare tool does not mask.
   **My own `-v` suite run** (`run_gate.sh --detach -n 2`, `PYTEST_ADDOPTS=-vv`, started 11:33, after the last write
   at 10:06; 34 minutes; lowest MemAvailable 2.9 GB): **1,898 passed, 5 skipped, 1 xfailed, 90,624 subtests, no
   failed or errored node**. These are the builder's counts exactly. The log is kept as
   `k1/reviewer_tools/r10_part5_suite_v.log.gz`.
10. **The `typ.Any` table (67, `k1/any_table_part5.txt`).** Every remaining entry is one of these:
    - an object in two forms: the batch's fields and `data_metric`, the probe metric, `_probe_pairs`, the checkers'
      `value`, the engine's and the steps' `y`, `full_weight`, `r`, `Jp`, `z`;
    - the sample in two forms or an index: `sample` of the batch, the engine and the checkers;
    - duck-typed by design: the optimizers' protocol arguments;
    - older than K1, with only comments changed: the frontend's `regularizer` and `frame`;
    - the engine's return, under the engine's exemption.

    The 16 tightened ones are annotations only (item 2). They are true on both layouts and under jit: each names one
    array, an `Optional` of one, the jet shape, or `prepare_*`'s by-kind union, and the battery's jitted rows and
    `test_dispatch` run through them unchanged.

11. **The page `docs/contributor/signature_style.md`**, read whole as built: the new exemplar
    (`t3_probe_corewise_transpose`, verbatim from `probing.py:260-270`) shows what the paragraph that points at it
    teaches:
    - role names;
    - `X`, `X*`, `P_in_i⊗V_i`, `P*⊗V_i`;
    - bracketed groups such as `[W]+[K]`;
    - the `len=d, elm_shape=` grammar;
    - an expanded return with a continuation line.

    The two sentences my prose review flagged now agree with it (`(tucker_cores, tt_cores)`; "the diagonal of `M` is
    `gamma * ...`"). "identifiers stay ASCII (`omega`, `gamma`)" is P19's notation pass.
12. **The final list of what K1 leaves** (`K1_part5_PLAN.md` §4, which the handover's §6 cites): my seven additions
    and the K0 carry-forwards are rows 111 to 116; with the earlier rows it matches my own list. Complete.

## K1 as one change: my judgement

K1 is what the plan's §2, §4.3, §4.4 and §5 asked of it, and nothing more:
- two named weights with one legal shape each;
- `y` exact;
- the metric split by kind;
- the kind and the jet shape moved into the batch, with its methods;
- the weight-carrying helpers under kind-first names.

The surface diff is the plan's to the name and the argument order. Every single-weight number of the tree before it
is reproduced bitwise, optimizer paths included, by three independent records. The only numbers that move are
regroupings: both weights, and the uniform layout's two data sums. Each was predicted by the design note and is
bounded at about 1e-15.

What I would not want on the main branch, and K1 avoids: a broadcasting size-1 axis carrying meaning (gone), a
kind-free metric that misreads a per-slot table at `d = n + 1` (gone), and a silent wrong answer between forms (the
probe helpers refuse a packed array).

What remains is debt that K1 states rather than hides:
- the rule written twice, now three pairs, `y`, the full weight and the block weight, each pair agreeing case for
  case;
- 67 `typ.Any`s, each with its class;
- the engine's product mask.

**For K2:**
- `RaggedOrPacked` replaces the "two forms" class of the table: the batch's `sample`, `y` and `full_weight` hold
  either form without returning it, so they need the plain alias, which is still open with the maintainer.
- `backend/packing.unpack_vectors(packed, mode_sizes)` is the function eight texts already name.
- `frame_stack_shape` is today's `backend/fitting._stack_of_frame` (`:346`).
- The public full-weight checker should be built on `jets._check_against_z`, the one statement of the rule that the
  checkers, the batch and the oracle's sums share, so that K2 does not add a fourth.

## Not established: (c) the floor runs

I started all 34 test files K1 changed, on `tttt` (Python 3.9, numpy 1.22, jax 0.4.30), serially, on my snapshot of
the built tree (`scratchpad/reviewer10/floor.sh`, 900 s per file, results to `scratchpad/reviewer10/runs/floor.txt`).
I stopped it while its first file (`tests/backend/test_curvature.py`, a long one) was still running, because I had to
hand back. **No floor result is recorded for part 5's tree.** What exists:
- the builder's syntax check, every `.py` K1 changed parses on 3.9 (`k1/part5_floor_syntax.txt`);
- my trial on `ff31188e`: 58 modules import, 9 changed test files and 207 tests pass.

To finish: rerun `floor.sh` detached, ideally with the light files first and the curvature and optimizer files last.
Classify any failure as the environment's (numpy 1.22, below CI's 1.26) or K1's.

Everything else asked of this review is established above, with no blocking and no should-fix finding. **When the
floor runs pass, the verdict is SIGN OFF** (with minor findings 2 and 3, both texts of the handover's).

## Findings

1. *(none open in the code or the tests)*
2. **Minor: the handover's account of audit (b) is wrong in one clause** (`K1_part5_HANDOVER.md` §3, audits row): part
   0's record has no `COUNT` entry; the eight are later parts' rewrites, read above. Correct the clause.
3. **Minor: the handover's §7 says "the display refuses a validation batch of another kind, order or block shape".**
   `make_newton_display` refuses another kind or jet shape (`optimizer_display.py:578`); the block shape follows from
   them. Drop "or block shape", since the squash's message is drawn from §7.
