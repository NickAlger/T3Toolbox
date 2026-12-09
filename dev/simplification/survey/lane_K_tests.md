# Lane K: the test suite

Surveyor's report, 2026-12-08, branch `graded-messages`. Read-only; nothing was run except AST/grep counting scripts
(in `/tmp/claude-1000/s/525195514197/scratchpad/survey/k/`: `count.py`, `classify.py`, `val.py`, `who.py`,
`helpers.py`, `dispatch.py`, `doc.py`; raw output `counts.txt`, `eq.txt`, `eq_float.txt`, `pad.txt`, `pad2.txt`,
`hist.txt`). Timings are from the archived per-test JUnit run
`dev/archive/process_2026-12-08/speed/data/suite_junit_baseline.xml.gz` (2,087 tests, 5,399 s summed test time).

**Headline numbers.** 60,804 lines in `tests/`; 2,080 test functions in 82 files plus 15 helper modules. Of the
lines: 46.9k code, 5.7k docstrings, 1.8k comments, 6.5k blank. Test-function bodies are 36.9k lines; non-test
helpers (setUp, builders, oracles, check functions) are 11.7k lines in 1,345 functions. About 1,300 references to
plan labels (`T21`, `S7b`, `P16`, `K1`, `m38` ...) sit in test docstrings and comments.

---

## 1. Map of the suite

Kinds use CLAUDE.md's table: **D** dense ground truth, **I** identity (adjoint, FD, round trip), **L** other layer
(uniform vs ragged, jit vs eager, frontend vs backend), **S** slow direct implementation / reference module,
**St** structure (shapes, masks, raises, which function is called). The kind is the dominant one from reading the
file's docstring and a sample of tests; most files mix. "Time" is the file's share of summed test time.

| File | Lines | Tests | Area | Kind | Time |
|---|---:|---:|---|---|---:|
| test_dispatch.py | 4523 | 115 | jax/jit of everything; compile counts; optimizer and alignment loops under jax | L, St | 49.8% |
| test_tucker_tensor_train.py | 3246 | 81 | `TuckerTensorTrain`: algebra, per-core SVDs, t3svd, sampling, transposes | D (strong), St | 1.9% |
| backend/test_optimizers.py | 2737 | 77 | newton_cg, CG, trust region, switch, timing, sgd/adam | I, L, St | 5.3% |
| backend/test_curvature.py | 2619 | 76 | exact Hessian building blocks and model | D, I (FD), S | 1.6% |
| test_sampling_definitions.py | 2245 | 72 | tests of the dense reference module itself, and engine vs reference | D, S, St | 5.2% |
| test_sharing.py | 1951 | 78 | shared Tucker factors: grouped t3svd, tied geometry, restarts | D, I, L | <1% |
| backend/test_uniform_curvature.py | 1885 | 42 | uniform exact Hessian vs ragged, junk padding | L, St | 2.2% |
| test_ragged_sequences.py | 1626 | 47 | input forms (sequence/packed), refusal tables | St (validation), D | 1.3% |
| test_uniform_manifold.py | 1579 | 104 | `UT3Tangent`, uniform geometry | L, D, St | <1% |
| test_fitting.py | 1527 | 54 | `LocalModel` frontend vs backend, exact mode | L (bitwise), I | <1% |
| test_optimizers_frontend.py | 1490 | 58 | frontend optimizers: forwarding, keywords, frontend==backend runs | L (bitwise), St (mocks) | 6.7% |
| test_manifold.py | 1282 | 57 | `T3Tangent`, MANIFOLD/COREWISE | D, I | <1% |
| test_uniform_frame_variations_format.py | 1240 | 83 | `UT3Frame`, `UT3Variations` | L, St, junk | <1% |
| backend/test_padded_frame.py | 1124 | 51 | padded frame (rank growth) | D, St | <1% |
| test_packed_frontend.py | 1115 | 40 | `PackedVectors` | St, validation | <1% |
| test_jet_contract.py | 1065 | 47 | `jet_contract` interpreter vs loop oracle | S, I | 1.6% |
| backend/test_optimizer_display.py | 1052 | 45 | the optimizer's printed table | St (text) | <1% |
| test_data_preparation.py | 1043 | 31 | derivative data, unscale coordinates | D, St | <1% |
| backend/test_padded_start.py | 1039 | 39 | padded start of newton_cg | D, St | <1% |
| test_jets.py | 1009 | 32 | jet helpers, converters, metrics | D, St | <1% |
| test_uniform_probing.py | 980 | 35 | uniform probe/apply/entries + transposes | I (adjoint), L, junk | <1% |
| test_uniform_tucker_tensor_train.py | 960 | 63 | `UniformTuckerTensorTrain` | L, St (masks) | <1% |
| test_contractions_interpreter.py | 898 | 20 | `contract` vs loop oracle; identifiability table | S, St | <1% |
| backend/test_uniform_padded_frame.py | 881 | 40 | uniform padded frame | L, St, junk | <1% |
| test_uniform_weighted.py | 863 | 37 | uniform weights | L | <1% |
| test_packing.py | 852 | 41 | pack/unpack, checkers' tables | St, validation | <1% |
| backend/test_frame_consistency.py | 809 | 39 | frame consistency predicates | St, junk | <1% |
| test_engine_data_space.py | 787 | 18 | engine's data-space variables | D, validation | <1% |
| test_sampling_uniform.py | 748 | 22 | engine on uniform layout | L, junk | <1% |
| test_oracle_data_space.py | 741 | 14 | oracle data space | D, validation | <1% |
| test_sampling_functions.py | 738 | 22 | public sampling functions vs autodiff | I | 1.0% |
| (51 more files, 33 to 659 lines) | ~13,800 | ~530 | | | ~10% |
| oracle_sweeps/ (7 helper files) | 1,752 | (7 tests in test_oracle_sweep.py) | review sweeps, kept "byte-close" | D, I | 9.9% |

How the files relate: there is no shared fixture layer. Each file builds its own points, frames and tangents
(`setUp` alone: 196 definitions, 805 lines). The cross-file helpers are `_fits.py` (a backend fit from specs, and
`old_vocabulary`, a translator from the 2026.5.0 call forms), `_derivative_data.py` (the removed `*_derivatives`
methods rebuilt from the merged ones), `_junk.py` (finite junk in padding), `_generic_twin.py`, `_typing_laws.py`,
`_jet_contract_cases.py`, `backend/_curvature_oracles.py`, `backend/_padded_frame_oracles.py`, and `oracle_sweeps/`.
Copy-paste between files is small: identical helper bodies of 3+ lines duplicated across files total about 180 lines
(`leaves`, `relerr`, `dense_probe`, `_corrupt`, `_full_unstack`, `_slice_frame`, `z_shapes`, `sample_of`, ...); with
near-duplicates (same name and purpose, different code: 11 `relerr`, 8 `_leaves`, 6 `sample_of`, 5 `_corrupt`, 5
`dense_probe`) perhaps 500 lines. Setup cost is per-file bespoke, not copied.

### Where the time goes (from the JUnit record)

| Group | Tests | Time share |
|---|---:|---:|
| `test_dispatch.py` | 115 | 49.8% |
| ...of which optimizer / alignment loops run under jax (eager and `use_jit`) | 25 | 23.5% |
| ...of which jit/dispatch lists of single functions | 45 | 14.4% |
| Padded-frame family (padded frame, aligned frame, padded start), all files | 189 | 22.5% (19.0% in 17 dispatch tests) |
| Optimizer-named tests, all files | 258 | 26.0% |
| Oracle sweeps | 7 | 9.9% |
| The 1,726 tests under 1 s | 1,726 | 3.2% |

---

## 2. Findings

### Summary table

| id | Category | One line | Size | Conf. |
|---|---|---|---|---|
| K1 | 2iii + 2i | Frozen copies of old implementations compared bit for bit (pre-trust-region CG, pre-S7 `_tied_solve`, pre-M2 seed, "today's" corewise dot, pre-S7b gauge residual) | 6 tests, ~250 lines; constrain CG, sharing, jets, corewise code | high |
| K2 | 2iii | A compatibility layer inside the tests: `F.old_vocabulary`, `_derivative_data`, oracle sweeps kept "byte-close" to 2026-08 copies, tests of 2026.5.0 call forms and removed names | ~20 tests direct, ~1,000 helper lines, feeds ~150 tests | high |
| K3 | 2ii | Output padding asserted exactly zero (uniform curvature `_compare`, `junk_is_zero`, `padding_is_zero`, pad-safe SVD, packing `signbit`) | ~45 tests carry it, ~60 assertions | high |
| K4 | 2i | "Frontend is the backend, bit for bit" and "default run is the spelled-out run, bitwise" | ~50 tests, ~1,200 lines; 68 s for one | high |
| K5 | 2i | Junk-vs-clean and jit-vs-eager compared with `tobytes`/`array_equal` instead of a tolerance | ~25 tests | medium |
| K6 | 3 | Error wording pinned: 381 `assertRaisesRegex`, refusal tables that pin the words and the order of checks | ~350 validation tests, ~5,700 lines | high (measure) |
| K7 | 3 | Implementation-path tests: mocks/spies (which function is called, call counts), `assertIs` object identity, signature order, "removed, not aliased" | ~100 tests, ~2,500 lines | high |
| K8 | other (cost) | test_dispatch's eager-jax optimizer/alignment loops and per-argument "numpy held outside the trace" recompiles | 25 + 45 tests, ~38% of suite time | high |
| K9 | duplication | Four direction-twin tests per operation in `test_tucker_tensor_train` (down/up/left/right SVD, tols, orthogonalize) | 12 tests, ~600 lines | high |
| K10 | duplication | retract tested at five levels, three of them aliases of one function | ~25 tests | medium |
| K11 | evidence (7) | Padded-frame family: ~110 tests, ~4,300 lines, 22.5% of suite time, for one feature (rank-growing restart) | | high |
| K12 | evidence (7) | Input forms (ragged vs packed, sequence vs array, old vs new form): ~6 files, ~5,500 lines mostly refusals | | medium |
| K13 | 2iv | Few raw-gauge comparisons; two that pin a gauge as a feature | ~6 tests | medium |
| K14 | other | Tests of the test oracle: `test_sampling_definitions.py` checks the reference module's own structure | ~25 tests, ~500 lines | medium |

### K1. Frozen old implementations, compared bit for bit (2iii + 2i)

*Where.*
- `tests/backend/test_optimizers.py:94-113` `_plain_cg_reference`: "FROZEN copy of the pre-trust-region (2026.2.0)
  eager CG ... must reproduce bit for bit (I-5). Do not modernize." Used at `:164-188`
  (`test_infinite_radius_is_the_plain_cg_bit_for_bit`), compared with `tobytes`:
  ```python
  self.assertEqual(_tree_bytes(p), _tree_bytes(p0))
  self.assertEqual((int(i), np.float64(rs).tobytes(), bool(ok)), (int(i0), np.float64(rs0).tobytes(), bool(ok0)))
  ```
- `tests/backend/test_curvature.py:382-430` `test_filtered_reciprocal_reproduces_the_tied_solve_filter_bitwise`:
  "equals the pre-S7 `_tied_solve` -- frozen here verbatim: its own double-`where` filter and its three einsums",
  `np.array_equal(udots[gi], frozen)`.
- `tests/test_data_metric.py:167-216` `test_through_the_metric_it_is_the_old_block_weighting_bitwise`: "against the
  pre-M2 seed written out, **bitwise**, in every pairing of float32 and float64".
- `tests/test_corewise.py:103-120` `test_no_mask_is_todays_code`: "`mask=None` ... give bitwise today's values: the
  formulas of the code before `mask=`", `tobytes` equality.
- `tests/test_uniform_manifold.py:1395-1473` and `tests/backend/test_tv_operations.py:141` `_utv_gauge_residual_b6ad78b`
  / `tv_gauge_residual` "the pre-S7b ... body (b6ad78b)". These compare to tolerance (1e-13), which is fine, but then
  also assert two current paths agree by `tobytes` (`:1472`).
- `tests/backend/test_optimizer_display.py:142`: "The 2026.2.0 header text, captured from the pre-trust-region
  formatter (fffdfde)".

*Why more than needed.* Each pins the floating-point summation order of a past version. Any refactor of CG, the tied
solve, the data metric or the corewise reductions (exactly what the simplification arc wants to do) turns these red
without a wrong answer.

*Options.* (a) Delete the frozen copies; where the claim matters, keep the mathematical one: "with `radius=inf` the
Steihaug CG is plain CG" becomes "converges to the same solution to 1e-12 and in the same iteration count on the
PD toy" (iteration count can legitimately change on an indefinite case; keep a tolerance). (b) Replace the "today's
code" test with the dense formula at a tolerance (the file already has one at `:93-98`).

*Lost / risk.* Nothing mathematical; a refactor that changes rounding will no longer be flagged. Callers: none
outside these tests.

*Size.* ~250 lines of tests; unblocks rewriting `_cg_solve`, `_tied_filter`, data-metric code, `corewise_dot`.

*Question for Nick.* None, I think: this is your 2i/2iii principle applied directly.

### K2. A compatibility layer inside the tests (2iii)

*Where.*
- `tests/_fits.py:195-313` `old_vocabulary`, `old_model`: "(oracle, batch) of a fit stated in the 2026.5.0
  vocabulary". Used by `test_fitting.py` (`_model`, line 76), `test_dispatch.py:54` `_fmodel`,
  `test_optimizers_frontend.py`, all three oracle sweeps.
- `tests/_derivative_data.py` (95 lines): "The `*_derivatives*` methods are gone. Their values are made here from the
  merged methods ... This serves the tests that still fit with the old call form". 150+ `dd.` calls across 17 files
  (53 in `test_uniform_probing.py`, 23 in `test_dispatch.py`).
- `tests/oracle_sweeps/README.md`: "Verbatim copies of the 2026-08-22 review's O1/O2 oracle sweeps ... Edit policy:
  keep these byte-close to the archived originals." 1,752 lines; 9.9% of suite time.
- Tests of the old call forms and removed names: `test_optimizers_frontend.py:432`
  `test_the_call_form_of_2026_5_0_is_refused` (pins the full message with `'^' + re.escape(words) + '$'`), `:496`
  `test_removed_and_public_names` ("removed, not aliased"), `test_ragged_sequences.py:1511`
  `test_the_deleted_names_are_gone`, `:1160` "What a 2026.5.0 caller meets with packed input", `test_jets.py:914-971`,
  `backend/test_optimizers.py:1311`, `test_packing.py:311-541` ("The old tables of `jets.check_sample` ... run
  through `check_vectors`"), `backend/test_padded_frame.py:739-763` (the 2026.4.0 store letters, message mentions it).
  68 lines in tests mention a release number (`2026.x.0`).

*Why more than needed.* The tests were written against an API that no longer exists and were kept alive by a
translator, so a reader of `test_fitting.py` sees `kind='probe_derivatives'` and has to learn a vocabulary the
library dropped. The refusal tests pin library code whose only purpose is to tell a 2026.5.0 caller what moved
(the library side of this belongs to other lanes; the test side is ~15 tests).

*Options.* (a) Port the callers to the current API (`LeastSquaresBatch(kind, order, sample, y)`), then delete
`old_vocabulary`/`old_model` and most of `_derivative_data`; mechanical but wide (~150 call sites). (b) Drop the
"byte-close" policy for the oracle sweeps and let them use the current API. (c) Delete the "removed name stays
removed" tests: Python already raises `AttributeError`; they test nothing in the library.

*Lost / risk.* None mathematically. Option (a) is the bulk of the work; it can be done file by file.

*Size.* Helpers ~400 lines; refusal/removed-name tests ~300 lines; the porting touches ~150 call sites.

*Question for Nick.* If the library drops its "your 2026.5.0 call form is gone" messages (another lane), these
tests go with them. Does the arc keep any migration messages at all?

### K3. Output padding asserted to be exactly zero (2ii)

*Where.*
- `tests/backend/test_uniform_curvature.py:172-196` `_compare`, used 30 times: "is exactly zero everywhere else",
  `test.assertTrue(np.all(u[~ind] == 0.0), '%s: a padded slot is not exactly zero' % label)`; `:1202`
  `_compare_levels` "exactly 0 beyond them" (3 uses).
- `tests/backend/_uniform_padded_frame_testing.py:126` `junk_is_zero` (11 uses, incl.
  `test_dispatch.py:3221` "the junk exactly 0").
- `tests/test_packed_frontend.py:48` `padding_is_zero` (7 uses); `tests/test_packing.py:151`
  `np.all(got[~real] == 0.0) and not np.signbit(got[~real]).any()` (pins that padding is +0.0, not -0.0).
- `tests/backend/test_linalg.py:72-73,409,422,462` pad-safe SVD/completion: "U pad rows not bitwise zero";
  `tests/test_dispatch.py:164-165` "bitwise pad-zero lost under jit".
- `tests/test_uniform_weighted.py:235-236,776`; `tests/test_sampling_functions.py:685`;
  `tests/test_uniform_probing.py:813` ('padding not zero').
- Not this class: `zero_padding=` keyword tests of `randn` (`test_uniform_manifold.py:1325`,
  `test_uniform_frame_variations_format.py:768`), which test an explicit option; and "zero-padded restart", which is
  a mathematical construction (rank growth), not junk.

*Why more than needed.* Under "junk is don't-care", what a function leaves in padding is unspecified. Each of these
forces the function to zero its output padding. The uniform-curvature helper is the largest: every uniform exact
Hessian action is held to it.

*Important distinction.* The suite's **junk-in tests** (finite junk in input padding; the real entries must not
change) are about real entries and are correct under Nick's principle. ~94 tests, ~1,850 lines use them
(`_junk.py`, `_corrupt`, `_garbage`, `_dirty_*`). They are what catches an operation reading padding. Keep them. Also
keep the "exact output masks" checks of `testing_strategy.md` (phantom rank); a mask is structure, not padding
content.

*Options.* Remove the zero-padding assertion line from each helper/test (in `_compare`, one line). The
`np.signbit` check goes entirely. For pad-safe SVD: keep orthonormality and reconstruction on the real block only.

*Lost / risk.* Nothing for callers who respect "junk is don't-care". Risk: some library code may itself rely on
zero padding produced upstream (e.g. a later op that does not mask its input). The junk-in tests are what would catch
that, and they remain.

*Size.* ~60 assertion lines in ~45 tests; no tests deleted. It unblocks dropping output masking in the library.

### K4. "The frontend is the backend, bit for bit" (2i, and trivia)

*Where.* `test_fitting.py:942` `_bitwise` and its 25 uses (`:415,418,583,587,1020,1073-1090,1130,1185,1198,1205,
1271-1291,1307,1464,1482`); `test_optimizers_frontend.py:739` `test_frontend_is_the_backend_run_bitwise` (68 s: five
12-step newton_cg runs, twice each), and the twins at `:839,911,973,1031,1123`; `backend/test_optimizers.py:1973`
("x and stats bitwise on vs off" for timing), `:2312,2359,2371,2388,2514` (default run equals the spelled-out run,
bitwise; `switch_k=0` is the exact run bit for bit); `backend/test_curvature.py:1285,1297,1855`
(exact gradient IS the Gauss-Newton gradient, bitwise); `test_sharing.py:203,434,1660` (all-singleton sharing
dispatches to the unshared path, bit-identical). About 50 tests, ~1,200 lines.

*Why more than needed.* The claim is "the frontend forwards". Bit-for-bit across a whole optimizer run pins every
operation order in both layers. It also costs: these are among the slowest numpy tests. The forwarding is already
pinned more cheaply by the mock tests (`test_optimizers_frontend.py:564`
`test_newton_cg_forwards_each_keyword`).

*Options.* (a) For forwarding: one row (or a 2-step run) at a tolerance, or the mock test alone. (b) For "exact
gradient is the GN gradient", "default equals spelled-out": `allclose(rtol=1e-12)`. (c) For "all-singleton sharing
is the unshared path": compare the dense tensors to tolerance; it then no longer forbids the sharing code from
handling singletons its own way.

*Lost / risk.* A frontend that adds a small perturbation would pass a tolerance; that is a non-issue in practice.

*Size.* ~1,200 lines involved; perhaps 500 removable (the long twin runs), the rest a one-line change each.

### K5. Bitwise comparisons where a tolerance states the claim (2i)

*Where.* Junk vs clean: `test_equality_semantics.py:239-241` (`tobytes` of `corewise_norm`/`corewise_inner` on
junked vs clean tangents); `backend/test_uniform_curvature.py:521,665,820,953,1044,1264,1363,1482,1531,1549`
("leaves every exact action bitwise unchanged"); `test_uniform_weighted.py:204`. Two current paths:
`test_uniform_manifold.py:1472`; `test_packed_frontend.py:179`; `test_contractions_interpreter.py:639`
`test_all_valid_splits_agree_bitwise`; `test_jet_contract.py:242` (NaN beyond the jet box, "bit for bit the
result with those slots cut off"). Cross-backend: `test_dispatch.py:3226-3228,3309,3328` (jax vs numpy "the old block
bitwise"). About 25 tests.

Most exact-equality hits in the suite are **legitimate**: of 475 `array_equal`/`assert_array_equal` hits, ~215
compare masks, ranks, shapes or indices, and most of the remaining ~260 compare data that was only moved (packing,
indexing, tied copies of a shared factor, a held variable returned as given). Those are data-movement facts, exact
by nature. The cases above are the ones where arithmetic happened on both sides.

*Why more than needed.* "Junk does not change the real entries" is a tolerance claim. Bitwise forbids designs where
junk enters and cancels (e.g. compute on the padded block then select), which are legitimate under the principle.
The jit-vs-numpy bitwise checks pin XLA's choices.

*Options.* `allclose` at 1e-13 relative. The NaN-beyond-the-box test in `jet_contract` is a different matter: it
pins that slots beyond the truncation are never read, which is a real property of the interpreter (they are not
padding). Keep it, at a tolerance.

*Size.* ~25 assertion edits.

### K6. Validation and error wording (3; measure only)

| Measure | Count |
|---|---:|
| `assertRaises`/`assertRaisesRegex` calls | 679 (381 with a message regex; median regex 23 characters, 90th percentile 52) |
| Tests whose assertions are mostly raises, or named for a refusal/mismatch/guard | ~350 tests (17%), ~5,700 lines |
| Lines inside `with self.assertRaises...` blocks | 1,471 |
| Files with the most: test_ragged_sequences (612 lines, 27 tests), test_packed_frontend (341), test_packing (275), test_engine_data_space (269), test_sampling_definitions (247), test_optimizers_frontend (230) | |

The heaviest pattern is the refusal table: `test_ragged_sequences.py:821` `refused(exception, words, fix, call)`, 47
uses, documented as pinning "the words before the message's first `;`, with rows whose answer would differ if the
order of the checks ... were another". That pins the order of validation, not only the rejection. The matcher arc
will rewrite these; when it does, asserting the exception type (and perhaps one keyword) is enough for most.

### K7. Implementation-path tests (3)

*Where.* Mocks and spies (which function ran, how often): ~68 tests, ~1,900 lines; 15 in
`test_optimizers_frontend.py` (336 lines), 8 in `backend/test_optimizers.py` (331), 6 in `test_jet_contract.py`,
5 in `test_dispatch.py`. Signature/docstring tests (`inspect.signature`, docstring tables): ~36 tests, ~640 lines
(e.g. `test_optimizers_frontend.py:446` `test_the_heads`, `test_sampling_graph.py:66`
`test_the_docstring_table_is_the_graph_row_for_row`). Object identity: 157 `assertIs` (e.g.
`backend/test_geometry.py:536-541` `self.assertIs(frame[0], dirty[0])`).

*Judgement.* Some pay: `test_sampling_graph.py`'s docstring-table checks keep the engine's declared table and its
docs in step; `assertIs(new[0][0], new[0][1])` checks that a sharing group is one array, which is the mathematical
content of tying. Others pin plumbing: `test_newton_cg_forwards_timing_only_when_set` (`:578`, 21 lines) checks that
a keyword-only parameter sits right after `cone_seed`; `test_retract_is_the_geometrys_and_the_backend_models`
(`test_fitting.py:1252`) spies that `shared_frame_data` is called zero times. These go the moment the forwarding is
simplified.

*Size.* ~100 tests, ~2,500 lines; perhaps half pin plumbing that the arc expects to change.

### K8. test_dispatch: what it is, and what it costs (cost against claim)

**Structure.** The stated claim (file docstring, `test_dispatch.py:4-15`) is "a jax input dispatches to a pure-jax
computation with no hidden numpy calls; `jax.jit` is the strong proof". A case is already one line:
`self.assert_jit_jax(lambda a: a.to_dense(), self.x)` (200 such calls, 37 `assert_jit_uniform`, 21
`assert_eager_jax`). Shared fixtures are built once in `setUpClass` (`:86-106`). A table-driven runner already
exists: `_check_jit_cases(cases_of)` (`:636-660`) takes `(name, fn, args)` rows; three tests use it
(`_jets_and_preparation_cases`, `_data_metric_cases`, `_kind_first_cases`).

What the file holds, by test purpose (my classification of all 115 tests, timed):

| Purpose | Tests | Lines | Time |
|---|---:|---:|---:|
| Optimizer / alignment loops under jax (eager and `use_jit`), eager==jit | 25 | 643 | 1,268 s (23.5% of suite) |
| jit/dispatch lists of single functions | 45 | 1,536 | 775 s (14.4%) |
| Compile counts, cache keys, stale closures | 8 | 241 | 97 s |
| Other: numerics under jax, dtype rules, traced-mask refusals, padded-frame dispatch, JVP-of-transpose oracle | 37 | 1,167 | 548 s |

So less than half of the file is the dispatch claim, and the dispatch claim itself is cheap to write.

**Could one parametrized table drive it?** Yes for the 45 list tests: they are rows of (function, argument builder).
`_check_jit_cases` is the model. Converting would save perhaps 300-500 lines (the lambdas stay; loops and comments
go). It would not save time.

**Where the time goes, and what would.** Two things inflate cost without strengthening the claim:
1. `_check_jit_cases` and `test_jit_jet_contract` (`:377-440`, 117 s) recompile every function once per argument
   with that argument "held outside the trace as numpy" (`:653-660`), and for two dtypes. That checks that dispatch
   reads all arguments, which is a property of one helper in `base/common` (the inference from inputs). Testing it
   once on the helper, and once per interpreter, would remove most of these compiles. `test_jit_jets_and_data_
   preparation` is a 6-line test that takes 82 s for this reason.
2. Eager-jax runs of iterative algorithms (`TestAlignedPaddedFrameFrontend.test_twins` 147 s,
   `test_newton_cg_keywords` 112 s with `max_newton=2`, `TestUniformAlignedLoopJit.test_eager_equals_jit` 115 s,
   `TestSwitchNewton.test_use_jit_*` 54-83 s, `TestPaddedStartSeam` 92 s). The speed report found these bound by
   compiling, not by step count: eager jax compiles every small op. A `use_jit=True` run proves the dispatch claim
   (a stray `np.*` on a tracer raises); the eager-jax run adds only "eager jax works", which follows from the
   per-function jit checks. Dropping the eager-jax half of each loop test, or running loops for 1-2 steps under jit
   only, is where the time is.

**Size.** test_dispatch could plausibly go from 4,523 to ~2,500 lines and from ~50% to ~20-25% of suite time
without losing the dispatch claim. Confidence medium on the numbers; the structure is high.

### K9. Direction twins in test_tucker_tensor_train (duplication; evidence)

*Where.* `test_tucker_tensor_train.py:1347-1843`: `test_down_svd_tucker_core`, `test_left_svd_tt_core`,
`test_right_svd_tt_core`, `test_up_svd_tt_core` (58-59 lines each), the four `*_tols` (49-53 lines each), and
`:1790-2019` the six `*_orthogonalize_*` (32-54 lines each). The bodies are copies with the method name and one
einsum changed.

*Options.* One test parametrized over the direction (a row: method name, which core, the orthogonality einsum).
~600 lines become ~150. *What it says about the library*: four near-identical public methods per operation
(`down_/up_/left_/right_svd_*`) whose tests are copies; that is evidence for the API lane.

### K10. retract at five levels (duplication)

Every test that exercises a retraction, by level:

| Level | Tests | Kind |
|---|---|---|
| frontend ragged `MANIFOLD.retract` | `test_manifold.py:713` (dense t3svd of base + v; rank preservation), `:770`, `:1098` | D |
| uniform | `test_uniform_manifold.py:1241` (safety); retract also in `backend/test_geometry.py:523` uniform vs ragged with junk | L |
| backend geometry | `backend/test_geometry.py:499` (corewise retract = cores + v) | D |
| `LocalModel.retract` == `geometry.retract` == backend `LocalModel.retract`, bitwise, plus a spy | `test_fitting.py:1252`, `:1435` | L, St |
| shared | `test_sharing.py:786` (retraction axioms), `:820` | I |
| second-order property | `backend/test_curvature.py:2303,2326`, `backend/test_uniform_curvature.py:1647,1680` | I |
| jit | `test_dispatch.py:283,1821,1840,2758,3363` | L |
| sweeps | `oracle_sweeps/o1_*` `retract_fd_jacobian` | I |
| docs | `docs/howdoi/tangent_vectors.md` (15 uses), `shared_factors.md`, three `examples/howdoi/*` | doctest |

Cheap insurance: the dense check, the axioms, the second-order check, uniform vs ragged. Bulk: the three-way
alias check in `test_fitting.py` (the model's `retract` is a forwarder to the geometry's; the test says so).

The other two operations requested:

- **t3svd.** Ragged anchor `test_tucker_tensor_train.py:2488` (dense unfoldings + the Oseledets error bound; a model
  test) plus 12 option tests (`_tols`, `_scalar_max_ranks`, `_assume_orthogonal`, `_dense`, `_dense_tols` (168
  lines for the dense-input variant), ...); uniform 17 tests in `test_uniform_tucker_tensor_train.py` (vs ragged and
  exact masks; short, good); sharing ~29 tests in `test_sharing.py` (grouped t3svd: these test a different operation
  and are not duplicates); weighted 6+6; `test_dispatch.py` jit at fixed ranks; `oracle_sweeps/o1_*`; docs
  `howdoi/rounding.md` (54 mentions), `compress.md`, `ranks.md`. Most of the duplication is in options, not levels:
  the tests are mostly about `rtol`/`atol`/`max_*_ranks`/`assume_orthogonal`/`squash` and their combinations.
- **tangent probe transpose.** Ragged `test_manifold.py:543` (adjoint identity + `sum_over_samples` = sum of the
  kept-W result, 35 lines; a model); uniform `test_uniform_probing.py:339-660` (adjoint, W-sum, masks are the gauge
  masks, junk-robust, exact masks; 8 tests, 115 lines); frontend T3 `test_tucker_tensor_train.py:2324,2366`;
  `test_dispatch.py` jit (4 tests); `test_ragged_sequences.py` (forms and refusals, 4 tests, 120 lines);
  `test_packed_frontend.py` (3 tests); curvature uses. Engine-level: `test_sampling_definitions.py:519`
  `test_g_and_JtJp_are_the_dense_jacobian_transposed`, `test_sampling_identities.py` adjoint per direction. This is
  cheap insurance: each level's test is short and states the adjoint identity. Bulk only in the form/refusal tests.

### K11. The padded-frame family (evidence for 7)

`backend/test_padded_frame.py` (1,124), `backend/test_uniform_padded_frame.py` (881), `backend/test_padded_start.py`
(1,039), `test_aligned_padded_frame_frontend.py` (306), helpers `_padded_frame_oracles.py` (187),
`_uniform_padded_frame_testing.py` (126), `_padded_frame_cycle_case.py` (83), and 19 dispatch tests (604 lines):
about 110 tests and 4,300 lines, and 22.5% of the suite's time (1,025 s of it in 17 dispatch tests). The tests are
good (dense per-edge oracle, `assert_padded` at `test_padded_frame.py:499`), but the volume and the share of runtime
for one feature (growing ranks at a restart, aligned to a hint) say the feature has many entry points (`T3Frame.padded`,
`UT3Frame.padded`, `fv_aligned_padded_frame`, `ufv_aligned_padded_frame`, `T3Tangent.align_padded`,
`UT3Tangent.align_padded`, newton_cg's `padded_from`, store letters `D U L R`, `use_jit`) each tested in each layer
and under jax. Worth the padded-frame lane's attention.

### K12. Input forms (evidence for 7)

`test_ragged_sequences.py` (1,626), `test_packed_frontend.py` (1,115), `test_packing.py` (852),
`test_sampling_typed.py` (545), `test_transposes_typed.py` (306), `test_type_laws.py` + `_typing_laws.py` (416):
~4,900 lines, plus the forms parts of `test_engine_data_space.py` and `test_oracle_data_space.py`. Their subject is
mostly which forms of an input (ragged tuple vs list vs packed array vs `PackedVectors`, mode-leading vs not, old
form vs new) are accepted or refused and with what words. A simple operation (probe a tensor with vectors) needing
this much testing of its argument forms suggests the forms themselves are the complexity. Confidence medium: I
sampled these files, did not read them through.

### K13. Gauge (2iv)

The suite mostly follows `testing_strategy.md` here: uniform-vs-ragged comparisons of gauge-carrying operations
compare dense tensors, norms or subspaces (`test_uniform_frame_variations_format.py:1078` states the rule). Raw-core
comparisons I found are of three kinds:
- same algorithm, junk vs clean input (`test_uniform_frame_variations_format.py:1199-1240`, garbage-robust frame
  cores compared entrywise to 1e-12): pins that junk does not change the gauge chosen. Mild; a subspace comparison
  states the claim.
- a gauge that is a feature: `test_weighted.py:411` `test_frame_is_in_the_t3svd_gauge` (the frame's Tucker cores equal
  `t3svd`'s raw, and the default sweep is shown NOT to be in that gauge); `backend/test_padded_frame.py:499-507`
  (the old frame verbatim in the leading slots of the padded frame). Here the data is the point; keep, unless the
  feature goes.
- two paths of one computation: `test_sharing.py:895` (an already-tied point's frame equals the base geometry's,
  bitwise), `test_fitting.py:1073` (`_bitwise(m.backend.frame, blm.frame)`). These are K4 cases.

About 6 tests; small.

### K14. Tests of the test oracle

`test_sampling_definitions.py` tests `t3toolbox/backend/reference/sampling_definitions.py`, the dense reference. Most
of its 72 tests check the reference against dense formulas and the engine against the reference (valuable). About
25 tests (~500 lines) check the reference module's own structure: `test_every_function_has_the_same_arguments`,
`test_every_function_has_a_doctest`, `test_the_module_calls_nothing_of_the_library_but_the_dense_functions`,
`test_the_guard_of_independence_sees_every_way_around_it` (`:1601`, 48 lines parsing import statements),
`test_they_are_in_their_modules_public_names`, the wrong-shape refusals of the reference itself (`:1710-1766`,
`:2101`). And `TestJetsTwoWays.test_every_variable` takes 84 s. A reference module guarded by its own 2,245-line test
file is heavy for code whose job is to be obviously right.

---

## 3. What the tests say about the library (question 7)

| Library function or feature | What its tests are mostly about |
|---|---|
| `down_/up_/left_/right_svd_*`, `*_orthogonalize_*` | four copies of one test (K9): one operation in four directions |
| `t3svd` | options and their combinations (`rtol`, `atol`, max ranks scalar or tuple, `assume_orthogonal`, `squash_tails`, sharing, dense input, uniform has no `rtol`) |
| `newton_cg` (frontend) | keyword forwarding, keyword order, `timing`, `cone_seed`, `switch_k`, `g0_reference`, the 2026.5.0 refusal; 58 tests in the frontend file, 77 in the backend file |
| padded / aligned frames | many entry points, each in each layer and under jax (K11) |
| sampling inputs | forms and refusals (K12) |
| `T3Tangent` operand scale (`_gauge_scale`) | bookkeeping of a private recorded scale through `+`, `*`, `-`, stacks (`test_manifold.py:1194-1276`, `test_uniform_manifold.py:1395-1580`, `test_tv_operations.py`): ~26 tests, ~450 lines for a tolerance used by the gauge check |
| `LocalModel.retract`, `.gradient` etc. | that they are the geometry's and the backend's, bitwise (K4, K10) |
| the optimizer display | 1,052 lines on the printed table's text and columns |

---

## 4. What is good and should stay (question 8)

| File or test | Why it is a model |
|---|---|
| `test_tucker_tensor_train.py:2488` `test_t3svd` | dense unfoldings and matricizations computed in the test, the Oseledets error bound and a rank upper bound; independent, close to the definition, able to fail |
| `test_manifold.py:713` `test_retract`, `:543` `test_tangent_probe_transpose` | one dense statement each (retract = t3svd of base + v; `<z, Jv> = <J^T z, v>`), with stacks |
| `backend/test_curvature.py` | every block against dense, finite differences and the dense Lagrangian (file docstring `:1-62` lists them); the strongest file in the suite |
| `test_sampling_identities.py` (257 lines) | identities only: `g` is the derivative of `f` by central difference, the adjoint per direction; short and independent |
| `test_uniform_probing.py:330-400` | the adjoint identity on the uniform layer over the stack matrix, plus exact masks and junk robustness: the strategy page in practice |
| `test_jet_contract.py`, `test_contractions_interpreter.py:664` | the interpreters against loop oracles over every library string |
| `backend/test_t3_orthogonalization.py` (125 lines), `test_t3m.py` (206) | short, dense-checked |
| the junk-in tests (~94 tests) | the right test of "real entries do not depend on padding" |
| exact-mask checks (`test_uniform_tucker_tensor_train.py:809-930`) | the phantom-rank blind spot, stated as structure |
| `test_import_graph.py` | enforces the backend folder layering cheaply |

---

## 5. Themes

1. **The suite tests the history of the code as well as the code.** Frozen old implementations, a translator from
   the 2026.5.0 vocabulary, verbatim-copy sweeps, tests that removed names stay removed, ~1,300 plan labels in test
   text. Principle: a test states what the library computes now; how it used to compute is in git.
2. **Bitwise is used where tolerance states the claim.** Exact equality is right for data that was only moved
   (packing, indexing, tied copies, masks, ranks). Where arithmetic happened on both sides, the claim is a
   tolerance. Principle: exact for structure and movement, tolerance for arithmetic.
3. **Output padding is asserted, input padding is tested correctly.** The junk-in tests match the principle; the
   "padding is exactly zero" assertions contradict it. Removing them is one line per site.
4. **Forwarding is tested by running the whole thing twice.** Frontend==backend bitwise over optimizer runs, and
   `LocalModel.retract == geometry.retract == backend`. Where a method forwards, one small test (or none) says so.
5. **Cost is compile, not convergence.** The measured reductions of step counts saved 3% (speed report). The time is
   in eager-jax runs of loops and in per-argument recompiles in test_dispatch. A jit run proves the dispatch claim.
6. **Test volume follows API surface.** Where the library has many entry points or argument forms for one operation
   (direction twins, padded frames, sampling inputs, newton_cg keywords), the tests multiply; the reductions there
   come from the library side.

---

## 6. Rough buckets (with uncertainty)

By test-function count (2,080) and by lines of test bodies plus their helpers (~48k of the 60.8k; the rest is
imports, blank lines, module docstrings). These overlap: a test can be in two buckets; I assigned each to its main
purpose.

| Bucket | Tests | Lines | Uncertainty |
|---|---:|---:|---|
| Essential (states a mathematical property against an independent check, or a needed structure check) | 55-65% | 55-60% | +-10 pts |
| Validation ("what raises", refusal tables) | ~17% (~350) | ~12% (~5.7k) | +-3 pts; measured by pattern |
| Duplicated across levels or near-copies (direction twins, frontend==backend runs, eager+jit pairs, alias checks, oracle sweeps over per-op tests) | ~8-12% | ~10-15% | +-5 pts; judgement |
| Trivia and plumbing (mocks/spies of forwarding, signature order, removed names, repr, object identity) | ~5-7% (~120) | ~5-6% (~3k) | +-2 pts |
| Pins don't-care behaviour as its main subject (frozen history, compatibility layer, padding-zero, bitwise twins) | ~3-5% (~80) | ~4-6% incl. helpers | +-2 pts; but ~10% of tests carry at least one don't-care assertion (K3, K4, K5), fixed by editing a line |

By time: test_dispatch is half the suite; its eager-jax loops and per-argument recompiles are about a third of the
whole and are the one place where shortening tests would shorten the suite.

## 7. Not determined

- I read about 40 tests closely and sampled the rest by pattern; the bucket shares rest on pattern counts and spot
  checks. A per-test hand classification of the 350 validation tests and the ~260 float `array_equal` hits would
  tighten them (half a day).
- Whether removing the padding-zero assertions (K3) uncovers library code that relies on zero padding from upstream:
  that needs the change made and the junk-in tests run.
- How much of test_dispatch's time would go with the K8 options: needs a timed run of a prototype.
- The how-do-I doctests and module doctests were counted by mention only, not read; how much they duplicate the unit
  tests is not measured.
- I did not check CI configuration or the slow tier (`T3TOOLBOX_SLOW_TESTS`).
