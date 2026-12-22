# Survey 22: the K arc's carry-over notes

Surveyed, both read in full:

- `dev/graded_messages/implementation/K_IMPLEMENTER_CARRYOVER.md` (1,677 lines), cited as **I:line**.
- `dev/graded_messages/implementation/K_REVIEWER_CARRYOVER.md` (1,358 lines), cited as **R:line**.

For provenance only, I also read `implementation/K_BRIEF.md` (cited **KB §n**) and a few entries of
`implementation/K_ARC_DECISIONS.md` (cited "decision n"); both belong to other surveys. A handful of open items were
checked against the tree and `git log` on 2026-12-05; where I did so, the row says "checked".

**Vocabulary of the arc** (used below without further definition):

- **K arc / packing arc:** slices K0 to K7 (2026-11-25 to 2026-12-05), on how ragged and packed data cross between the
  library's two layers. **Ragged** = a tuple or list of per-mode arrays of different shapes. **Packed** = the same data
  padded to one array of width `N` (the uniform layer's padded mode width), with masks saying which slots are real.
- **Axis letters:** `d` the number of modes; `W` the probe/sample stack; `C` the frame (base point) stack; `K` the
  tangent stack; `F` the jet (derivative-order) axes; the **edge** a trailing size-`N` axis on packed per-mode data.
- **Engine:** `backend/sampling_variables.py` (with the steps in `backend/sampling_steps.py`), the one kernel behind
  every sampling operation. **The reference:** `backend/sampling_definitions.py`, a dense, independent restatement used
  as a test oracle. **The oracle / the batch:** `LeastSquaresOracle` and `LeastSquaresBatch` in `backend/fitting.py`
  (the fitting layer's query object and its data). **The translation:** `t3toolbox/optimizers.py`'s `_old_fit`, which
  maps the 2026.5.0 call form onto the new batches.
- **Block weight / full weight (K1):** the two data weights. The block weight is one number per `(kind, order)` block
  (a table, broadcast; a plain number for entries). The full weight has the shape of the data `z` (per entry), with a
  size of 1 allowed only on `W` and `C`.
- **Faces / twins:** the public sampling entry points of a layer; the 18 (later 19) uniform functions that mirror
  ragged ones are "twins". **`PackedVectors` (K4):** the frontend class wrapping a packed per-mode array.
- **Junk:** arbitrary values written into padding by a test to prove the padding is never read. **Selection:** masking
  by `where(mask, x, 0)` rather than multiplying.
- **Parts:** a slice built in pieces. T = tests converted on the unchanged library; A = the additive library change;
  S = selection (K5); R = removal / refusals; D = K7's library part; ABC = K7's test machinery.
- **Process objects:** *design note* (the slice's plan), *prose edits* (`k<n>/prose_edits.md`, every changed docstring
  and message written in full before the build), *handover* (builder's report), *review rN* (verdict `SIGN OFF` or
  `NOT YET`), *battery* (a script recording many output values on two trees and comparing them), *tally* (per-test-node
  comparison of two `pytest -v` logs), *witness* (a pytest plugin hashing values at chokepoints during the suite, per
  node), *mutant* (a deliberate small break, to show a test catches it), *shim* (instrumentation in a scratch copy),
  *step scripts + `remake.sh`* (a build written as scripts that re-make the tree from a commit), *closer* (a fresh agent
  that applies another's step scripts and runs the long checks), *the gate* (`run_gate.sh`: `-v` suite, module
  doctests, quickstart, pages, examples, Sphinx `-W`, slow tier), *the floor* (old Python 3.9 / jax 0.4.30
  environment; locally `tttt`).

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `implementation/K_IMPLEMENTER_CARRYOVER.md` | Notes from about 40 implementer agents to successors: state, tools, pitfalls | 2026-11-25 to 2026-12-05 | RECORD (its "where it stands" parts are SUPERSEDED by each part's `*_HANDOVER.md`; its pitfalls are REFERENCE) | FOLD (pitfalls and facts into an orientation page; then ARCHIVE) |
| `implementation/K_REVIEWER_CARRYOVER.md` | Notes from about 33 reviewer agents: tools, bars, lessons, carried items | 2026-11-25 to 2026-12-05 | RECORD (tool tables SUPERSEDED; the "carried" lists and lessons REFERENCE) | FOLD (open items into the backlog, lessons into the process write-up; then ARCHIVE) |

Referenced from these two files, not surveyed here: the per-slice folders `implementation/k0` to `k7` (40, 174, 48,
109, 187, 152, 163, 208 files: step scripts, prose edits, scans, batteries, `reviewer_tools/`, gzipped logs and
records), about 330 files in `implementation/` (design notes, reviews, responses, handovers, build notes), and
`implementation/run_gate.sh` (+ `timed.py`), **still the gate script in use**. Many "records" the notes point to live in
the session scratchpad (`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-.../scratchpad/<role>/`, KB §5), which
the notes themselves say "may be cleared".

## 2. What was done

Library commits on `graded-messages` (from `git log`): K0 `282b46a9` (11-25 20:46), K1 `6229d101` (12-01 13:05),
K2 `8771fe33` (12-01 17:15), K3 `13439805` (12-02 07:55), K4 `614676f9` (12-03 16:13), K5 `9bf45937` (12-04 10:35),
K6 `e2dbba9b` (12-04 23:16), K7 `37415450` (12-05 11:22). Each slice was built on a side branch (`k1-wip`, ...) and
squashed.

**K0, the old sampling kernels deleted (2026-11-25).** Design note revision 2, three review rounds (SIGN OFF r3).
Build: the test edits first (run on the untouched library: 519 passed, 1 expected failure, 37,798 subtests), then the
mechanical cut `k0/delete_library.py` and hand rewrites from `k0/prose_edits.md`; `k0/k0_inventory.py --check` went
from 1,277 references to 0; 98 tests deleted (expected node count 1,882 = 1,979 - 98 + 1). Baseline suite 38:50 at
`-n 2`. One gate failure (a third "scan floor" assertion) fixed (I:3-58; first version of the reviewer file,
`git show 3a480e7c:...K_REVIEWER_CARRYOVER.md`). Build review: `K0_REVIEW_r1`, `r2` SIGN OFF.

**K1, the two weights (2026-11-25 to 12-01; six parts, ten implementers, ten reviewers per decision 83).**
- Part 0: the kind and the derivative order move into the batch; `flat_draw(batch, batch_size)`. Suite 1,887 passed,
  90,148 subtests; battery bitwise on 9,156 keys (I:80-119). Review r1 SIGN OFF, five minors (R:15-17).
- Part 1: the dense reference takes `block_weight=` and `full_weight=` (37 signatures; `_check_block_weight`,
  `_weight_squared`, `_dual_jet`, `_the_seed`); `TestTheWeightIsOfTheTypeOfZ` became `TestTheTwoWeights`; oracle
  helpers `weighted_residual_two` / `weighted_two` in `tests/oracle_sweeps/oracle.py`. Suite 1,890 passed. Commit
  `31e3d100` on `k1-wip` (I:174-238). Review r1 SIGN OFF.
- Part 2 (prose 11-26, two prose rounds; build 11-30 23:50 to 12-01 01:40): `jets._metric(r_X, block_X, full_X,
  gamma, xnp)` the one place the metric is formed; engine checkers `_data_space_arrays`, `_check_y`,
  `_check_full_weight`, `_check_block_weight` replace `_check_data_space`; a temporary "bridge" in
  `LeastSquaresOracle.query`. The tree was **red by design**: 172 nodes, recorded per subtest in
  `k1/part2_EXPECTED_RED.txt` (I:313-399). Build review: r1 stopped incomplete (context), r2 SIGN OFF.
- Part 3 (12-01): `jets` gains the four converters, three public metrics, `derivative_block_weight_to_taylor`,
  `prepare_probe_derivative_data`, `prepare_apply_derivative_data`; the old dual-jet pair and `_omega_squared` deleted;
  `check_data` exact on `y` (I:401-462). Build review three rounds; r2 found three untested cells (mutants P21, P25,
  P31 survived), r3 SIGN OFF (R:286-316).
- Part 4 (12-01, on `914ee32d`): the batch's fields become `block_weight` / `full_weight`; `_y_metric_y_terms`
  replaces four helpers; `jets.check_weight`, `uniform_fitting.pack_data`, `ut3_operations._pack_data_space` deleted;
  `pack_batch` gains three refusals; six re-exports in `t3toolbox/fitting.py`; `tests/_fits.py` rewritten. Suite green:
  1,908 passed, 90,809 subtests; 14 examples print the same as before K1 (I:464-693). Review r1 NOT YET (a false claim
  that 2026.5.0 refused packed old-form probe data; a `k!` mutant surviving), r2 SIGN OFF (R:381-397).
- Part 5 (12-01, on `ff31188e`): `jets.data_metric`, `blocks_to_weight`, `derivative_weight_to_taylor_weight`,
  `prepare_derivative_data` deleted; `typ.Any` count in touched headers 83 to 67. Suite 1,898 passed, 90,624 subtests
  (I:695-747). Review r1 NOT YET pending only the floor runs; the orchestrator ran them (decision 81) and squashed K1
  (decision 82).
- What K1's reviews caught that mattered: a dtype rule that would have turned float64 data into float32 under a float32
  block weight (R:119-122); the oracle's sums-only path never checking the block weight (R:305-306); a false
  historical claim (R:383-386).

**K2, `backend/packing.py` (2026-12-01).** New module (pasted from `k2/packing_draft.py`); `common.RaggedOrPacked`
(a `TypeVar`); `jets._check_against_z` moved to `packing`; `ut3_operations`' `pack_vectors` / `unpack_vectors`
replaced by a re-export; `sampling_variables.frame_stack_shape`; `affine_jet` refuses mixed forms; `_is_member`
accepts arrays, `numbers.Number`, `np.number`, `np.bool_` (I:749-807; R:500-582). Suite 1,939 passed. Design three
rounds (R2-1: the member test refused numpy scalars, which are the library's own `z` at `W = ()`); build review r1
SIGN OFF with two minors.

**K3, the ragged layer takes sequences only (2026-12-01 to 12-02).** An entries index is a tuple of integer arrays, one
per mode. Design two rounds; part T (tests converted on the unchanged library, commit `c63e7886`) reviewed SIGN OFF on
witness evidence (352,008 value hashes, 0 differ; R:729-746); a shim run found 222 nodes handing one array to the
ragged layer (I:908-926). Part A built as step scripts (`k3/steps/step2` ... `step7_tests`) by three builders and a
closer: packing readers (`_index_member`, `_require_index_members`, `check_index`, `pack_index`), the 18 faces'
`_require_layout` and `See Also`, `_require_ragged_sample` (decision 111), E5's words (decision 107), new
`tests/test_ragged_sequences.py` (19 tests, 905 subtests). Final suite 1,946 passed (I:928-1181). Texts reviewed in two
rounds, build r1 SIGN OFF.

**K4, the frontend takes one form per layer; `PackedVectors` (2026-12-02 to 12-03).** Design three rounds, note up to
revision 4 (F1 blocking: the translation refused old packed samples that 2026.5.0 ran, R:783-787). Part A: the
`PackedVectors` class, the frontend `LeastSquaresBatch` with `pack()` / `unpack()`, `prepare_batch(who)`,
`allclose` / `corewise_equal`; a floor fix `_rebuilt`. Review r1 NOT YET (the rebuild rule too broad; a check unpinned),
fixed as step A5. Part T: 15 step scripts, SIGN OFF. Part R: the translation's `_old_sample_ragged`,
`_require_index_array`, `_require_no_edge`; `_accept_packed`, `_check_sample`, `_as_index` deleted; "O5" (the ragged
layer given a `PackedVectors` names `.unpack()`); review r1 unfinished, r2 NOT YET on one missing test row, closed by
decisions 139 and 140. Final suite 1,991 passed, 92,293 subtests (I:1183-1396; R:781-965).

**K5, the uniform backend takes packed only (2026-12-03 to 12-04).** Design two rounds. Part T (20 steps); part S
(selection on entry and exit: `_masked`, masking before the dtype cast, `ut3_unscale_coordinates` selects, the single
operations in `sampling_steps`); part R (engine refusals E1 to E14 with the shared clause
`packing._packed_refusal_end`, `frame_padded_width`, the 19 twins, deletions in `ut3_operations`, annotations).
Each part SIGN OFF in round 1. Suite 2,034 passed, 95,202 subtests (I:1398-1503; R:967-1121).

**K6, the remaining helpers kind-first and ragged only (2026-12-04).** Six kind-switched helpers become thirteen;
`check_coordinate_scales`' exception type; `jets._require_same_count`; `t3_unscale_coordinates` refuses a uniform `x`;
the geometry member `aligned_padded_frame` always returns four. Design two rounds; parts A, T, R each SIGN OFF.
Suite at part R 2,047 passed, 95,856 subtests (I:1505-1581; R:1123-1222).

**K7, guards against junk in the padding (2026-12-05).** Revision 0 (a hostile-fixture plugin plus a
module-classifying meta-test) was withdrawn after the maintainer's objection (decision 177). The "lean design"
(confirmed, decision 178): A a junk-coverage registry test `tests/test_junk_coverage.py`; B the shared test helpers
hostile by default (`tests/_hostile.py`, junk seeded by the test); C the rule in
`docs/contributor/testing_strategy.md` (section "Junk in the padding"); D library: the local model's same-frame guard
reads the real slots and refuses other masks in every mode, reader refusals F1 to F6 (F6 in
`_require_ragged_engine_sample`), step D11 (decision 182). Design three rounds; D and ABC each SIGN OFF.
Suite 2,073 passed, 96,165 subtests; slow tier 85 passed. The arc then paused (decision 188) (I:1583-1677;
R:1224-1358).

## 3. The design as it stands, and what an agent needs to know

### 3.1 The design after K7 (as these notes state it)

- **One form per layer.** The ragged layer (and the ragged frontend) takes sequences only: per-mode data as a tuple or
  list of arrays; an entries index as one integer array per mode (Python `bool` refused at run time, though
  `numbers.Integral` includes it, I:973). The uniform backend takes packed arrays only; the uniform frontend takes a
  `PackedVectors`. A ragged face refuses a uniform object and names its twin in `See Also`. Refusal messages name the
  fix (`.unpack()`, `unpack_vectors`) through shared clauses `packing._packed_refusal_end` / `_ragged_refusal_end`
  (I:1366-1374, 1509-1510).
- **`backend/packing.py`** holds the packers, the checkers and the readers; only `packing` may name `check_*`
  functions in the backend (a test pins it, I:565-567, 1035).
- **Two weights.** `block_weight` (a `(kind, order)` table; a number for entries) and `full_weight` (shape of `z`).
  The metric is formed in one place, `jets._metric`; the dense reference is the declared exception (R:226-228). Its
  dtype is the lowest precision of `r` and every weight, each cast to it (I:244-246). `y` is exact on `W`.
- **Size 1** is legal on `W` and `C` only (KB §6); `einsum` broadcasts a size-1 labelled axis silently, which is why
  (R:623).
- **Selection, not multiplication.** After K5 the engine, the oracle's query and the unscaling ("the doors") select by
  their masks on entry and on exit, so junk is never read (decision 177's summary). Masking uses `where`, with a zero of
  the array's dtype, before any cast (I:581-582).
- **Kind-first, ragged-only helpers** (K6); the derivative-data helpers return the data itself at `order = ()`
  (an alias: copy before writing, I:575-576).
- **The same-frame guard of the local model** reads only the real slots; other core shapes, mode sizes or rank masks
  are refused structurally in safe mode, under `unsafe()` and under a trace; other values on real slots numerically,
  in safe mode only (checked in `t3toolbox/fitting.py:20-26`).
- **Pytree rebuilds:** a class's unflatten validates only when the rebuilt leaves are real; placeholder leaves (jax
  0.4.30's `object()`, jax 0.10's `PytreeLeaf`) are built unchecked via `_rebuilt` in `backend/common.py`
  (I:1302-1311, 1326-1327).

### 3.2 Traps in the uniform layer and the masks

- The uniform tangent faces mask twice (the engine's exit mask, then `_remasked_transpose_output`); the corewise faces
  once. A negative control must remove both (I:36-37).
- Masking is layered: removing one mask family in general position changes nothing; a control only bites at TT slack
  or with every mask removed (I:38-39). Finite junk cannot tell a product from a selection; non-finite junk can
  (R:1232-1233).
- Before K5 the engine packed a ragged probe `y` and weight *before* checking them, and cast before masking, so a
  finite float64 `1e200` in the padding became `inf` on a float32 frame (R:152-154; I:582).
- Two maskings of the same data differ in the sign of a zero: compare values, not bytes (KB §6).
- `UniformTuckerTensorTrain.data[3]` is the pair `(tucker_edge, tt_edge)`, masks already carrying `C` (I:1644).
- `np.shape` of a tuple holding the masks tuple crashes (I:1423); a uniform frame's store (`U`, `L`, `R`) or a point's
  `G` given as a tuple reached `_core_shapes`' uniform branch (R:1082-1084).
- `UT3Tangent.from_t3tangent`, `zeros` and `UniformTuckerTensorTrain.from_t3` are staticmethods: a wrapper must keep
  the descriptor kind (I:1604-1605).
- numpy fancy indexing broadcasts index members of two shapes and reads a bool array as a mask (I:838-839);
  `np.asarray((True, 0, 1))` promotes to integers, so a dtype check on the whole index cannot see a bool beside
  integers (R:721-723).
- The ragged engine's `np.shape` reads a list member as an array, so a list passes its checks and crashes later
  (G-4, I:1642-1643).
- `pack_vectors` packs a probe full weight only if its modes agree in everything but the edge (I:304-305).
- For apply and entries, a block table passed as `full_weight=` is legal and bitwise the block weight's metric: only an
  audit tells a wrong conversion from a right one (I:573-574).

### 3.3 Traps in jax and on the floor

- `np.shape(tuple_of_tracers)` fails under `jit` (numpy converts the tuple): read `W` off `index[0]` (I:823).
- A list member of an index inside a batch becomes a list of scalar tracers under `jit` (I:837).
- A refusal must not read a traced value; good reviews rerun every refusal inside `jax.jit` (R:1099-1101).
- `tests/test_dispatch.py` turns on `jax_enable_x64` at import; under xdist it leaks into other tests of the worker
  (I:35).
- jax 0.4.30's `vmap` rebuilds a pytree with `object()` leaves to read its structure; a validating unflatten refuses
  them (I:1302-1306). On that jax, `vmap` over a stacked `TuckerTensorTrain` also fails (decision 127).
- The program-size gate measures compiled instruction counts at `d = 3` and `5`, never 1 or 2; the traced count must
  recurse into sub-jaxprs; `W = 3` is a poor measuring point (KB §6; R:992-994).
- The local floor environment `tttt` is Python 3.9 / numpy 1.22 / jax 0.4.30; CI's floor leg is numpy 1.26 (KB §5).
  numpy 1.22 shows artefacts CI does not (21 uneven-list rows at K3, I:1180).

### 3.4 Traps in the test suite

- `tests/test_jets.py::TestCheckers::test_no_backend_module_calls_a_checker` (later
  `test_packing::TestTheModule::test_no_backend_module_but_packing_names_its_checkers`) forbids a backend call of a
  function named `check*` and a local named `check` (I:373-375, 565-567).
- The reference's independence is pinned: it must not import `packing` or `jets`, nor use `common.is_ndarray`
  (I:955-957, 1093-1094; R:72).
- unittest subtests print `SUBFAILED(...)`, not `FAILED`: a runner that reads `^FAILED` misses kills (R:773-774,
  1195).
- A `skipTest` inside a `subTest` skips the whole node on the floor's pytest (no subtests plugin): put a version-
  dependent row in its own node (I:1330-1332).
- Tests that label subtests by `file:line` (`test_contractions_interpreter`'s literal-site tests, `TestOracleSeam`)
  move with any edit above the site (I:1579-1580).
- Some tests draw from the global RNG unseeded (`test_same_frame_guard`): seed by node id when comparing runs
  (R:892-893).
- `subTest` labels are builtins (I:580). `LeastSquaresOracle.query` returns `(values, held)` (I:1673).
- A test that checks its own source for the word `backend` must not contain it (I:1350-1351).
- Scripted test conversions miss: a subclass constructed through a variable (`cls('probe', ())`), positional weights to
  helpers, `dc.replace(batch, weight=...)`, `**kwargs`, `getattr` by string. Run the changed files first (I:100-103,
  561-562).
- `python -m doctest` on several files stops at the first failing one (I:476-478).
- A docstring paragraph edit can swallow the blank line before a doctest: doctest passes, `-W` is silent, the rendering
  is wrong (R:57-58).

### 3.5 Traps in the gate, the docs build and the harness

- Times on this laptop: full `-v` suite at `-n 2` 26 to 40 min; `test_dispatch.py` alone ~20 min; module doctests
  1 min; pages 20 s; examples 9 min (the shared-factors example 5 min); Sphinx 12.5 to 15 min; slow tier 24 min;
  single-process whole suite 30 to 45 min (I:171-172, 583-585, 1569, 1600; R:451-452).
- The suite peaks near 10 GB at `-n 2` on a 13 GB machine: one heavy run at a time, never tests beside Sphinx
  (KB §5; I:787).
- Sphinx `-W` does not catch dangling `:py:` roles or `See Also` names (`docs/conf.py` has no `nitpicky`); a re-export
  is invisible to autoapi; a relative role can silently stop linking after a move: read the built HTML
  (R:530-535, 557-559, 687, 723-725).
- `autoapi_own_page_level = 'method'` (`docs/conf.py:48`): one page per function, no module docstring on it (R:675).
- A colon in a `TypeVar` docstring's first line is rendered by napoleon as a "Type" line (I:761).
- `docs/release_notes.md` includes `../CHANGELOG.md`: a docs build on a `git archive` copy needs it added; `run_gate.sh`
  finds its repository from its own path (copy it with `timed.py` into the copy); `git archive` changes
  `docs/make.bat`'s line endings (I:1576-1578, 1675-1677).
- Foreground commands are moved to the background after ~3 min: wait with `run_gate.sh wait LOGDIR 170` or
  `timeout 175 tail --pid=PID -f /dev/null`; never `pgrep -f` / `pkill -f` a pattern your own command line contains
  (it kills your shell); `setsid` forks, so `$!` is not the pytest PID (I:32, 167-168; R:308, 357).
- The harness refuses `rm -rf $S/$t`: write `"${S:?}/${t:?}"`; `git mv -k` stages a rename; `.gitignore` ignores every
  `build/` folder (step scripts went to `steps/`) and some logs (add with `-f`) (I:735, 805, 988, 1638-1639).
- `ast.get_source_segment` is quadratic on long files (I:71-72); `pytest --collect-only -q -q` prints no node ids
  (I:1656); `--tb=line` loses the line number in junit (I:1603); a lambda in a loop must bind loop values as defaults
  (I:1538, 1564); a `sed` that silently does not match makes a mutant measurement worthless (I:1640-1641).

### 3.6 Where things live

- Records: `dev/graded_messages/implementation/` (`K<n>_DESIGN_NOTE.md`, `_DESIGN_REVIEW_r<k>`, `_RESPONSE`,
  `_BUILD_NOTES`, `_HANDOVER`, `_REVIEW_r<k>`; decisions in `K_ARC_DECISIONS.md`, 222 entries); working files in
  `k<n>/` (`prose_edits.md`, `steps/remake.sh`, `reviewer_tools/`, `records/`, gzipped `-v` logs).
- Remaking a tree: `git archive <commit> t3toolbox tests examples docs pyproject.toml README.md | tar -x -C DIR`, then
  the slice's step scripts in `remake.sh`'s order (I:1188-1189, 1545-1546, 1661-1662).
- Value baselines worth reusing: `k4/reviewer_tools/r2_pins_v265.npz` (2026.5.0's 35 old-form fits, R:806-808);
  `k5/reviewer_tools/k5_values.py` (550 arrays) and `k5_junk_matrix.py` (1,857 junk rows, R:979-987);
  `k5/gate_program_size.py --jaxpr`; `k6/reviewer_tools/k6_today.py`; the released-rows scripts
  (`k3`/`k4`/`k5/released_rows.py`, run on `git archive v2026.5.0`).
- New permanent tests of the arc: `tests/test_packing.py` (K2), `tests/test_ragged_sequences.py` (K3),
  `tests/test_packed_frontend.py` (K4), `tests/test_junk_coverage.py` and `tests/_hostile.py` (K7).

## 4. Decisions

The carry-overs record few design decisions of their own; mostly they hand on **rules**. Table A lists the process
rules an agent inherits from them; Table B the design rules; Table C the design decisions mentioned in passing. "KB"
rules were written by the orchestrator in `K_BRIEF.md`; that brief itself opens with the maintainer's instruction to
"use judgement and first principles thinking rather than blindly following rules" (KB §1, 2026-11-25) and "Know the
reason of a rule before applying it" (KB §3).

**Table A: process rules**

| source | rule | who | how firm | purpose and limit | still in force? |
|---|---|---|---|---|---|
| I:155-160, 559-560; decision 33 | Never re-flow a docstring paragraph to change a sentence; split only the changed line; never let a script re-wrap lines it did not create | **unclear**: the carry-over calls it "the maintainer's rule, repeated by the orchestrator"; decision 33 records it as the orchestrator's, "found by Claude reading the library diff" | firm in practice | Purpose: the diff shows the change. Limit stated: a re-wrap where an inserted sentence forces it | Yes. **REVISIT**: attribution conflict; it grew helpers `refill`, `para_sub`, `wrap(keep_literals)` and "decision 126's rule" (I:994-1001, 1062-1066, 1349) |
| R:354-355; I:163-166, 561-562 | Site lists are made by an `ast` scan with an explicit keep-table, rerun at the end; never by hand | agent (reviewer 8's lesson) | not recorded | Purpose: every hand list missed sites. Limit: none | Yes. **REVISIT**: no limit; every slice and most reviewers wrote their own scan (`k0_inventory`, `k1_sites`, `part4_sites`, `part5_sites`, `k2`..`k6_sites`, `r9_sites_scan`, `k3_scan`, `k4_scan`, `k5_scan`, `k6_scan`, `k7_scan`) |
| KB §5; I:547-553 | Expected-red lists are recorded by a run, never predicted; every red node classified with cause and route | orchestrator | firm | Purpose: a prediction was wrong (I:375-377). Limit: none | Yes |
| KB §5; I:549-553 | Per-node tally of every `-v` suite against the previous log; every node that appears, disappears or changes subtest count named | orchestrator | firm | Purpose: a slice that changes which tests exist. Limit: none | Yes. **REVISIT**: cost; each part's suite was run by implementer, reviewer, often a closer (26-40 min each) |
| KB §4; R:42-43, 59 | Mutants of every new check, killed by the part's own tests; reviewers add their own sets | orchestrator (KB lists "mutation passes"); the scale is agents' | not recorded | Purpose: "untested branches of a structural check show up only by mutation" (R:59). Limit: none | Yes. **REVISIT**: grew from 7 mutants (K1 part 0) to 53 builder + 55 reviewer mutants (K5 part R, I:1502; R:1106-1109) |
| R:604, 636-640, 888-894, 1014-1019, 1055-1061, 1173-1176 | Per-node value witnesses on the before and after trees to prove a conversion weakened no test | reviewers (agents); K3 review r2: "passes on both libraries is not the claim; the counts, the audit and the reviewer's mutants are" (I:890-891) | not recorded | Purpose stated (part T conversions). Limit: none | Yes. **REVISIT**: rewritten by each reviewer (nine witness plugins), each ~2x slower suite |
| I:16-17, 130-138; R:401-411 | Batteries: old vs new values, bitwise, on a `git archive` of the base | design notes (agents) | firm in practice | Purpose: nothing moved | **REVISIT**: contradicts KB §5 ("bitwise identity given low weight"); the notes make bitwise the bar ("must still PASS bitwise", R:411) |
| I:139-147, 176-182; R:352 | K1's weights audit (c): every new `full_weight=` keyword needs a reason line in a TSV (159 lines at part 4) | K1 design note §7.4 (agent) | firm for K1 | Purpose: a wrong conversion is bitwise-invisible for apply/entries. Limit: K1 | Ended with K1. **REVISIT**: heavy; it spawned an agent rule "no helper lambdas in construction lines" whose only purpose is the audit tool (I:165-166) |
| R:13-14; I:75-76 | Prose first: a part is built only after its public texts are written in full and reviewed; texts are pasted, never retyped | orchestrator ("the orchestrator's rule") | firm | Purpose: not stated in these notes | Yes through K7. **REVISIT**: cost (a prose round per part; generator scripts; the prose kept equal to the built tree, I:1279-1285, 1517) |
| I:988-1002, 1109, 1245-1253; decision 126 | Build as step scripts on a scratch copy (`remake.sh`), each replacement asserted once; a "closer" applies them; tree checked identical to the remake | emerged from K3's builder; ruled by the orchestrator (decision 126) | firm from K3 | Purpose: agents run out of context; the machine is shared. Limit: none | Yes K3-K7. **REVISIT**: forced complexity (chains of 9 steps, "do not rerun" scripts, base commits to track) |
| KB §5; I:584-585 | One heavy run at a time; tests by one agent at a time; never Sphinx beside tests; nothing left running at the end of a turn | orchestrator | firm | Purpose and limit stated (13 GB machine) | Yes |
| decision 57; R:357; I:553-555 | The gate's pages step runs each page on its own | orchestrator, on the 6th implementer's finding | firm | Purpose stated | Yes |
| KB "Other sessions"; I:1675-1677 | Docs steps run on a `git archive` copy, never the working tree | Nick ("the maintainer's relay", 2026-12-04) | firm | Purpose: other sessions' draft pages | Yes while those sessions run |
| R:350-351, 451-452, 972-974 | Reviewers start their long runs first, detached | agent lessons (reviewers 8, 9, K5's) | not recorded | Purpose: a reviewer ran out of context at the end | Yes |
| R:446; R:383-386 | Check a historical claim at its source (`git archive v2026.5.0`) | agent (reviewer 9) | not recorded | Purpose: a false claim reached a handover | Yes (released-rows tools K3-K5) |
| R:540-541 | Run a new checker on the library's own outputs, scalars and 0-d values | agent (K2 reviewer) | not recorded | Purpose: R2-1 sat at `W = ()` | — |
| KB §5; I:169-170, 704, 734 | Each handover lists the `typ.Any`s left in the signatures it touched, with reasons | Nick, his own words (2026-11-25): "sometimes typ.Any may be unavoidable, but often it signals a sub-optimal design" | firm | Purpose stated; limit stated (do not hunt others; the reference exempt; the audit itself moved to the matcher arc, 2026-12-03) | Yes |
| KB §5; R:482; decision 81 | Floor runs on `tttt` in handovers and reviews | the carry-overs (agents); KB says the floor is CI's and `tttt` only reproduces a CI failure | not recorded | — | **REVISIT**: contradicts KB §5; K1 part 5's sign-off waited on it; `tttt` is not CI's floor (numpy 1.22 vs 1.26) |
| I:208-210; KB §6 | A test's expected values come from loops over dense arrays, never the reference or the engine | orchestrator ("four points") | firm | Purpose: no test compares a function with itself | Yes |
| R:49-50 | Check a `-v` log's validity: files edited during the run invalidate it | agent (reviewer 3) | not recorded | Purpose stated | — |
| I:977-978 | Ask the orchestrator before any run longer than one test file | agent, after the permission system refused a run | not recorded | Purpose: machine contention | unclear |
| KB §5; I:1639 | Agents never stage or commit | orchestrator (BRIEF) | firm | stated | Yes |

**Table B: design rules**

| source | rule | who | how firm | purpose and limit | still in force? |
|---|---|---|---|---|---|
| KB §6; I:568-572 | A size of 1 only on `W` and `C`; `y` exact on `W`; a full weight with a structural axis of 1 refused | the plan §2.2 (signed off by Nick and its critic, KB §2) | firm | Purpose: silent broadcasting (R:623). Limit stated | Yes |
| KB §6; I:581-582 | Masking by selection (`where`, the dtype's zero), never boolean indexing; mask before casting | orchestrator (KB trap) | firm | Purpose stated (numpy 2 promotion; `1e200` to `inf`) | Yes |
| KB §6; R:1231-1233; decisions 177-178 | Junk (finite; `inf`/`nan` from K5) in every padding of every packed test operand; K7: registry + hostile helpers | orchestrator; the lean design confirmed by Nick | firm | Purpose stated; limit stated by Nick (a "small goal") | Yes. **REVISIT**: the rev-0 plugin, which Nick called "an overly complicated solution", was narrowly avoided |
| KB §5; I:753, 803, 1463-1466 | Annotate precisely: `RaggedOrPacked` where the form passed is the form returned, the written union where only read; no alias for a plain union | Nick, his own words (2026-12-01): "we can spell out the exact type in the function signature" | firm | Purpose stated | Yes |
| KB §5; I:1001-1002, 1565-1567 | Signature columns aligned; new lines within 120 columns, old long lines left alone (`_edit.py` refuses) | CLAUDE.md (Nick) for the style; the 120-column enforcement is the agents' tools | firm | Purpose: comments are the contract | Yes; friction: prose drafted at one indent breaks 120 when pasted (I:1255-1257) |
| I:565-567, 1035 | Only `packing` names `check_*` functions in the backend | **unclear** (a test predating the arc, extended in K2/K3) | firm (pinned) | Purpose: not stated in these notes | Yes. **REVISIT**: no stated purpose; forced a variable rename (I:373-375) and private readers |
| R:72; I:955-957, 1093-1094 | The dense reference stays independent: forms `ω²` itself, imports neither `jets` nor `packing`, no `common.is_ndarray` | agent (reviewer 2), pinned by a test | firm | Purpose: an oracle that shares no code with the engine | Yes |
| I:937-939, 1105; R:1099-1101 | Every refusal's exact words in prose §0; tests match the words before the first `;`; messages name the fix via shared clauses | design notes (agents); rulings 107, 110 | firm | Purpose: the user is told the fix. Limit: none | Yes. **REVISIT**: cost (reviewers re-test 150 to 295 rows whole, the fix run, under `jit`) |
| I:446 (P3-3); I:1029 | A wrong container is a `TypeError`; counts and shapes a `ValueError` | agent (P3-3), accepted | firm | — | Yes |
| I:850; R:593-594 (decision 98) | Slices that convert tests build part T first on the unchanged library | the builder's proposal, ruled by the orchestrator | firm | Purpose: a lost kill is then the conversion's (R:606) | Yes. **REVISIT**: it is what required shims, witnesses and remake chains |
| R:1262-1263 | A mask mismatch is structural: refused in safe, unsafe and `jit` | K7 reviewer, from CLAUDE.md's principle | firm | stated | Yes |
| KB §6; R:992-994 | Program-size gate at `d = 3, 5`; the traced count recurses into sub-jaxprs | orchestrator / agents | firm | Purpose: per-mode loops growing with `d` | Yes |

**Table C: design decisions recorded in passing**

| source | decision | who | how firm | purpose and limit | still in force? |
|---|---|---|---|---|---|
| R:1129-1131 | The geometry member `aligned_padded_frame` always returns four, withdrawing a promise released in 2026.5.0 | K6's design (agent); "to be listed for P19 and confirmed by the orchestrator" | not recorded | — | Built (K6). **REVISIT** (d): a released-API break decided below the maintainer |
| I:1057-1059 (decision 106); R:721-724 | The uniform index check (R1u) reads the dtype of the index as one array, so a sequence mixing bools and integers passes, as in 2026.5.0 | orchestrator | tentative ("for K4/K5 and P19") | — | Unknown after K5. **REVISIT** (c): the docstring first claimed more than the check did |
| I:1207-1208, 1220-1222 (decision 117) | `PackedVectors` carries `d`, `N`; `allclose` raises on other mode sizes; `corewise_equal` | Nick, his own words (2026-12-02, 09:30 CT): "Yes" to O1 and O2 (decision 117) | firm | — | Yes |
| I:1209-1211, 1220-1221 (decision 120) | O3: the uniform entries refusal names `packing.pack_index` (option a). O9: the frontend batch gains a public `unpack()`, though the implementer recommended no | O3: Nick, "Backend packing function". O9: Nick, "I lean towards adding a public unpack. But I could be convinced otherwise"; the orchestrator then argued for it | O3 firm; O9 **tentative** | — | Built. **REVISIT**: O9 was a tentative lean, built as a decision |
| I:1046 (decision 126) | `prepare_batch` and `_setup` take a required `who` | orchestrator | firm | `prepare_batch` was never released | Yes |
| I:1161 (decision 111) | `_require_ragged_sample`: one entry rule for the engine and the oracle's own sums | orchestrator, on a reviewer's finding (R:743) | firm | Purpose: the sums-only path bypassed the engine | Yes |
| I:1110-1115 (decision 107) | E5's words per variable kind ("one per mode", "one per core", "one per bond (the two ends included)") | orchestrator, on a builder's recommendation | firm | — | Yes |
| I:663-664; R:377-378 | P4-5: an old-form packed probe dataset on a uniform start runs (bitwise the ragged run), as in 2026.5.0 | agents, ruled | firm | Purpose: keep released behaviour | Yes |
| R:837-838 | K4 pins no adam-on-manifold number; the warning says ill-advised (decisions 123, 125) | orchestrator | firm | Purpose: adam differs from 2026.5.0 by ~6.7e-4 on the base too | Yes |
| I:1646-1656 (decisions 178, 180) | K7: no PRECONDITION bucket; junk seeded by the test (`_hostile.rng`); `TestTheTwinsWithJunk` kept | orchestrator and reviewer, within the design Nick confirmed | firm | — | Yes |
| I:1306-1311 (decision 127) | Unflattens validate real leaves only (`_rebuilt`) | orchestrator | firm | Purpose: jax 0.4.30 `vmap` | Yes |

Routine material not given rows: K1's per-part prose findings (line re-fills, `Rule` table rows, comment columns),
K3/K4/K5 message wording rows (prose §0 tables), and the many "steps A1..R8" layout choices.

## 5. Open items

Grouped by destination. "Checked" = looked at in the tree on 2026-12-05.

**P17**

1. `sum_over_probes` in `tests/_derivative_data.py` and its callers, by name (R:68; still at `:79`, checked).
2. `chunk_size` in the translation (`t3toolbox/optimizers.py`; R:68; still at `:160-170`, checked).
3. `tests/oracle_sweeps/oracle.py:146`'s "stay for the sweeps until the old kinds go" (R:69; present, checked).

**P19 (documentation and release notes)**

4. Pages whose prose names deleted code (K0 note §2.2): `docs/contributor/signature_style.md:55` and
   `docs/reading_signatures.md:11` still quote `compute_mu`, which no longer exists in the library (R:70; reviewer 2's
   first version; checked).
5. `tests/backend/test_uniform_curvature.py`'s docstring names `uniform_least_squares_problem` (`:25`, `:841`, `:858`),
   which no longer exists (R:70-71; checked).
6. **New names into `docs/api_reference.rst`** (`packing`, `PackedVectors`, `RaggedOrPacked` are absent; checked). In
   reviewer 2's first carry-over (`git show 3a480e7c`), **dropped from the current file's "carried" list**.
7. Release-note rows from K3: `x.entries((True, 0, 1))` ran in 2026.5.0 (read as 1) and is refused after K3; the old
   call form with a nested-list entries sample failed in 2026.5.0 (`AttributeError`) (I:905-906).
8. Release notes: the `xcat` line worded as a fix (K2 review r1, R:579-580).
9. `docs/fitting_and_optimization.md:125` (K3 part A review, minor 6; R:770).
10. `aligned_padded_frame` always returning four withdraws a released promise: to be listed (R:1129-1131).
11. The bool-beside-integers index (`(True, 0, 1)`) still read as 1 on the uniform layer after K3 (R:721-724;
    I:1057-1059), "for K4/K5 and P19". Whether K4/K5 closed it: unknown.
12. Pointers to longer "left to later slices" lists I did not open: `K1_part5_PLAN.md` ("the final list for the later
    slices", I:699-700), `k1/REVIEWER10_PLAN.md` (R:463-464), `K4_partR_HANDOVER.md` (`__LATER__`, `__P19__`, I:1385),
    `LOG.md` "Carried" (R:1229).

**The matcher arc (the `typ.Any` audit)**

13. The `typ.Any` lists of every handover are the audit's starting point (KB §5; `any_table` 83 at `ff31188e`, 67 after
    K1, I:704, 734).
14. Annotations that leave out numbers: the public apply/entries checkers annotate `y` and `full_weight` as `NDArray`
    though they take numbers (K2, R:578-579); K5 part R's annotations of `y` / the full weight likewise (R:1115-1116);
    `np.bool_` accepted by the member test but outside the core's annotation (R:573-574). Status unknown; destination is
    my inference.

**Unscheduled, or status unknown**

15. `docs/entries_apply_probe.md` §4's table (`:295-297`) gives the transposes' old argument orders
    (`entries_transpose(c, index, frame, …)`; the code is `(frame, index, c)`) (I:1137-1138; still there, checked).
16. On jax 0.4.30, `jax.vmap` over a stacked `TuckerTensorTrain` fails (`'object' object has no attribute 'shape'`);
    found outside the arc "for the maintainer" (decision 127; the `PackedVectors` case was fixed, I:1302-1311).
17. K4's item C5 (K4_partR_BUILD_NOTES §4): the ragged apply/entries `c` given a `PackedVectors` gives the engine's
    unhelpful words; the old call form's entries index as a `PackedVectors` says "not iterable"; the backend batch's
    `_W` and `jets`' probe-data refusals given a `PackedVectors`. "Left to K5/K6" (I:1372-1374); K6 took the "raw half"
    of the probe and apply helpers (R:1128-1129). The rest: unknown.
18. K5's open point O1, "with the maintainer, design with `frame_padded_width`" (I:1404). Answer not in my files.
19. K6's design question: whether the backend's count of `scales` is checked ("a pinned test says it is not",
    R:1132-1134). Outcome not in my files.
20. K7: G-2, the corewise `retract` the only accepted call that DIFFERS in the guard matrix (R:1316; `k7/downstream_probe.py`);
    G-4, a list member passing the ragged engine's checks and crashing later (I:1642-1643). Status unknown.
21. What the lean junk design leaves unguarded, by design (decision 177): a new public uniform function with no junk
    case; code outside the doors reading caller-padded data; frontend methods, local models and optimizers see no junk
    in any test; 836 of 1,090 builder calls in tests are inline, out of reach of the hostile helpers (R:1229-1230).
22. K7's registry self-mutants `self`, `masks`, `leavestan`, `wrongcall` pass the registry's own self-checks (backed by
    other checks, R:1347-1350); K7 part D observation o1: the guard masks before the `is` fast path, 0.07 ms (R:1325).
23. Sphinx `-W` misses dangling roles (`nitpicky` off); docs checks compare base HTML with built HTML by script
    (R:687, 723-725). Turning `nitpicky` on was never scheduled.
24. The local floor env `tttt` (numpy 1.22) differs from CI's floor (numpy 1.26); K3 part A review findings 1 and 2 "for
    the orchestrator" (the numpy 1.22 rows of the refusal table; a page line about how numpy reads a list) (R:767-768;
    I:1180). Resolution not in my files.
25. adam on the manifold differs from 2026.5.0 by about 5e-4 to 6.7e-4 after 2 to 4 steps, on the base too: explained
    (decision 123, `ADAM_MANIFOLD_INVESTIGATION.md`), not fixed (R:813-814, 837-838). A caveat.
26. The tests' "scan floor" assertions (`test_contractions_interpreter`: vocabulary > 60, call sites > 90, subscript
    literals > 100, jet literals >= 29, sharding cases > 150, backend modules > 30) to be re-measured at K5 (R:63-67);
    K0's third floor "waits for the orchestrator's confirmation" (I:58). Unknown.
27. K1 part 5 handover §8: the positional-binding extension of `k1/diff_audit.py` and the whole-K1 weights audit
    (I:742-746). The whole-K1 kind/order audit was read (decision 82); the extension: unknown, probably moot.
28. K5 part S review: three test gaps (unequal padded `rL`/`rR`; the uniform one-hot's dtype; the closer's C-2/C-3
    repairs unpinned) (R:1070-1071). K5's part R closer took "part S's handover items" (I:1493-1495); whether these
    three: unknown.
29. K5 part R review minors: two comment columns in `optimizers.py`; decision 156's test could assert "not the
    library's"; mutant gaps C8, D7, F2 (R:1115-1118). E7/E8/E9 reappear in K7's prose (R:1284, 1312), so probably taken
    there; the rest unknown.
30. K6 design review n2: three test texts state the old arity (`test_padded_start.py:43`, `:639`;
    `test_dispatch.py:3494`, `:3517`) (R:1148-1149). Unknown.
31. `jets.py:1814` is 121 columns (pre-existing, I:790-791). Trivial; unknown.

**Standing caveats a later slice must respect**

32. The dense reference accepts a probe full weight whose modes disagree in their size-1 `W` pattern; the engine refuses
    it; test it as a refusal on its own (I:236-238; R:111-112).
33. The dense reference must stay independent (item in Table B; pinned).
34. The reviewers' "nothing moved" baselines (part T and S witness records `R1`, `R2`, `R3`) live in the scratchpad and
    may be gone; the kept ones are under `k<n>/reviewer_tools/records_*` and the gzipped logs.

**Probably resolved (listed because the notes leave them open):** K4 owed the uniform examples of the entries passage
(decision 109; K4's prose §5 wrote it); `jax.jit(lambda u, i: u.entries(i))(ux, list_index)` failing in `_as_index`
("K4's", I:979; `_as_index` deleted in K4); `_NoDrawBatch` to become its own type in part R (I:1259-1261);
K7 part D's m1 (the docstrings of `fitting.py` now say structural in every mode; checked); K1 part 5's floor runs
(decision 81); K4 part R's owed slow tier, floor and test row (decisions 139, 140); the uniform store given as a tuple
(R:1082-1084; K7's `store_refusals.py`, R:1288).

## 6. Story material

- **Growth.** The implementer file was 42 lines at its first commit (`3a480e7c`, 11-25 18:13), 757 on 12-01, 1,241 on
  12-02, 1,538 on 12-04, 1,677 on 12-05: 29 commits, 48 sections. The reviewer file: 73, 574, 832, 1,165, 1,358;
  24 commits, 35 sections. Sections were only appended; "where it stands" paragraphs were never retired once a
  handover superseded them. The one rewrite (reviewer 3 replacing reviewer 2's head, 11-25) compressed reviewer 2's
  P19 list and lost its `api_reference.rst` item (open item 6).
- **Agents.** By section headings: about 40 implementer agents (K0 1, K1 10, K2 2, K3 8, K4 7, K5 5, K6 3, K7 3) and
  about 33 reviewers (K0-K1 reviewers 2 to 10, K2 2, K3 5, K4 6, K5 4, K6 3, K7 4). "An agent lasted about one part
  after its orientation" (decision 83). Reviewers report context at "about three quarters" after orientation and one
  round (R:134, 283, 543, 727) and "about 90%" at a sign-off (R:628, 850, 880, 1007). To finish a mechanical floor run,
  the orchestrator ran it itself, since "an eleventh reviewer would have needed an orientation to press the same
  button" (decision 81).
- **Time.** K1 alone took 11-25 to 12-01 (with a pause 11-26 to 11-30); thereafter about one slice a day. A full `-v`
  suite took 26 to 40 minutes and each part ran it several times (implementer, reviewer, closer).
- **Turning points.** K1 part 2 left the suite red by design for two parts (172 nodes), which made "expected red,
  recorded by a run" a standing practice. K3 put tests first (part T) and needed witnesses and shims to prove the
  conversions. K3 part A's builder ran out before applying its work, so builds became step scripts on scratch copies
  applied by "closers" (decision 126). K4's design review caught a blocking break of released behaviour (F1). K7's
  revision 0 plugin was withdrawn by the maintainer.
- **The maintainer's words in these two files:** none quoted directly. Quotes that frame them, from neighbouring
  files: 2026-11-25, "use judgement and first principles thinking rather than blindly following rules" (KB §1);
  2026-12-05, "This feels like an overly complicated solution which arises when trying too hard to satisfy
  mis-specified constraints ... Automatically preventing drift in the uniform layer padding is a small goal in the
  grand scheme of the library, but the proposed solution involves a complete restructuring of the way testing is
  done" (decision 177). The orchestrator's answer there: "I let a proxy become the goal".
- **Lessons agents recorded about the process.** "The value of the review is in reading what [the audits] list, and in
  the independent scans, not in rerunning them" (R:54-55), yet later reviewers re-ran and rebuilt everything with
  their own tools. "Start the long runs first" (R:350, 451, 972). "Lists are scans" (R:354). "Check a historical claim
  at its source" (R:446). "A mutant that survives because every case sits where a factor is 1 is a gap in the tests,
  not an equivalent mutant" (R:447-448). "A grep for an old path misses a relative role; read the built HTML" (R:559).
  "Never let a script re-wrap lines it did not create" (I:155). Most recorded lessons are about tools and the machine,
  not about the library's design.

## 7. Doubts

- **Who made the no-re-flow rule.** I:158-159 says the maintainer's, repeated by the orchestrator; decision 33 says it
  was found by Claude reading a diff. I found no maintainer quote for it.
- **Bitwise versus rounding.** KB §5 gives bitwise identity "low weight"; the carry-overs and batteries make bitwise
  the bar.
- **The floor.** KB §5 makes the floor CI's job and `tttt` a reproduction tool; the notes run `tttt` in every review,
  and `tttt`'s numpy 1.22 is older than CI's 1.26, so its artefacts are not CI's.
- **Stale state.** Every "where it stands", "running", "next" paragraph in both files is superseded by later handovers
  and commits; nothing marks which. The reviewer file's "Context" section (R:278-284) mixes reviewers 6 and 3 out of
  order.
- **Scratch dependencies.** Many tools and baselines are named by relative `scratchpad/...` paths; the actual root is
  the session folder in KB §5, likely cleared.
- **Times overlap.** The fourth implementer works until 02:35 CT on 12-01 (I:391-399) while the fifth starts at 02:10
  (I:401).
- **`data_metric`.** K1 part 5 deletes `jets.data_metric` while the batch keeps a method of the same name (I:709-710);
  a reader of R:432 could think the method went.
- **Could not determine:** whether K5's O1 was answered by the maintainer; the outcome of items 11, 17, 19, 20, 24,
  26, 28-31. (Decisions 117 and 120 were checked: the maintainer's own words, the second only a lean.)
