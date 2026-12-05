# K7 reviewer's prenotes: my own first look, before the design note

Reviewer (Claude), 2026-12-04 23:40 to 2026-12-05, on `graded-messages` at `126b2b90` (the library is K6's
`e2dbba9b`; the tree clean but for the maintainer's untracked files and the other sessions' `dev/validator/`,
`dev/howdoi/`, `docs/howdoi/`, `examples/howdoi/`). Written before `K7_DESIGN_NOTE.md` exists; I have opened nothing
of the implementer's in `k7/`. Every `file:line` is at `126b2b90`. Nothing in the repository changed but this file,
`k7/reviewer_tools/` and a section of `K_REVIEWER_CARRYOVER.md`. Scratch: `scratchpad/k7_reviewer/` (`base/` =
`git archive HEAD t3toolbox tests`; `out/` the run records; `scripts/`).

**Read.** `K_BRIEF.md`; `BRIEF.md` (rules, the reviewer); `CLAUDE.md`; `PACKING_PLAN.md` whole (closely §1.3, §3.2,
§7 K5 and K7, §9's P19 line, §10); `PACKING_INVESTIGATION.md` §10.9 (O6, the erosion concern, the four guards, the
prototype's run and its false positive, the three kinds of public function); `PACKING_REFACTOR.md` §1;
`PACKING_PLAN_NOTES.md` §1a (G2's reach, and "the meta-test enumerates that surface, not every uniform `__all__`");
`packing_audit/junk_in_plugin.py`; `docs/contributor/testing_strategy.md`; `LOG.md` from "K0 complete" to "K7
started"; `K_ARC_DECISIONS.md` 141 to 174; `K_REVIEWER_CARRYOVER.md` (the K5 and K6 sections);
`k6/REVIEWER_PRENOTES.md` (the form).

**Traced** (read, then run):
- A uniform probe from the frontend to its arrays: `UniformTuckerTensorTrain.probe(ww: PackedVectors)`
  (`uniform_tucker_tensor_train.py:836`: type, `mode_sizes`, `N` compared, `.array` passed) -> `ut3_sampling.ut3_probe`
  (`ut3_sampling.py:73`: `_require_layout`, one engine call) -> `sampling_variables` (`sampling_variables.py:1984`:
  `_closure_facts`, `_require_uniform_engine_arguments`, `_families`, `_read_setting`, `_check_stacks`,
  `_check_data_space`, then **step 4's selection of every floating input by `_masked`** (`:2258-2266`, `where(mask,
  x, 0)`, `:1565`), the held variables by `_mask_variable`, the cast, the rows, and **step 8's exit selection of every
  output, the `'w'` echo included** (`:2286-2289`)) -> re-wrapped as a `PackedVectors` with the point's `shape`.
- The other mask-holders that read packed data themselves, outside the engine: the oracle's
  `_y_metric_y_terms` (`backend/fitting.py:420`, `_selected` `:514`, by the frame's mode sizes);
  `ut3_unscale_coordinates` (`data_preparation.py`, `_selected`); the frontend batch's `data_metric`
  (`t3toolbox/fitting.py:449-458`, selects with its mode sizes); `PackedVectors.allclose` (selects). Everything else
  downstream hands packed data to one of these, or carries it (`take`, the batch constructors, `PackedVectors`).
- One test's fixture to the library: `TestTheTwinsWithJunk` (`tests/test_sampling_typed.py:537`): `from_t3` (canonical)
  -> `self.hostile` (`:560`: `pad = a == 0`, the padding read by value) -> each of the 19 twins -> compared with the
  ragged twin, the real region read off the ragged reference's shapes (`:640-647`). And `UniformCase`
  (`tests/test_sampling_uniform.py:101`): builds every supercore from ragged cores with junk in every slot they do not
  fill (hostile by default since K5, `junk='finite'`).
- `TuckerTensorTrain` methods read for the style (the brief's required reading): `probe`, `entries`,
  `unscale_coordinates`, and their uniform twins above.

## 1. What K7 is, in my reading

### 1.1 The concern, and what each guard can catch

The maintainer's concern (`PACKING_INVESTIGATION.md` §10.9): "Over time, new code may start taking for granted that
the padded regions are zero, because in all of their examples the arrays are fed in from library functions which make
this guarantee." The test of a guard is: **a new piece of code that assumes zero padding fails a test without anyone
having written a hostile test for it.** New code comes in two shapes, and the two guards answer different ones:

| new code | hostile fixtures by default | the coverage meta-test |
|---|---|---|
| a change on an existing path (the engine's entry drops a selection for one input; a new engine input not added to `_UNIFORM_MASKS`; the oracle's sums reworked; a frontend method that does arithmetic on `.array` before the engine; a selection replaced by a product) | **yes**, wherever a test runs the path, if that test's inputs came from a fixture: no one writes anything | only the one registered call of that function, one configuration |
| a new public function | only if its author's tests build their inputs with the fixtures | **yes**, if its module is enumerated: it fails until a case is registered |
| a new public function in a **new module** | as above | **no**, if the enumeration is a fixed list of modules |
| a product mask where a selection was (`0 * x`) | **no with finite junk** (`0 * 1e3 = 0`, the values equal); yes with `inf` / `nan` | the same: only with non-finite junk |

So **both are needed**, and each has a hole the design must close: the fixtures' hole is *which builds are hostile*
(§2: most uniform objects in the tests are not built by a helper), the meta-test's is *what it enumerates* (a fixed
list misses a new module) and *whether a registered case can pass vacuously* (§3).

### 1.2 "Hostile by default" has to mean the builds a test does not think about

My scan (`k7_scan.py`, below) finds **1,090 calls of a library builder of uniform objects or packed data in the
tests: 254 inside 142 helpers (37 files), 836 written inline in test bodies** (287 `from_t3`, 121 `.pack()`, 103
`pack_vectors`, 54 `UT3Tangent(...)`, 38 `pack_batch`, 38 `ut3_orthogonal_representations`, ...). There is no central
fixture: **16 files each define their own garbage helper** (`_corrupt` five times, `corrupt`, `junked`,
`packed_with_garbage`, `with_garbage`, `_dirty_*`, `hostile`, `junk_like`; constants `GARBAGE` 1e3, `_GARBAGE` 1e6,
`JUNK` 1e3), every one opt-in. So "the test helpers ... put garbage in the padding" read literally (edit the 142
helpers) leaves three quarters of the build *sites* clean (by volume much less: §4, the helpers-only run), and every
new test written with `UniformTuckerTensorTrain.from_t3(x)` inline clean: exactly the erosion the concern describes. The two ways I see to make it a default:

- **(A) a conftest-level boundary**: the library's *builders* (not its operations) return junk padding **when called
  from test code** (the caller's frame is under `tests/`), canonical to the library itself. This is my tool
  `k7_hostile.py`. It is not the investigation's rejected mode ("the library's own outputs carry junk": that broke the
  library's canonical-out chains); the library's own calls are untouched. It needs an opt-out for the tests of the
  builders' canonical output (the plan's words fit it exactly), a guard against tracers, and a private random stream.
- **(B) one fixture module** (`tests/_hostile.py` or the like) that every helper and test is converted to, with a
  rule (and a scan test) that no test builds a uniform object or packed data except through it. 1,090 sites.

The plan says "test helpers", which reads like (B) without the scan; the measurement of §4 is what (A) costs. Either
is a design decision the note must make explicitly, with the count of builds it reaches.

### 1.3 The public surface, by my own enumeration, and whether a hostile case exists today

"Sampling and what is downstream of it" (`PACKING_PLAN_NOTES.md` §1a). The plan's list is the backend's
mask-holders. The surface I count, with today's hostile coverage (read in the tests, and measured by exposure in §4):

| entry | kind | hostile case today |
|---|---|---|
| `ut3_sampling.__all__` (13) and `utv_sampling.__all__` (6) | mask-holders (one engine call each) | **yes, enumerated**: `TestTheTwinsWithJunk` asserts its rows are exactly `sorted(ut3s.__all__ + utvs.__all__)` (`test_sampling_typed.py:620`) with `inf`/`-inf`/`nan` in every padding of the point, frame, variations, directions, sample and probe `c`, against ragged, the padding exactly zero (K5's `R8_item5`) |
| `sampling_variables` (the engine) | mask-holder | yes, not by one call: `test_sampling_uniform.py`'s covering design with finite and with hostile junk, `TestJunkIsNeverRead` (each input alone, all at once), `TestHeld` (hostile), always-on; value by value in the slow tier |
| `computed_names`, `frame_shape`, `frame_stack_shape`, `frame_padded_width`, `frame_form` | read shapes only | none needed (no padded value read): classify |
| `LeastSquaresOracle.query` on a uniform frame / point | mask-holder (engine + `_selected`) | yes for `y`, the full weight, the sample (`test_oracle_data_space.py:394`, `:505`, the inf/nan test); **not for the point's or frame's cores** (no oracle test I found junks them: to confirm by the exposure run) |
| `ut3_unscale_coordinates` | mask-holder | yes (`test_data_preparation.py:717`: inf/nan in the scales, the Tucker and the TT supercores, each and all) |
| `packing.pack_vectors`, `pack_index`, `uniform_fitting.pack_batch`, `PackedVectors.pack`, frontend `LeastSquaresBatch.pack` | builders: canonical out (G2: "every packer returns a canonical object") | canonical-out asserted in `test_packing.py`, `test_packed_frontend.py`: no junk-in (the input is ragged, it has no padding) |
| `packing.unpack_vectors`, `unpack_index`, `PackedVectors.unpack` | read real slots only | not as a junk case (it is one, trivially) |
| frontend `UniformTuckerTensorTrain` sampling methods (14), `sum`, `unscale_coordinates`; `UT3Tangent.probe/apply/entries` and the three transposes | thin over the twins, plus the frontend's own unwrapping and re-wrapping | partly (`test_packed_frontend.py`'s `junked`, 6 tests) |
| frontend `LocalModel` (residual, Jacobian, gradient, matvecs), `local_model`, `prepare_batch`, the frontend optimizers on a uniform `x0` | downstream, via the oracle and the engine | measured in §4 |
| backend `optimizers.LocalModel` / `local_model` / the optimizers, uniform geometries | downstream | measured in §4 |
| `LeastSquaresBatch.data_metric` (frontend) | selects with its mode sizes | no test I found |
| **`LeastSquaresBatch.data_metric` (backend)**, `jets.probe_data_metric` | raw: `probe_data_metric` states "with zero padding in a packed `r` and finite padding in its full weight, the result's padding is zero" (`jets.py:952`) | **the backend batch's method states nothing, and its full weight is data, whose padding "may hold anything"**: measured, a packed batch with `inf` in its full weight's padding and a canonical `r` gives `nan` in the output's padding (`scripts/dm.py`). Not a wrong number (the real block is right, and every consumer is the engine, which selects), but an output of a public downstream function that is not canonical under no stated precondition: G2's statement ("every public function returns zero padding whenever its stated preconditions hold") is false for it today. The frontend's twin selects and is canonical. |
| `LeastSquaresBatch.take` (both tiers), the batch constructors, `PackedVectors(...)` | containers: carry the data as given (a gather on `W`; "padding is not validated at construction") | measured: `take` carries `inf` from `y`'s padding into the drawn batch. A container carrying data is not a computed output, in my reading: the design should say so in the classification, not leave it to G2's "every" |
| `jets.affine_jet` | raw primitive, "zero padding in" its precondition | classify with its precondition |

**What the plan's list misses:** the frontend (every uniform method that wraps a twin; `LocalModel`; the batch's
methods), the fitting layer downstream of the oracle (the backend `LocalModel`, the optimizers), the builders
(canonical out), the containers, and the read-only shape functions. The notes' ruling bounds the *required cases* to
the sampling surface; it does not say the enumeration may stop at five names. A name in a module nobody listed is the
meta-test's hole (§3).

### 1.4 What "the outputs bitwise equal and their padding zero" must mean, per return type

- **Bitwise equal:** the same container structure (tuple vs array; a `PackedVectors`' `mode_sizes`; a `UT3Tangent`'s
  pair), the same dtype and shape, `array_equal` on values. Clean and junk runs both go through the same selections,
  so they are byte-identical in practice; values are what the maintainer weighs, and a signed-zero difference is not
  possible here (both runs select). An output that is `nan` in either run is a failure, not an `equal_nan` pass.
- **Padding zero, judged against an independent real region**: the ragged twin's shapes (as `TestTheTwinsWithJunk` and
  the K5 junk matrix do), or the input object's own masks for its own shape, **never the engine's output table**
  (`_SIZE_MASKS` / `_mask_variable`): with that table as the judge a too-permissive output entry (a phantom slot)
  passes both checks, because the junk was selected away on entry and the clean and junk runs agree there
  (`testing_strategy.md`'s tautology trap, one level up).
  - a packed probe output `(d,)+...+(N,)`: zero beyond `N_i` on the last axis; the jet axes are data;
  - blocks (`dB, dG`, `dV, dH`, the engine's indexed variables): zero outside the real core of each site, read from
    the ragged reference;
  - arrays with no edge (`apply`'s and `entries`' `z`, `f`, scalars): no padding, equality only;
  - a returned object holding an input by identity (a `UT3Tangent`'s frame from a transpose; a `PackedVectors`
    re-wrapped with the point's `shape`): the passed-through part is the caller's, not a computed output; the check
    reads the computed parts and asserts the identity (otherwise a junk-padded input frame would "fail" canonical out
    for being returned as given).
  - containers (`take`, constructors): equality of the real slots; their padding is the input's.

### 1.5 Where the plan's lines no longer match the code

- **The twins' meta-test exists** (K5's `R8_item5`, `TestTheTwinsWithJunk`, enumerated by `__all__`, `inf`/`nan`, the
  real region from ragged). K7 must say whether its meta-test absorbs it (one harness) or sits beside it (two
  enumerations of the same names).
- **"The same call with garbage-padded and with clean inputs, the outputs bitwise equal":** the existing junk tests
  compare with the ragged twin to `1e-12`, not clean against junk bitwise. Both are sound; with `inf`/`nan` junk a
  leak shows as non-finite either way. With **finite** junk only the bitwise comparison sees a leak scaled below
  `1e-12` relative.
- **"Hostile fixtures by default ... the test helpers":** §1.2: the helpers hold a quarter of the builds.
- **"Prototype: `packing_audit/junk_in_plugin.py`":** written against the engine before K0 to K6: it reads `weight`
  (now `block_weight`, `full_weight`), handles ragged samples packed with zeros (now refused), and lists the
  `*_from_sweep` seam halves (deleted in K0). Its lessons hold (read a form by kind; a junk prong must have something
  to corrupt), its code does not.
- **The engine as "one case":** the engine has nine core and direction inputs, the sample, `y`, the full weight and
  every held variable; one registered call cannot reach them all. Its coverage is `test_sampling_uniform.py`; the
  meta-test should point at that coverage (and check it is complete against `_UNIFORM_MASKS` and the held-variable
  table), not add one call.
- **`testing_strategy.md`'s "Garbage means FINITE garbage"** (the masks act by multiplication) is false of sampling
  since K5 (selection; data may hold anything) and true of the rest of the uniform library. P19's line covers the page;
  K7's fixtures must not inherit the sentence.
- **The carried items** (`LOG.md`, K5 and K6 "Carried"; entries 153, 155 to 157, 168) are not in the plan's K7 row at
  all; they are part of K7 now (§5).

## 2. In one paragraph

K7 is two guards and a list of carried items. **The fixtures** must make junk the default for the builds a test does
not think about: by call site three quarters are inline (§1.2), though by volume the helpers already carry most of it
(57 % of engine calls hostile with helpers only, against 59 % with every test-side build: §4); measured at the test boundary they cost 18 real nodes of
1,665 with finite junk (10 tests of a builder's canonical output, 3 that compare padding, 2 raw primitives given junk,
1 helper that finds the padding by `== 0`, 2 upstream geometry nodes; no leak) and 4 more with non-finite data junk
(and one non-reflexive `corewise_equal`), and they move the suite from 7 % to 59 % of engine calls on junk, the
optimizers from none to most (§4). **The meta-test** must enumerate by a rule that a new module cannot escape, make its
junk itself and prove it landed, judge the padding against an independent real region, and absorb (not duplicate) the
twins' existing enumerated test (§1.3 to §1.5, §3). Neither guard can see a product where a selection was unless some
always-on junk is non-finite (§1.1). The carried items are measured in §5.

## 3. What I will hold the design to

1. **No vacuous pass.**
   - *Clean twice:* the harness, not the case, makes the junk version from the clean one, and asserts that junk
     landed: every padded slot of every paddable input differs from the clean input (nonzero, or non-finite). A case
     cannot supply its own "junk" inputs.
   - *Every paddable input junked:* the set of junked parameters equals the set of the function's per-mode packed
     parameters and objects, **read by kind and by name, never by shape** (the prototype's lesson: an apply `c`
     `(order+1,)+W+C` can be `d` by `N` by coincidence). A case that junks the point but not the sample must fail the
     harness's own completeness check.
   - *Garbage that is zero:* the fixture's junk is drawn from a private generator (not `np.random`'s global stream,
     which the tests seed, and not the test's `rng`, whose later draws would then move every value), with no draw
     that can be zero or underflow in the dtype (`1e3 * N(0,1)` cast to float16 is fine; a `1e-50` is zero in float32;
     a product of a junk factor with a zero pad is zero: the fixture must add or select, never scale); and asserted
     nonzero after the cast.
   - *An opt-out used silently:* the opt-out is a keyword at the call (or a marker on the test), with a reason; no
     module-level switch; the opt-outs countable by a scan, so a new one shows in a diff.
   - *A new function in a new module:* the enumeration is closed by a rule (every backend module, and every public
     method of the uniform frontend classes, classified once; §4.6 of my questions).
2. **The mutants I will run on the build** (each must be killed by the slice's own tests, in a scratch copy):
   M1 one engine input's selection removed (`_UNIFORM_MASKS['y'] = ()`; then `'Vc'`, `'D_dot'`, `'w'`, one held
   variable); M2 `_masked` as a product (`x * mask`): must die, which needs non-finite junk somewhere always-on;
   M3 one exit selection removed (one output family); M4 the oracle's `_selected` an identity; M5
   `ut3_unscale_coordinates`' selection removed; M6 the frontend batch's `data_metric` selection removed; M7 a
   frontend method computing on `.array` before the engine (`ww.array * 1.0 + ww.array.sum() * 0` style: a reduction
   over the padding); M8 a new public function added to `ut3_sampling.__all__` with no case; M9 a public function in a
   new backend module; M10 a fixture that returns clean padding (its junk skipped); M11 a registered case that passes
   clean inputs twice; M12 an opt-out added at module level; M13 junk that underflows (float32, `1e-50`); M14 the
   independent real region replaced by the engine's own table (must survive M-phantom: a too-permissive output
   entry, which only the independent region catches: the design must have a test that kills it).
3. **The carried refusals by the exception rule** (a wrong container a `TypeError`, a wrong count, shape, size or dtype
   a `ValueError`; decisions 85 to 94): exact words, each named fix run to its end (a fix that leads to the next
   refusal is no fix: E8/E9 today).
4. **The cost in suite time**, measured on the build against `126b2b90` (§4 gives the fixture's fallout count; the
   meta-test's own time).
5. **The texts true of a prototype**: every docstring and the `testing_strategy.md` lines the note writes, run on a
   prototype before the sign-off (K6's practice).
6. **The list for P19**: `testing_strategy.md` (hostile fixtures, the meta-test, "finite garbage" corrected for
   sampling, the checklist's item 3); `CLAUDE.md`'s release command if the slow tier changes; the precondition of
   the backend batch's `data_metric` if it is stated rather than fixed.

## 4. What my tool measured

**The tools** (`k7/reviewer_tools/`, run with `PYTHONPATH=<tree>:<tools>` and `python -B`):
- `k7_scan.py TREE [--detail]`: the static map of §1.2 (builders by helper / test body, garbage helpers).
- `k7_hostile.py` (a pytest plugin, `-p k7_hostile`): (1) **hostile builders at the test boundary**: every library
  builder of a uniform object or packed data (`from_t3`, `randn`/`zeros`/`ones`, the frame and variations
  converters, `ut3_orthogonal_representations` in both tiers, `t3_to_ut3`, `ut3_zeros`/`ones`/`corewise_randn`,
  `pack_vectors`, `pack_batch`, `PackedVectors.pack`, the frontend batch's `pack`, and the direct constructors of
  `UniformTuckerTensorTrain`, `UT3Frame`, `UT3Variations`, `UT3Tangent`, `PackedVectors`) returns its object with junk in
  its padding **when its caller is test code** (the first frame outside the plugin and the dataclass machinery is under
  `tests/`), untouched when the library calls it. The real region from the object's own masks or widths; jet axes
  never touched; a private generator. `K7H_MODE=off|finite|inf|infcores`, `K7H_SCOPE=all|helpers`. (2) **Exposure**:
  every uniform engine call recorded with its public caller and whether any entry input held nonzero or non-finite
  padding before the engine's selection.
- `k7_run.sh TREE OUT MODE [SCOPE]`: one single-process run of the 52 test files that touch the uniform layer
  (`tests/test_dispatch.py` left out, by the brief), refusing to start below 4 GB free; `k7_tally.py CONTROL RUN`: the
  nodes that fail in a run and not in the control.

**The control** (`off`: every wrapper installed, nothing junked), on `126b2b90`'s tests: **1,656 passed, 7 skipped,
62,110 subtests, no failure** (29 min 37 s single-process, 4.1 GB peak), so the wrappers change nothing by themselves.

**Exposure today** (the control's record, `out/off.*.json`): of **41,585 uniform engine calls** the suite makes,
**2,906 (7.0 %) have junk in some entry input, 174 (0.4 %) non-finite junk**; of the 237 tests that make a uniform
engine call, 95 make at least one with junk. By public caller:
- the 19 twins called directly: 35 to 50 % of their calls with junk, non-finite in one call each (`TestTheTwinsWithJunk`);
- the oracle's `query`: 118 of 277 with junk, 2 non-finite;
- the frontend sampling methods: 0 to 5 % (`UniformTuckerTensorTrain.entries`, `entries_corewise_hessian`,
  `entries_corewise_tangent`: **0** of 165, 13, 14);
- **the optimizers: essentially never.** `newton_cg` 0 of 3,327 engine calls, `mc_sgd` 0 of 313, `adam` 0 of 404,
  `gradient_descent` 0 of 197, `padded_start` 0 of 135, the frontend optimizers (the translation's wrapper) 1 of
  17,658; the backend `LocalModel.gradient` 0 of 46, the frontend `LocalModel.gradient` 0 of 539,
  `aligned_padded_frame` 0 of 109.

So the junk-in property is pinned where it was built (the engine, the twins, the oracle's data sums, unscale) and
**nowhere downstream of the oracle**: an optimizer change that assumed zero padding (a norm of `batch.y.array`, a
line search on a packed residual read raw) would pass the whole suite today. That is the erosion the concern names,
and it is the strongest argument for fixtures that are hostile without anyone asking.

**Hostile builders, finite junk** (`finite`, scope `all`; `out/finite.*`): **19 test nodes fail of 1,665 (61 failure
lines; 1,647 passed, 62,037 subtests)**, 39 min 23 s. The plugin junked 16,948 builds (`from_t3` 3,056,
`PackedVectors.pack` 6,819, `pack_vectors` 1,012, `LeastSquaresBatch.pack` 1,007, `pack_batch` 594, direct
`UT3Tangent(...)` 641, ...; 8 attempts on jax tracers skipped, by design). **Exposure rose from 7.0 % to 59.4 % of the
uniform engine calls (24,686 of 41,566) and from 95 to 213 of the 236 tests that make one.** Each failing node read:

| class | nodes | which |
|---|---|---|
| A. a test of a builder's canonical output (the plan's opt-out) | 10 | `test_packing.py` `TestPackVectors::test_against_loops`, `::test_every_padded_slot_is_exactly_plus_zero`; `test_packed_frontend.py` `TestPackedVectors::test_pack_against_hand_padding`, `::test_pack_jets_whose_sizes_differ_by_mode`, `TestTheFrontendBatch::test_pack_against_hand_packing_and_unpack_round_trips`; `backend/test_uniform_fitting.py` `TestPackBatchPacksARaggedBatchOnce::test_the_width_and_the_packed_members`, `TestPackSampleAndData::test_the_forms`; `test_oracle_data_space.py` `TestPacking::test_pack_batch_packs_the_weight_by_the_rule_of_y`; `test_sampling_uniform.py` `TestPackedJets::test_pack_vectors_with_jet_axes`; `test_uniform_frame_variations_format.py` `TestPadSafeFrame::test_deterministic` (here the "builder" `UT3Frame.from_ut3` is an operation, the pad-safe orthogonalization, whose bitwise determinism is the subject: **which library functions count as builders is a design decision**, not obvious) |
| B. the padding of two independent builds compared, or a builder's output used as a bitwise reference | 3 | `test_packed_frontend.py` `::test_allclose_is_the_norm_test_on_the_real_slots` (`corewise_equal` of two builds, by design padding-sensitive); `test_least_squares_oracle.py` `TestTheBatch::test_take` (a packed `take` against a second `pack_batch`, `array_equal`); `backend/test_geometry.py` `TestTheFrameReturnsTheCenters::test_uniform_with_forced_padding` (the reference is `ut3_orthogonal_representations` called by the test) |
| C. a raw primitive whose precondition is zero padding, handed a hostile build | 2 | `test_data_metric.py` `TestTheThreeMetrics::test_probe_ragged_and_packed_against_loops` (`probe_data_metric` on a packed `r`); `test_jets.py` `TestTheCarriedRefusals` rows C3, C4 (packed), C8: **the refusal's named fix, "pass its `.array`", hands a `PackedVectors`' padding to `probe_data_metric` / `affine_jet`, whose precondition is zero padding**: the fix runs, its output's padding is the junk's. The words are true only of a canonical `PackedVectors`; a fix naming `.unpack()` (the ragged form, which those functions also take) has no precondition. For the design's refusal review. |
| D. the test's own hostility helper reads the padding by value | 1 | `test_sampling_typed.py` `TestTheTwinsWithJunk` (`hostile`: `pad = a == 0` finds no zero in a hostile build). The existing junk helpers that find the padding by `== 0` must take the real region from the object (masks, widths) once builds are hostile. |
| E. outside the sampling scope: a canonical-out gap upstream | 2 | `backend/test_uniform_fitting.py` `TestUniformGeometryOps::test_ops_match_frontend`, `::test_masks_loop_invariant_across_points`, the corewise geometry: **`UNIFORM_COREWISE.project` is the identity and returns its input's padding** (measured: 1e3 in, 1e3 out; `UNIFORM_MANIFOLD.project` returns 0.0), compared front against back on whole supercores. No real value wrong; the geometry is upstream, the backlog's G2 audit (`PACKING_PLAN.md` §10). |
| F. my tool's artefact | 1 | `test_uniform_manifold.py` `TestStructureAndInference::test_repr_and_data` (`v.data == (B, V)` needs the identity of the frame my constructor wrapper replaced) |
| **a genuine leak in the library (a real value moved)** | **0** | |

**So finite hostility at the boundary costs 18 real nodes, all explainable, none a leak**, and moves most of the suite
onto junk inputs, the optimizers and `LocalModel` included (by caller, after: see `out/finite.*.json`).

**Hostile builders, non-finite junk in the data** (`inf`: cores finite as before; every packed array `+inf`/`-inf`/`nan`
by slot), on the 18 files of the sampling-and-downstream tests (`k7_run.sh` with `K7_FILES`, listed in the chain
command; 11 min 50 s): 66 failure lines; against the finite run on the same nodes, **4 more nodes**, none a leak:

| class | nodes |
|---|---|
| B. the padding compared (`nan != nan`) | `test_oracle_data_space.py` `TestTake::test_y_and_the_weight_against_index_loops` (a packed `take` against index loops over the whole array) |
| G. a test's reference built from the uniform object itself, padding included | `test_packed_frontend.py` `TestPackedVectors::test_jax` and `::test_vmap_reads_the_structure_and_a_real_rebuild_is_checked` (`p.array.sum(...)` as the expected value) |
| **H. a library predicate that is not reflexive on `nan` padding** | `test_packed_frontend.py` `TestPackedVectors::test_pickle`: **`PackedVectors.corewise_equal(q, q)` is `False` when `q`'s padding holds `nan`** (and `UniformTuckerTensorTrain.corewise_equal(y, y)` likewise; measured), though its docstring says "bitwise-equal arrays (padding included)" and a packed array's padding "may hold anything". `np.array_equal` without `equal_nan`, or a byte comparison, is the question. Minor; for the orchestrator (a small library change, outside the guards proper). |

A numpy `RuntimeWarning: invalid value encountered in multiply` appears in `test_uniform_probing.py`
`TestTransposeOutputHygiene`; traced with `-W error::RuntimeWarning`: it comes from that class's **negative control**
(`_assert_needs_the_masks`, every mask patched away, so the `nan` is multiplied on purpose), not from the library: the
same caveat as `TestKpAtTTSlack`'s controls (they were designed on finite junk; here they still pass, since `nan` is
"not zero").

**Engine exposure under `inf`:** 6,709 of 11,156 uniform engine calls with junk, **4,415 with non-finite junk**
(against 174 in the whole control run).

**Hostile builders, finite, helpers only** (`helpers`: junk only when the first test-side frame is a function not
named `test*`, i.e. the plan's literal "the test helpers"), all 52 files, 30 min 48 s: **4 nodes fail** (the two
corewise-geometry nodes, class E; the twins' `hostile` helper, class D; the refusal rows' fix, class C), **none of the
10 canonical-output tests** (they build inline), and the exposure is **23,799 of 41,566 engine calls (57 %), 185 of
236 tests** (against 59 % and 213 tests with every test-side build hostile; the optimizers equally covered: their
tests build through `tests/_fits.py` and the like). So, measured, **the helpers already carry most of the volume**;
the inline builds add 28 tests, and above all they are where a *new* test's builds will be. My §1.2 point stands as a
point about the future, not about today's volume: the design should say which it relies on, and if helpers only, how
a new test is kept from building inline (a scan test, or a review rule).

**What a build will be compared against** (records in `scratchpad/k7_reviewer/out/`): the control's exposure (7.0 %
of engine calls, 95 tests, the optimizers at 0); the boundary plugin's (59.4 %, 213 tests); the helpers-only (57.3 %,
185). The build's own fixtures, run with my plugin `off`, should land near the second, and its failing-then-opted-out
nodes should be the classes above.

## 5. The carried items, measured on today's tree (`scripts/carried.py`, `carried2.py`)

| item | today | what K7 must do |
|---|---|---|
| a uniform frame's store given as a sequence (entries 154 to 156) | equal padded slices as a list: **run**, bitwise the array's result (numpy stacks them); unequal cores: numpy's `ValueError` "inhomogeneous shape" (an `IndexError` on numpy 1.22); a point's `B` as a tuple through a twin: refused by `_require_layout` as "a ragged one" | a refusal by container on a uniform frame (`TypeError`), its words and fix (`np.stack`? a converter with the widths?) reviewed; the pinned test (`either exception`) changed; **a behaviour change for equal padded slices**, which run today |
| an entries index at `W = (0,)` | ragged `t3_entries`, the uniform engine, the uniform frontend, `ut3_entries_corewise_transpose`, probe at `W = (0,)` on both layers: all run, shapes `(0,)`, `(3, 0, 6)`, zero blocks | test rows (none exist) |
| `TestKpAtTTSlack`'s negative controls | they rely on **finite** junk ("with `inf` or `nan` there a missing entry selection would fail on the junk itself") | if fixtures default to non-finite, these opt out to finite, explicitly |
| unequal padded bond widths `rL != rR` | no test (K5 part S's surviving swap mutant) | a row |
| the dtype of the uniform one-hot `'w'` | float32 point: float32, as ragged | a pinned row |
| 0/1 float masks run | `ut3_probe` with float masks: equal to bool masks (`0.0` difference) | a pinned row |
| E8, E9's fixes name the converters without the widths (entry 157) | `t3variations_to_ut3variations(..., N, nD, nU, rL, rR)` and `t3_to_ut3(..., N, n, r)` take them | the words name the widths of the frame (or point); the fix run on a point padded wider than its ranks |
| E7's second ending ("an apply or entries c" said to a probe kind's held `f`) | as signed off in K5 | reworded (or P19) |
| `None` or a string among a ragged sample's members (entry 168) | **frontend** `probe_rescale_coordinates`: `ValueError` "has shape ()"; `x.probe`: `TypeError` "must be one array"; **backend** `data_preparation.probe_rescale_coordinates` with a `None` member: **runs, and returns a `(5,)` array of `nan` for that mode** (`None` cast to `nan`, broadcast against the scales: shape and values wrong, no error); a string: numpy's `ValueError`; `probe_rescale_direction`: numpy's `TypeError` | the layer's rule (not an array: `TypeError`) where the faces check; the backend's silent `nan` recorded (the backend gives checkers, not guarantees; but this one changes the shape) |
| a list or tuple member of the sample (entry 168) | accepted by both rescale faces and `probe_rescale_direction`; `x.probe` refuses a list member (`TypeError` "must be one array"); a list member of the **scales**: the frontend face and `check_coordinate_scales` refuse it (`TypeError` "scales[1] is one array"), the backend face (which does not call the checker) accepts it | one rule for members across the layer, decided |

## 6. The questions I expect the design to answer, with my first answers

1. **Finite junk only, or `inf` and `nan` as well, by default?** *Data* (the packed sample, `y`, the full weight, a
   probe `c`, held variables, the scales): **non-finite by default, mixed with finite**, slot by slot (large finite,
   `+inf`, `-inf`, `nan`). Reasons: data's promise is "anything"; finite junk cannot tell a selection from a product
   (`0 * 1e3 = 0`), so K5's central change would erode invisibly under finite-only defaults; non-finite catches both a
   missing mask and a product mask; the finite share catches a shortcut that repairs non-finite values
   (`nan_to_num`, an `isfinite` select) instead of masking. *Cores*: **finite by default**, since the contract given to
   users is "the padding of cores must be finite" (the rest of the uniform library masks by a product); the registered
   meta-test cases of the mask-holders use non-finite cores too, since the engine promises anything for every input.
   (`infcores`, non-finite cores in every test build, was not run, for time: the tool has the mode.)
2. **One garbage per test, or several?** One mixed draw per build in the fixtures (cost); in the meta-test, each case
   against two independent draws (cheap at its sizes, and a coincidence of one junk value with something cannot hide a
   leak twice).
3. **Hostile fixtures in the ragged layer's packed data too?** The ragged layer has no packed data and no padding (K3:
   sequences only). Hostility applies where packing happens: the builders of packed data (`pack_vectors`,
   `PackedVectors.pack`, `pack_batch`, the batch's `pack`). **Jet axes are never junked:** the zeros packing writes on
   a jet axis are coefficients (`PACKING_PLAN.md` §1.1); a fixture that junked them would change the polynomial and
   fail correct code (the prototype's lesson, again: read a form by kind).
4. **How is an opt-out spelled and reviewed?** A keyword at the build (`canonical=True`) or a marker on the test, each
   with a reason; never a module-level switch or a file-wide default. The opt-outs are found by a scan and listed in
   the handover with their reasons (the tests of the builders' canonical output; the finite-junk controls of
   `TestKpAtTTSlack`; tests that compare padding on purpose, such as `corewise_equal`).
5. **Should the meta-test live with the tests, or be importable by a backend user writing a uniform function?** With the
   tests (`tests/_junk.py` or the like), documented in `testing_strategy.md` (P19). A public helper would be new
   library surface (a name, a signature, docs), which the plan does not have and the investigation's guard 3 excluded
   ("test helpers only; nothing in the library changes"); record it as deferred, for the maintainer.
6. **What does the meta-test enumerate?** My first answer: **every backend module and every public method of the
   uniform frontend classes, classified once** (a module: sampling-and-downstream, or out of G2's reach with its
   reason, e.g. `ut3_linalg`, `ut3_svd`, the weights: the backlog's audit; inside the first: each public name a
   registered case, a builder (canonical out), a container (carries data as given), a raw primitive with its stated
   precondition, or reads shapes only). A new module fails until classified, so the hole of a fixed list closes for
   about 47 module names, not 700 functions. This enumerates more than the plan's five entries but requires cases only
   for the surface the notes rule; **for the orchestrator**, since the notes say "not every uniform `__all__`".
7. **The engine: one case, or the existing matrix?** The matrix, pointed at by the registry, with a completeness check
   against `_UNIFORM_MASKS` and the held-variable table, so a new engine input or held variable with no junk prong
   fails.
8. **The backend batch's `data_metric`:** canonical out by a stated precondition ("the full weight's padding finite;
   `r`'s zero", as `probe_data_metric` states), or selected (it has no widths: it cannot). My first answer: state it,
   classify it as a raw primitive with that precondition, and say in the class docstring that a packed batch's full
   weight is selected by every mask-holder that reads it. Not a K7 code change unless the design finds a consumer
   that reads its padding.
9. **The carried refusals' words and fixes** (§5): each row with its exception by the rule, its exact words, its named
   fix run to the end in the design's prototype.
10. **What K7 does to existing junk helpers** (16 files): fold them into the fixture (one definition of "junk", one
    real-region rule), or leave them. My first answer: fold the ones that duplicate the fixture; keep the ones whose
    junk is the subject (the controls, `test_uniform_padded_frame`'s `junk_is_zero`). Any that find the padding by
    value (`pad = a == 0`, `TestTheTwinsWithJunk.hostile`) must read it from the object once builds are hostile (§4,
    class D).
11. **Which library functions are "builders"?** `from_t3`, the packers and the converters plainly; `UT3Frame.from_ut3`
    and `ut3_orthogonal_representations` are operations (an orthogonalization) that tests also use to build frames
    (§4: `TestPadSafeFrame::test_deterministic`, `test_uniform_with_forced_padding`). My first answer: a builder is a
    function whose input has no padding (ragged objects, shapes, seeds) or whose output a test uses as an *input*;
    the operations stay canonical and their tests compare them as outputs. The design must list them.
12. **The refusal rows whose fix is "its `.array`"** (`test_jets.py` C3, C4, C8: a `PackedVectors` given to
    `probe_data_metric` or `affine_jet`): the fix is true only of a canonical `PackedVectors`; with junk in its
    padding it hands the junk to a function whose precondition is zero padding (§4, class C). My first answer: the
    words say `.unpack()` (no precondition), or add the precondition; settled in the design's refusal review.
13. **`corewise_equal` and `nan` padding** (§4, class H): reflexive or not. My first answer: a byte comparison (or
    `equal_nan=True`), since it claims "bitwise"; a one-line library change outside the guards, for the
    orchestrator.
14. **Junk in the cores of the optimizers' tests:** under finite hostile builders every optimizer test passed with junk
    in `x0` and the batch (newton_cg 2,182 of 3,327 engine calls on junk); with non-finite cores (the users' contract
    excludes it) I did not run the optimizers (`infcores` not run, for time). The design need not make non-finite
    cores a default (question 1).
