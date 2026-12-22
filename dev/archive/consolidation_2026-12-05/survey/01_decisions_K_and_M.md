# Survey 01: the decision logs of the packing arc (K) and the data-metric arc (M)

Surveyed 2026-12-05 from two files, read in full:

- **K** = `dev/graded_messages/implementation/K_ARC_DECISIONS.md` (2,106 lines; entries 1 to 222, plus unnumbered
  blocks headed "The maintainer's instructions during the arc" and "The session resumed"). Cited as `K12`, or
  `K, after K41` for an unnumbered block.
- **M** = `dev/graded_messages/implementation/M_ARC_DECISIONS.md` (114 lines; entries 1 to 25 and the section "The
  maintainer's rulings (2026-11-24)"). Cited as `M12`.

Commit hashes and test counts were checked against `git log` on `graded-messages`. A few statuses were checked in
the code (said so where used).

**Terms used below** (the refactor's private vocabulary):

- **Ragged / uniform layer.** Ragged: a tensor's cores as a tuple of arrays of different shapes. Uniform: the same
  cores zero-padded into one "supercore" array, with boolean **masks** marking the real slots; the rest is
  **padding**. **Junk** = whatever values sit in the padding.
- **Ragged vs packed form** of a per-mode object (sample vectors, data, a weight): a tuple/list of `d` arrays, or
  one array of shape `(d,) + ... + (N,)` padded to the common width `N`.
- **Frame** = the orthogonal base point of a tangent (cores `D, U, L, R`, the four **stores**); **variations** =
  the tangent's coordinates. **Corewise** = treating the cores as plain Euclidean coordinates.
- **Kinds** = the three sampling operations `probe`, `apply`, `entries`. **Order** = the derivative order (a jet
  shape). **Jets** = Taylor-coefficient stacks; `P` = the jet axes group. Stack letters: `W` samples, `C` base
  points (frame stack), `K` tangents at one frame.
- **`z`** = a forward sampling output; **`y`** = the data; `r = z - y`; **`c`** = an element of the data space
  `Y` handed to a transpose (M4). `Y*` its dual; `X` the corewise coordinate space, `X*` its dual.
- **Full weight** (`full_weight`, shape of `z`) and **block weight** (`block_weight`, one number per
  (mode, order) block); **data metric** `M = gamma * block_weight**2 * full_weight**2` (`gamma` = minibatch scale).
- **Engine** = the single graded-messages contraction engine (P arc; `backend/sampling_variables.py`,
  `sampling_steps.py`) that replaced the scattered kernels. **Held variables** = intermediate values a caller hands
  the engine to start from (`Jp`, `r`, `w_tilde`, ...). **Seed route** = entering a transpose's `c` as the engine's
  seed variable instead of holding it as `Jp`/`r` (K144).
- **Batch / oracle** = `LeastSquaresBatch` (kind, order, sample, `y`, weights) and `LeastSquaresOracle` (computes
  the objective, gradient, ... from a batch). **Old call form** = the 2026.5.0 optimizer call signature, kept
  running by a **translation** into a batch.
- **Twins** = the uniform backend sampling functions mirroring the ragged ones (19 after K5). **Doors** = the few
  functions that hold masks and neutralize junk (the engine, the oracle's own sums, `ut3_unscale_coordinates`).
- **Dense reference** = `backend/sampling_definitions.py`, the independent dense oracle used by tests.
- **G1 / G2 / G3** = principles of `PACKING_PLAN.md` §1.2 to §1.4 (outside this set): G1 widths; G2 "liberal in,
  canonical out" (input padding is junk, output padding is exactly zero); G3 one mathematical operation per
  function, one return type.
- Process words: **slice** (K0...K7); **part** of a slice (`T` tests converted first on the unchanged library; `A`
  additive; `S` selection masking; `R` refusals and removals; `D` and `ABC` in K7); **step scripts** (each part
  written as scripts applied to a scratch copy, reproducible by `remake.sh`); **gate** (`run_gate.sh`: suite, module
  doctests, pages, examples, Sphinx `-W`, slow tier); **floor** (the oldest supported environment: locally py3.9 /
  numpy 1.22 / jax 0.4.30, `tttt`; CI numpy 1.26); **battery** (recorded arrays of the tree before a change,
  compared after); **witness** (a pytest plugin recording values per test node); **NOT YET / SIGN OFF** (review
  verdicts); `k<n>-wip` (side branch squashed onto `graded-messages`); **registry** (K7's
  `tests/test_junk_coverage.py`).

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `dev/graded_messages/implementation/K_ARC_DECISIONS.md` | Orchestrator's numbered decision log, K0 to K7 and the small pieces after | 2026-11-25 to 2026-12-05 | RECORD (entries 189 to 222 still carry the firmness of standing rulings: LIVE in that part) | FOLD (open items, the P19 list, firmness of standing rulings; then archive) |
| `dev/graded_messages/implementation/M_ARC_DECISIONS.md` | Orchestrator's decision log of M0 to M5, with the maintainer's later rulings | 2026-11-22 to 2026-11-24 | RECORD (its "Still pending" line is LIVE) | FOLD (three pending items, four P19 notes; then archive) |

Neither file is a script or data. Both point to many records outside this set (`LOG.md`, `PACKING_PLAN.md` §9 to
§14, `K_BRIEF.md` §5, the per-slice design notes, reviews and handovers, `dev/HANDOFF.md`, `dev/PROCESS_HANDOFF.md`,
`dev/validator/FOR_THE_REFACTOR.md`, `ADAM_MANIFOLD_INVESTIGATION.md`, `JUNK_RULE_SURVEY.md`,
`dev/zeroing_validation/`, `padding_gaps/`, `carried_frame/`, `corewise_mask/`). Note: `K` says design decisions of
the packing arc are in `PACKING_PLAN.md` §11 to §14, "already ruled", and are not logged here (K, header).

## 2. What was done

**Slice map of K (entry ranges; dates from the log; squash commits from `git log`).**

| range | slice / piece | dates | commit on `graded-messages` |
|---|---|---|---|
| K1 to K7 | the arc's start (process set-up) | 2026-11-25 | planning pushed as `5848e687` (K6) |
| K8 to K17, K18 to K20 | K0 plan phase; K0 build | 2026-11-25 | `282b46a9` (2026-11-25 20:46) |
| K21 to K31; unnumbered after K31; K32 to K41 | K1 plan; maintainer's instructions (`typ.Any`); K1 parts 0 and 1 | 2026-11-25 to 26 (session stopped 11-26 01:36, K41) | on `k1-wip` |
| unnumbered after K41; K42 to K83 (with an unnumbered block after K72) | session resumed 2026-11-30 23:48; K1 parts 2 to 5; naming of `RaggedOrPacked` | 2026-11-30 to 12-01 | `6229d101` (2026-12-01 13:05) |
| K84 to K94 | K2 | 2026-12-01 | `8771fe33` (2026-12-01 17:15) |
| K95 to K115 | K3 (parts T, A on `k3-wip`) | 2026-12-01 to 12-02 07:54 | `13439805` (2026-12-02 07:55) |
| K116 to K140 | K4 (parts A, T, R on `k4-wip`); paused 12-02 09:45 to 22:43 (K119); adam finding K122 to K125; `vmap` K127 to K129 | 2026-12-02 to 12-03 16:15 | `614676f9` (2026-12-03 16:13) |
| K141 to K158 | K5 (parts T, S, R on `k5-wip`); seed-route slice decided K144 to K146 | 2026-12-03 to 12-04 10:34 | `9bf45937` (2026-12-04 10:35) |
| K159 | a third session (documentation) shares the tree | 2026-12-04 | |
| K160 to K174 | K6 (A `25b8ef96`, T `b066ec96`, R `816e8199` on `k6-wip`) | 2026-12-04 | `e2dbba9b` (2026-12-04 23:16) |
| K175 to K188 | K7 (D `8293413d`, ABC `955290e5` on `k7-wip`); plugin withdrawn K177 | 2026-12-05 03:07 to 11:53 | `37415450` (2026-12-05 11:22) |
| K189, K190, K196 | corewise `mask=` mini-arc | 2026-12-05 | `8cea63d9` (side `ecdf0ad4`) |
| K192, K193, K197 | the doubled `allclose` fix | 2026-12-05 | `ba58cc4a` (side `fb85c74b`) |
| K191, K194, K198, K199 | the padding rule refined; the junk-rule survey and rulings on it | 2026-12-05 | records only |
| K195, K204 (4) | the maintainer's process critique; moved to another session | 2026-12-05 | `dev/PROCESS_HANDOFF.md` |
| K199, K201, K202 | `local_model(frame=F)` keeps the caller's frame | 2026-12-05 | `99f0d17a` |
| K200, K201, K203 | the padding gaps (`retract`, `project`, `to_ut3`) | 2026-12-05 | `d8bc281f` |
| K204 to K206 | `UNIFORM_COREWISE.randn` zero padding; `model.batch` left | 2026-12-05 | `402ee628` |
| K207, K211, K212, K221 | the `zero_padding` keyword | 2026-12-05 | `6ade2284` |
| K208 to K211, K213 to K216, K218, K220 | the zeroing guidelines page and its validation | 2026-12-05 | page in `6ade2284` |
| K217, K219, K222 | the library survey from the page; fixes A and B; the masking mechanism opened as a question | 2026-12-05 | `b58752e3` |

**M arc** (orchestrator decisions 2026-11-22/23; maintainer's rulings 2026-11-24):

- **M0** `64465d8b` (11-22): the jet group letter `J` becomes `P`; input jet sizes `J_in_i` become `F_in_i`; a guard
  keeps `J` out of contraction literals. Suite 1,898.
- **M1** `c16aa640` (11-22): `data_metric`, `blocks_to_weight`, the law helper `tests/_typing_laws.py` (additive);
  the frontend dual-jet converters leave `t3toolbox.fitting`. Suite 1,918.
- **M2** `68c10621` (11-23): the data-space rule: `y`, the weight and residuals have the type of `z`; five parts on
  `m2-wip`; battery of 25,476 arrays. Suite 1,954. Follow-up `66bdbc1c`: four curvature tests made robust (one bound
  9 to 17, `M2_CI_FIX.md`).
- **M3** `4e918692`: block sums weighted (`<., M .>` per block); the display's ratio from them; `obj_unweighted`
  removed. Suite 1,960.
- **M4** `2ac0013c`: the 42 transposes take `c` (was `residual`), an element of `Y`. Suite 1,965.
- **M5** `fa72e22a`: algebraic types in the signature comments (comments only); the engine's table gains a Type
  column. Suite 1,979.

**K arc, by slice** (counts are "passed" unless said; the subtest count appears from K5):

- **Start (K1 to K7, 11-25).** `K_BRIEF.md` written; process set (see §4.3). Planning commits pushed early at the
  maintainer's request (`5848e687`).
- **K0** `282b46a9` (11-25): `backend/sampling_derivatives.py` (3,534 lines) and 161 names deleted; 98 tests gone;
  three scan floors lowered (100 to 60 twice, 400 to 150); `docs/api_reference.rst` loses nine dead names. Suite
  1,882. About 2.0M tokens (K41).
- **K1** `6229d101` (built 11-25 to 12-01, six parts, ten implementers and ten reviewers, K83): "the two weights".
  New: `LeastSquaresBatch(kind, order, sample, y=None, *, block_weight, full_weight, minibatch_scale,
  drawn_indices)`; fieldless `LeastSquaresOracle()`; `jets.probe_/apply_/entries_data_metric`,
  `derivative_block_weight_to_taylor`, `prepare_probe_/apply_derivative_data`, the dual-jet converters;
  `pack_batch(batch, N=None)`; `flat_draw(batch, batch_size)`. Removed: `jets.data_metric`, `blocks_to_weight`,
  `derivative_weight_to_taylor_weight`, `prepare_derivative_data`, `jet_to_dual_jet`, `dual_jet_to_jet`,
  `check_weight`, `uniform_fitting.pack_data`. Restored: 2026.5.0's packed probe data on a uniform start (refused
  on the branch since P16; K73). Gate's pages step now runs page by page (K57). Suite 1,898 passed, 5 skipped,
  1 xfailed.
- **K2** `8771fe33` (12-01): new `backend/packing.py` (`form_of`, `pack_vectors`, `unpack_vectors`, `pack_index`,
  `unpack_index`, `check_vectors`, `check_index`, `check_{probe,apply,entries}_data`,
  `check_{probe,apply,entries}_full_weight`); `sampling_variables.frame_stack_shape` public (M22);
  `common.RaggedOrPacked`; the rule core moved verbatim from `jets`; the exception-type rule. Suite 1,939.
- **K3** `13439805` (12-02): the ragged layer takes sequences only; the entries index becomes numpy's multi-index
  (a tuple of `d` integer arrays); one `(d,)+W` array refused naming `tuple(index)`; bool members refused; 18 ragged
  sampling functions refuse a uniform object naming the twin; `jets`' four checkers deleted; new
  `tests/test_ragged_sequences.py`. Suite 1,946.
- **K4** `614676f9` (12-03): `PackedVectors` (frontend class); frontend `LeastSquaresBatch` with `pack`, `unpack`,
  `take`, `prepare_batch`; uniform frontend takes `PackedVectors` only; `adam`-on-manifold warning reworded; private
  `_is_packed`, `_check_sample`, `_as_index` removed; `backend.common._rebuilt`; new `tests/test_packed_frontend.py`.
  Suite 1,991. Side investigation: `ADAM_MANIFOLD_INVESTIGATION.md` (K122, K123).
- **K5** `9bf45937` (12-04): selection masking at the doors, before the cast; `frame_padded_width` public; uniform
  backend and twins take packed only; deleted `is_packed`, `pack_if_ragged`, `pack_sample`, the packers' re-export
  from `ut3_operations`; a permanent program-size gate; closes a released silent wrong answer (widths unchecked,
  K141). Suite 2,034 passed, 7 skipped, 1 xfailed, 95,204 subtests.
- **K6** `e2dbba9b` (12-04): five kind-switched helpers and the frontend `rescale_coordinates` replaced by eleven
  kind-first backend and two frontend functions; `aligned_padded_frame` returns four elements always; three dead
  nested functions in `sampling_steps` deleted. Suite 2,047 / 95,856.
- **K7** `37415450` (12-05): the registry; four shared test helpers hostile by default (`tests/_hostile.py`); the
  rule in `docs/contributor/testing_strategy.md`; the `LocalModel` same-frame guard fixed; stores and sample
  members refused by container. Suite 2,073 / 96,165. CI green on both legs, examples and docs (K188).
- **After K7 (12-05):** corewise `mask=` (2,083 / 96,223); `allclose` (three dead newer definitions made live by
  deleting three older ones); `local_model(frame=F)` (2,092 / 96,237); padding gaps (2,092 / 96,239);
  `UNIFORM_COREWISE.randn` (2,093 / 96,243); `zero_padding` keyword and `docs/contributor/padding_zeroing_guidelines.md`
  (2,095 / 96,254); fixes A and B (2,097 / 96,330). CI green on the last two (`K_ORCHESTRATOR_HANDOFF.md` §0).
  The maintainer closed the session at 22:52 CT.

## 3. The design as it stands

Latest statement wins; what it replaced is said where it matters.

**Data space and weights (M2 to M5, K1).**
- Every data-space object (`y`, the weights, residuals, `c`) has the type of `z`. `y` has exactly `z`'s shape (only
  `C` axes may be 1). The full weight has `z`'s shape with size 1 allowed only on the stack axes `W` and `C`; the
  block weight is exactly the block shape (`(d,)+F` probe, `F` apply, `()` entries), the same array on both layouts.
  Replaces M2's single weight "of the type of `z`" in which a size-1 axis carried meaning (K1 commit).
- `M = gamma * block_weight**2 * full_weight**2`; `ω` in texts means the product of the two weights (K58). One
  private core `jets._metric` is "the one place where the weights are squared and multiplied", the dense reference
  the deliberate exception (K47). Its dtype rule: the lowest floating precision among the data and every weight
  given (K40); the inverse dual-jet converters follow it (K53).
- The rule for `y` and the weights is enforced wherever the object is read, the engine or not, by the same reader
  (K62); stated once in `packing` with the same words on both layouts (K5 commit).
- The transposes take `c` (M4), typed `P*⊗V_i` (probe), `P*` (apply), `ℝ` (entries). Signature comments carry
  algebraic types in Unicode, identifiers stay ASCII (M11). The tangent transposes return `X*` inside a
  `T3Tangent` container (M25; a known pun, left).
- The block sums `r_block_sumsq`, `y_block_sumsq` are weighted; the display's ratio is `||ω r_b|| / ||ω y_b||`;
  validation cells use the validation batch's own weight (M3, M21).

**Forms and types (K2, K92).**
- `form_of`: a tuple or list is ragged, one array is packed ("the container is the form").
- `RaggedOrPacked = typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)` in `backend/common.py` is the
  one named type: "the form passed is the form returned". An object merely held in either form is annotated with
  the union written out, `typ.Union[typ.Sequence[NDArray], NDArray]`; no alias (K92). The ragged entries index is
  annotated `typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]]` (K103 (b), K109).
- Exception rule for the sampling layer: a wrong container is a `TypeError`; a wrong count, shape, size or dtype a
  `ValueError` (K85 (c)). "Not an array at all" where one array is due is a `TypeError`; a 0-d array a `ValueError`
  (K152 (3)); on the ragged layer a number among a sequence's members is read as a 0-d array, so its error is a
  `ValueError` (K89, K168), while `None`, a string, a list or a tuple as a sample member is a `TypeError` (K176 O4,
  K179, K182 (2)).
- Every refusal names its fix (a function to call) and the fix is run in tests (K97, K157).

**One form per layer (K3 to K5).**
- Ragged layer: sequences only. The entries index is numpy's multi-index: `d` integer arrays (or ints, or nested
  integer lists) of one shape `W`; `x.entries(idx) == x.to_dense()[idx]`; no broadcasting between members; bool
  members refused; one `(d,)+W` array refused naming `tuple(index)` (K3 commit, K96).
- Uniform backend: packed only; a ragged object is refused naming `packing.pack_vectors` / `pack_index` with the
  frame's padded width (K5 commit). Public readers `sampling_variables.frame_shape`, `frame_stack_shape`,
  `frame_padded_width(frame) -> int` (K145).
- Uniform frontend: `PackedVectors` only (`PackedVectors.pack(vectors, N=...)`, `.unpack()`, `.array`,
  `.mode_sizes`, `.d`, `.N`, `.allclose` returning a 0-d bool array under `jit`, `.corewise_equal` returning a
  Python bool; a jax pytree with static mode sizes) (K117, K124). The uniform entries index stays one `(d,)+W`
  array; a tuple is refused naming the backend's `packing.pack_index` (K120). A `PackedVectors` where the ragged
  form is due is told its `.unpack()` is the ragged form (K134, O5).
- The frontend `LeastSquaresBatch` has `pack(N=...)` (no `N`: the largest member width, K124) and a public
  `unpack()` (K120, K121); `local_model` and the optimizers refuse the wrong batch type or form at entry, before
  any work, type before kind (K133).
- G1 precondition, stated not enforced: a bare packed array built for other mode sizes at the same `N` is accepted
  by the backend and read wrongly; the frontend's `PackedVectors` closes it (K141, K142 (g)).
- The 2026.5.0 old call form still runs on both layers, packed samples on a uniform start included, with the same
  fitted tensors (K118 (a), K121); P17 removes the translation (K73).

**Helpers and protocols (K6).** One kind per function (G3): `probe_/apply_derivatives_to_taylor`,
`probe_/apply_taylor_to_derivatives`, `probe_/apply_/entries_data_block_norms`, `probe_/apply_rescale_direction`,
`probe_/apply_rescale_coordinates` (backend and `fitting`). `order` stays in the coordinate rescalings for one
signature across the family; `apply_rescale_coordinates` returns `y` as given (K161 O2, O3). The geometry member
`aligned_padded_frame` returns `(frame, centers, movements, seconds)` always and takes `timing` always; another
length is a `ValueError` naming the protocol, a list a `TypeError` (K161 O1, K162).

**Padding and junk (as amended after K7).**
- At the doors the engine, the oracle's own sums and `ut3_unscale_coordinates` select every input by its mask
  (`where(mask, x, 0)`) before the cast and every output on exit (K5); so in sampling the padding of data may hold
  anything, `inf` and `nan` included. The rest of the uniform layer multiplies by masks and requires finite core
  padding (`docs/uniform_equivalence_contract.md`). **Which mechanism should rule is an open question, the
  maintainer's** (`dev/OPEN_QUESTION_masking_mechanism.md`, K219, K220). Until answered new code uses its module's
  existing mechanism (fixes A and B use products, K222).
- The principle of G2 survives as guidance, not a rule: `docs/contributor/padding_zeroing_guidelines.md` (K208 to
  K216, K220; mechanism-neutral). Its considerations: generous to inputs, strict to outputs (a principle); per
  argument, a **holder** hands back what it holds as is, a **transformer** returns a zeroed result; what is
  "carried" is what the function's contract promises to hand back as the same thing and what downstream use
  depends on being the same (K191, K198); the contract and the practical question ("what would break?") outweigh
  "made or carried"; cost weighed against the function and against what will be done with the result (K209,
  K216); when unsure, ask what a wrong choice costs: a keyword if a wrong choice can hurt, leave it if not (K210,
  K211); reading is not returning: no real value may depend on the padding (near absolute, K208); borderline cases
  may go either way (K216).
- Concrete outcomes: `ut3_unscale_coordinates` zeroes its TT cores too (K198, firm); a tangent's `project` returns
  zeroed variations with the *given frame object* (K191, K203); `retract`, `to_ut3`, tensor `+`, `-`, `sum_stack`,
  `squash_tails` and the TT orthogonalization return zero padding (K203, K222); the engine's `'w'` echo and held
  variables are returned as cleaned copies (K199, tentative); `model.batch` and the frontend batch's `take` hold
  what the caller gave (K200, K205); uniform random constructors take `zero_padding: bool = True` (K212, K221).
- Tests: the registry enumerates the public uniform sampling surface (a new name without a case fails) plus a
  hand-listed set of frontend entries; each row runs clean and junk padding, real parts bitwise equal, output
  padding zero where named; the four shared helpers are hostile by default with `junk=` to opt out (K178, K181).

**Equality and frames (K7 and after).**
- The `LocalModel` same-frame guard on a uniform point compares supercore shapes, mode sizes and rank masks always
  (structural, every safety mode, under `jit`), and the masked frames numerically in safe mode (K180, K184).
- Corewise comparing and reducing functions take an optional `mask=`; uniform `corewise_equal` compares real slots
  only; `utv_corewise_inner` selects (K190).
- `allclose` everywhere has the symmetric reference `atol + rtol*max(norms)` and a safety-aware default `rtol`
  (the 2026.2.0 ruling); a test forbids a method defined twice in a class (K192, K197).
- `local_model(frame=F)` keeps the caller's frame object (seeded into the cached `frame` property; after a pytree
  round trip derived again) (K201, K202).

**Other standing policies.** `adam` on a manifold geometry runs with a warning that it is ill-advised and
unsupported, the reason given in the mathematics, no figure (K125). `vmap` of ragged objects is supported only on
jax newer than 0.4.30; the library's own stacks are the recommended way to batch; the new pytree classes tolerate
jax's placeholder leaves through `backend.common._rebuilt` (K128, K131). The `typ.Any` audit belongs to the start
of the matcher arc (K146). Docs steps of a gate run on a copy made from the commit (K172).

## 4. Decisions

### 4.1 Who saw what

- **M:** the maintainer reviewed the whole log on 2026-11-24. He raised no objection to M1 to M6, M8, M9, M12,
  M14, M15, M17, M21, M23, M13 (a) to (c); ruled explicitly on M11, M16, M18, M19, M20, M22, M24, M25; M7, M10,
  M13 (d), M13 (e) were overtaken by the packing rulings. **M13 (f) is not mentioned** in his review.
- **K1 to K41:** covered by one blanket sentence on resuming, 2026-11-30: "The decisions are fine." Not ruled one
  by one.
- **K42 to K222:** the maintainer ruled himself only where his words are quoted (K, after K72; K92, K109, K117,
  K119, K120, K125, K128, K129, K136, K145, K146, K177, K178, K183, K189 to K191, K193, K194, K198 to K200, K204,
  K207 to K214, K216 to K220). A few were "told to him" with no recorded answer (K128's reading for K4, K160, K201's
  idiom). **The rest he never reviewed.** The log was to be discussed "after the entire arc is complete" (K,
  header); K146 says the end-of-arc discussion "still holds: the decision log"; K195 began a discussion of process
  instead, and K204 (4) moved it to another session. No entry-by-entry review of K42 to K188 is recorded.
- K195 (the maintainer, 2026-12-05): "This log is itself part of what he describes: its entries record what was
  decided and rarely the purpose and the limit; an entry is not thereby a hard constraint."

### 4.2 The M arc

| source | decision | who | firm | purpose / limit | in force? |
|---|---|---|---|---|---|
| M1 to M5 | Spelling `F_in_i`; shape spelling rule (sizes vs groups); test ring renamed; `J`-guard and literal-scan floor; baseline from a `git archive` `-v` run | orchestrator | not recorded (no objection 11-24) | M0 hygiene | yes |
| M6, M8, M9, M12 | `_with_K` to M2; batch's `data_metric` raises on block weights until M2; dual-jet converters leave `t3toolbox.fitting`; law helper named `tests/_typing_laws.py` | orchestrator | not recorded (no objection) | | yes (M8 moot after K1) |
| M7, M10, M13 (d), M13 (e) | Packed `r` with ragged weight raises; exact mode count, weight axes 1 or `r`'s size; checkers accept a `d`-leading array; `check_batch` gains `stack_shape` | orchestrator | n/a | | overtaken by `PACKING_REFACTOR.md` |
| M11 | Algebraic types in Unicode in comments, identifiers ASCII | orchestrator; Nick agreed 11-24 | not recorded | readable types | yes |
| M13 (a) to (c) | Engine checks `y`/ω structurally against `z`; probe `y` always masked on uniform; `f_resolution` and `y_block_sumsq` over `z`'s shape | agent (implementer), verified by reviewer, adopted by orchestrator | not recorded (no objection) | close silent misreads | yes (refined by K1) |
| M13 (f) | "Weight's shape" wording fixed | orchestrator | not recorded | | **never put to Nick** |
| M14, M15, M17 | M2 gate (bitwise / rounding keys); reference module in scope; implementers rotated | orchestrator | not recorded (no objection) | | yes |
| M16 | A side branch may be knowingly wrong between parts | orchestrator; Nick: "it is acceptable for a side branch to be temporarily wrong during wip, as long as it is correct at the end." (11-24) | not recorded | | yes |
| M18 | `take` raises on a data-space object with missing or wrong `W` axes | orchestrator; Nick: "keep the raise" (11-24) | not recorded | guards consistency (a refused batch would run under `mc_sgd`/`adam`) | yes |
| M19 | Battery's `mc_sgd` runs re-seeded (knife-edge rule: change the run, not the tolerance) | orchestrator; Nick: "Trying to keep all optimization steps bitwise is an admirable goal but not strictly necessary." (11-24) | not recorded | where bitwise is unavailable, assess correctness otherwise | yes |
| M20 | `format_newton_iter`'s released `obj_unweighted` removed, no shim | orchestrator; Nick "accepted" | not recorded | P19 upgrade note | yes |
| M21 | Display validation cells use `val_batch`'s own weight | orchestrator | not recorded (no objection) | | yes |
| M22 | `frame_stack_shape` kept private as a new public name is Nick's | orchestrator; Nick: "make it public" (11-24) | not recorded | | done in K2 (checked in code) |
| M24, M25 | M4 and M5 built without a design review | orchestrator; Nick: "acceptable here; judgement in future. Comments are important ... When in doubt, do the review." | not recorded | scripted comment edits have broken ASCII diagrams and aligned comments | yes, as guidance |
| M25 | Types per argument line; `X` for corewise point; tangent transposes return `X*` in a `T3Tangent` | orchestrator; Nick: the container pun "left as it is for now" | tentative ("for now") | | yes, open |

### 4.3 K: process decisions (standing rules of how slices were run)

| source | decision | who | firm | purpose / limit | in force? |
|---|---|---|---|---|---|
| K, header | Orchestrator uses judgement, pauses for big decisions, logs all, discusses after the arc | Nick, his own words (2026-11-25) | not recorded | | discussion never held (§4.1) |
| K1 | `K_BRIEF.md` replaces `BRIEF.md`'s "do not decide" with agents' judgement, recorded | orchestrator | not recorded (blanket ok) | | superseded by the process session (`dev/PROCESS_HANDOFF.md`) |
| K2, K12, K28, K45 | Every slice has a reviewed plan phase, small ones too; every rewritten docstring written in full and reviewed before the build; "a docstring describes the tree of its own part" (transitional sentences, K51 (b)) | orchestrator (K12 cites Nick's M24/M25 words) | not recorded | rigour of texts | **REVISIT** (b): heavy machinery; Nick's critique K195 and his "no sub-slices or extra machinery" (K189) |
| K3 | The orchestrator relays and rules; never edits library or tests | orchestrator, consistent with Nick's standing rule | not recorded | | yes (handoff §0) |
| K4, K5, K95, K116, K141, K160, K175 | Design records numbered by round; the reviewer writes its own first look before seeing the note | orchestrator | not recorded | unanchored review | in force for K only; process under review |
| K16, K19, K37 | One `-v` suite run serves the gate and the tally; reviewer checks no file written after the run started | orchestrator | not recorded | spare 40-minute runs | yes |
| K31, K46, K71 | Build on a side branch, one commit per part, squash at the end; unreviewed work backed up on the remote without a commit | orchestrator; Nick wanted nothing only on the laptop (K31) | not recorded | | yes |
| K33 | Prose is not re-flowed incidentally | orchestrator | not recorded | diffs show the change | yes |
| K54, K81, K139, K140 | A run is evidence whoever starts it; the orchestrator may make a mechanical run a reviewer could not finish | orchestrator | not recorded | the judgement is not delegated | yes |
| K56, K137 | A reviewer starts long runs first, detached; says before starting what it cannot examine | orchestrator (lesson) | not recorded | agents' context runs out at the end | yes |
| K57 | Gate's pages step runs each page alone; CI's identical step left as is | orchestrator | not recorded | `python -m doctest a b c` stops at the first failing file | CI part open (§5) |
| K68 | Site lists produced by a scan, not by hand | orchestrator | not recorded | hand lists were incomplete three times | yes |
| K98, K106, K124, K143, K162, K181 | Parts T (tests first on the unchanged library) / A / S / R, each built as step scripts on a scratch copy | agents' proposals, accepted by orchestrator | not recorded | no red middle; reproducible build | **REVISIT** (b): K195, "a task he expected to take a few slices of a few hours each taking a week" |
| K138, K159, K172 | Stage files by name; another session's untracked files left alone; docs steps always on a copy of the commit | orchestrator, after Nick's notices (12-03, 12-04) | not recorded | | yes |
| K140 | Long runs through the harness's background mode, which notifies (a `nohup` run left the arc idle 35 minutes) | orchestrator (own mistake) | not recorded | | yes |
| K155 | A reach claim is settled by a trace before it is ruled on | orchestrator (own mistake in K154) | not recorded | | yes |
| K204 (2) | "you can use judgement about when to use a reviewer and when not to" (rest of that session) | Nick, his own words (12-05) | not recorded; scoped to that session | | lapsed with the session |

### 4.4 K: design and interface decisions, K0 to K7

| source | decision | who | firm | purpose / limit | in force? |
|---|---|---|---|---|---|
| K8, K18 | Three scan floors lowered (100 to 60 twice; 400 to 150) | orchestrator | not recorded | guard against a scan finding nothing; every string still checked | yes |
| K13, K14 | No permanent test of frozen export lists; dead names removed from `api_reference.rst` (incl. six P16 left) | agent proposal / orchestrator | not recorded | | yes |
| K22 | `flat_draw(batch, batch_size)` drops `oracle` (a public backend signature; `flat_draw` was released) | orchestrator | not recorded (blanket ok) | | yes; P19 note (K80) |
| K23 | Guards on a second batch (kind, order) arrive with the move of the kind | orchestrator | not recorded | the "pure refactor" would change a reading silently | yes |
| K24 | No sentinel default to make the old two-argument batch "fail on its kind" | orchestrator | not recorded | a default would make the signature lie | yes |
| K25, K58 | `t3toolbox.fitting` re-exports the renamed helpers and the six two-weight names | orchestrator (plan's names) | not recorded | a fit needs no backend import | yes |
| K29, K85 (a) | Three public full-weight checkers `check_{probe,apply,entries}_full_weight`; none for `c`, `r`, `z`, block weight | orchestrator; Nick delegated: "I'm ambivalent ... You can use your judgement." (11-30) | not recorded | completeness | yes |
| K34, K77, K79 | Implementers may tighten `typ.Any`s on signatures their slice touches; K1 cut its own 83 to 67 | orchestrator, from Nick's audit request | not recorded | | **REVISIT** (d): Nick asked for an audit at the end, later moved to the matcher arc (K146); per-slice tightening was the orchestrator's extension |
| K40, K47, K53 | `_metric` is the single place weights are squared; dtype = lowest floating precision of data and weights; inverse converters follow it (integer jet gives float: a recorded departure) | orchestrator on agents' findings | not recorded | one rule for everything applying or undoing `M` | yes |
| K48, K60, K67 | Two behaviour changes in `prepare_*` accepted; aliasing: fixed where a text promises a new array, else "the result may be the input itself or a view of it" | orchestrator | not recorded | copying unchanged data costs memory | yes |
| K62 | The rule of `y` and the weights is enforced wherever the object is read without the engine, by the same reader | agent (builder), accepted | not recorded | oracle paths that skip the engine misread silently | yes |
| K64, K85 (b) | The shape rule stated once: core moved verbatim to `packing` in K2; engine and block weight later | orchestrator / implementer | not recorded | no drift | yes (K5; block-weight duplicate gone, checked in code) |
| K73 | The old form's packed probe data on a uniform start is restored 2026.5.0 behaviour | reviewer's check, orchestrator | not recorded | | yes |
| K, after K72 | Name of the form-preserving `TypeVar`: `RaggedOrPacked` | Nick, his own words (12-01): first "RaggedOrPackedArrays", an hour later "Changed my mind. Go with RaggedOrPacked." | not recorded | the user must understand the type at a glance | yes |
| K85 (c) | One exception rule: wrong container `TypeError`; wrong count, shape, size, dtype `ValueError` | orchestrator (settles K53, K78) | not recorded | | **REVISIT** (d), (b): a library-wide convention set without the maintainer; drove refusal tables of 150 to 388 rows |
| K85 (d) to (f), K89, K93 | Parameter names (`y`, `full_weight`, `vectors`, `sample`); checkers require array members, numbers and numpy scalars read as 0-d arrays; `np.bool_` admitted | orchestrator | not recorded | | yes |
| K86, K92 | No alias for the union; `RaggedOrPacked` the only named type; a slice writes the union only on signatures it changes; rest to the `typ.Any` audit | Nick, his own words (12-01): "I lean towards option C. For the union, we can spell out the exact type in the function signature." Scope and "Claude's reading of 'exact'": orchestrator | Nick: not recorded (worded as a lean); scope: not recorded | reader need not look up a definition | yes; **REVISIT** (d): the reading "each site writes the type that is exactly true" became "the maintainer's rule" (K157) and produced long annotations |
| K96, K97, K102 | Every ragged index reader goes through `packing._require_index_members`; dense reference states the rule in its own lines; held `c` as one array is a `TypeError` naming `unpack_vectors`; batch refuses a sample of neither form | orchestrator on reviewers' findings | not recorded | an accidental `asarray` was the only guard | yes |
| K97, K103 (e) | Each of the 18 ragged sampling functions refuses a uniform object naming its twin, with a `See Also` entry | orchestrator | not recorded | | yes |
| K103 (b), K109 | The ragged entries index's long exact annotation; examples of every main way to ask for entries | Nick, his own words (12-01 23:55): "Long is fine. Let's make sure we have examples that illustrate all the main ways of asking for entries." (Claude had recommended the short form) | not recorded | | yes |
| K106, K112 | The uniform dtype check is not widened to bools mixed with ints; no leaf scan on the ragged side either | orchestrator | not recorded | numpy promotes before the dtype is read | yes; P19 notes |
| K114 | Refusal rows by numpy version (uneven nested lists); the page does not describe how numpy reads a list | orchestrator on reviewer | not recorded | | yes |
| K117 | `PackedVectors` has `d`, `N`, `allclose`, `corewise_equal` | Nick, his own words (12-02 09:30): "Yes" | not recorded | equality rule for every runtime class | yes |
| K118 (b), (c) | Until K5, texts promise only finite junk; what the frontend batch's `data_metric` returns is selected so that "every `PackedVectors` the library returns has zero padding" | orchestrator | not recorded | G2 | **REVISIT** (c): one of the statements of "junk in, clean out" later read too literally (K191, K194, K195) |
| K120 | The uniform `ux.entries` refusal names the backend's `packing.pack_index` | Nick, his own words (12-02 22:43): "Backend packing function" | not recorded | | yes (departs from the plan's test "a uniform fit names no backend module", K116) |
| K120, K121 | The frontend batch gets a public `unpack()` | Nick: "I lean towards adding a public unpack. But I could be convinced otherwise", then "Ok sounds good. Agree to add it." (12-02) | not recorded | the refusal names one fix; a round-trip law | yes |
| K122, K123, K125 | Adam's manifold difference is not a bug (unstable under rounding in 2026.5.0 itself); allowed, warned "ill-advised and unsupported", no behaviour change | investigation by an agent; judgement by orchestrator; Nick: "I recommend we allow the user to use adam on the manifold ... but warn them that it is ill-advised and un-supported." (12-02 23:10) | not recorded | | yes |
| K124 | `PackedVectors.allclose` returns a 0-d bool array, runs under `jit`; `corewise_equal` a Python bool | orchestrator | not recorded | one behaviour for `allclose` | yes |
| K126 | `prepare_batch` and `_setup` take a required `who`; the backend `adam` gets a docstring sentence, no warning | orchestrator on builder | not recorded | backend cannot see a manifold geometry | yes |
| K127, K131 | The new pytree classes skip validation only for jax's placeholder leaves (a bare `object()`, or a class named `PytreeLeaf`, read by name) via `backend.common._rebuilt` | orchestrator on reviewers | not recorded; "told to him" (K128), no answer | jax's docs ask it of custom pytrees | **REVISIT** (a), (b): Nick (12-03 01:25): "Vmap is nice-to-have if it works, but not worth bending over backwards to support." |
| K128 | Old pytree classes not repaired for `vmap` on jax 0.4.30 | Nick, his own words (12-03 01:25) | not recorded | | yes |
| K129 | The repair goes on the Part 3 list | Nick: "Please make a note of this in the list of things to consider for Part 3." | not recorded | | yes (`dev/HANDOFF.md` backlog) |
| K133, K134 | Batch type checked before kind; dead padding selection removed from `LocalModel`; the O5 helper names `.unpack()` (recognises the class by type name); the old call form refuses a `PackedVectors` | orchestrator | not recorded | old form kept, not widened | yes |
| K142 (a) | `ut3_unscale_coordinates` selects its TT supercore's padding too: "exact zero in every output's padding has no exception" | orchestrator | not recorded | G2 | outcome confirmed firm by Nick (K198); the **"no exception"** reading: **REVISIT** (c) |
| K142 (b) to (g), K147 | Rounding allowed only on measured keys; junk run twice always-on, full matrix in slow tier; program-size gate permanent; `pack_batch` refuses a packed batch; G1 stated as precondition; `'w'` selected on exit for every kind | orchestrator / builder | not recorded | | yes (`'w'`: tentatively kept, K199) |
| K141 to K143, K149, K151 | Selection masking (`where`) at the doors, before the cast; masks read as bool on the host | plan (`PACKING_PLAN.md` §1.3, "ruled, 2026-11-25") built by orchestrator and agents | not recorded here | `0 * inf = nan` | **REVISIT** (a), (c): Nick (12-05): "The selection rule from K5 cuts against the main way masking has been done for a long time. That said, it does deal with nans correctly." Open question |
| K144, K145 | The seed route for `c` is its own slice between K7 and P17; `sampling_variables.frame_padded_width(frame) -> int` | Nick, his own words (12-03 18:08): "Let's plan it as a slice after K7 and before P17, as recommended. Also, yes to the name frame_padded_width." | not recorded | | yes (slice not started) |
| K146 | `typ.Any` audit moves to the start of the matcher arc; P19 fixes only what is stale in the two signature-convention pages | Nick (his other session, `DECISIONS.md` ruling 18) | not recorded here | | yes |
| K152 (3), K168 | A Python float as the one-array sample is a `TypeError`; a number among a ragged sample's members a `ValueError` | orchestrator / reviewer | not recorded | two readings reconciled in K168 | yes |
| K154, K155 | The dropped core-by-core branch stays dropped; a store given as a sequence is left to numpy until K7 | orchestrator (K154 withdrawn) | not recorded | | superseded by K7's store refusal |
| K157, K158 | Annotations of `y` and the full weight admit a number where a number runs ("the type written is exactly true") | orchestrator ("the maintainer's rule") | not recorded | | **REVISIT** (d): extension of K92 attributed to Nick |
| K160, K161, K162 | `aligned_padded_frame` member: four elements always, `timing` always; no wrapper; length error `ValueError`, list `TypeError` | plan's ruling; refusal design by orchestrator; told to Nick "unless he says otherwise", then corrected (members already broken since P16) | not recorded | | yes; **REVISIT** (d): a released extension protocol changed with no recorded answer |
| K161 O2, O3 | All refusals beyond the plan's accepted; `order` kept in rescalings; `apply_rescale_coordinates` returns `y` as given | orchestrator after reviewer | not recorded | | yes |
| K163, K165, K167 | Part bars; label renames in `test_dispatch.py`; examples' comments renamed with the call lines | orchestrator | not recorded | | yes |
| K175 to K177 | A `conftest.py` plugin wrapping the library in every test run to inject junk; "classify every module" | designer, reviewer and orchestrator recommended | withdrawn | | **REVISIT** (c): withdrawn. Nick (12-05 03:55): "This feels like an overly complicated solution which arises when trying too hard to satisfy mis-specified constraints ..." Orchestrator: "I let a proxy become the goal" and passed on a number measured with the dedicated tests switched off |
| K177, K178 | The lean K7: one registry test, hostile shared helpers with opt-out, the rule in the testing page | orchestrator recommended; Nick (12-05 04:20): "This sounds about right." | not recorded | the goal is small | yes |
| K176 O2, K182 (3) | A frame's stores refused by container on both layers (a generator too) | orchestrator | not recorded | | yes |
| K176 O4, K179, K182 (2) | `None`, string, list members of a sample refused (`TypeError`) on rescalings, backend faces, engine and oracle sums alike | orchestrator | not recorded | one verdict whatever is asked | yes |
| K180, K182 (1), K184 | Same-frame guard: rank-mask, shape and mode-size differences are structural, refused in every mode and under `jit`; real-slot values numerical in safe mode | reviewer's judgement accepted by orchestrator (after Nick's K178) | not recorded | the masks are the ranks | **REVISIT** (d): changes a released safety contract (the guard was documented as numerical and skipped under `unsafe()`/trace); docs still say the old (K185) |
| K183 | Pause after K7 | Nick, his own words (12-05 05:21) | not recorded | | done |

### 4.5 After K7 (2026-12-05): the small pieces

| source | decision | who | firm | purpose / limit | in force? |
|---|---|---|---|---|---|
| K189 | Corewise `mask=` mini-arc, light, no sub-slices; plan shown first | Nick, his own words: "This should be very simple light edits and not require sub-slices or extra machinery." | not recorded | | done |
| K189 | "His rule for padding": a function that returns something returns zero padding; a holder keeps the user's junk | Nick | not recorded | | **REVISIT** (c): refined in K191, recast as a principle "not a rule" in K208; superseded by the guidelines page |
| K190 | J1: uniform `corewise_equal` compares real slots only; J2: `utv_corewise_inner` selects (option B) | Nick: "J1: Yes, compare real slots only. J2: Option B." | not recorded | | yes; P19 note |
| K191 | New things in an output have zero padding; what is carried is returned untouched; `project` returns the given frame object | Nick, his own words (12-05 12:45) | not recorded | "The projected tangent vector would then be useless for downstream tasks in their tangent space" | yes; corrected the registry's known-gap fix text (K186) which would have zeroed the frame (**REVISIT** (c), narrowly avoided) |
| K192, K193, K197 | Delete the three older `allclose` definitions; test that no class defines a method twice | orchestrator recommended; Nick: "Yes, do it as a small fix after the mini-arc." | not recorded | | done |
| K198 | `ut3_unscale_coordinates` rightly zeroes its TT cores; "carried" means what the contract hands back as the same thing | Nick, his own words (12-05 16:15) | **firm** | his two tests: the contract; what would break | yes |
| K199 | Engine's `'w'` echo and held variables left as zeroed copies | Nick: "the preference is weak, and the decision may be reversed later with little fanfare" | **tentative** | not to be quoted as binding | yes, tentatively |
| K199 | A frame given to the local model is kept as the caller's object; known-gap rows name the fix by his rule | Nick: "not so confident in it as to make it a hard rule" | medium | not to be quoted as binding | done (K202) |
| K200, K203 | Fix the padding gaps now: corewise `retract`, `project` (variations only), `to_ut3`; `take` left | Nick: "Yes, fix the padding gaps now as a small fix." | not recorded | | done |
| K201 | Local model's frame by seeding the cached property (write into `__dict__`), without going back to Nick | orchestrator; Nick told the idiom | not recorded | no new field (P16 rejected a stored frame) | yes |
| K204 (1), K206 | `UNIFORM_COREWISE.randn` zero padding | Nick: "at the next available convenience" | not recorded | | done |
| K204 (3), K205 | `model.batch` left (a holder) | Nick's lean; orchestrator's determination | tentative ("A lean, not a rule") | | yes |
| K207, K211, K212, K221 | `zero_padding: bool = True` on uniform random constructors of tangents and variations (`UT3Variations.randn`/`randn_like` and the uniform manifold, corewise and shared geometries' `randn`/`randn_like`); ragged geometries take none | Nick (name 12-05 19:54; scope: "I agree with both recommendations ... Medium confidence. Not precedent.") | medium; not precedent | restore tests that took junk from `randn` | yes |
| K208 to K211, K213 | Zeroing guidelines page: principles and exemplars, not rules; cost; keyword when a wrong choice can hurt, leave it when it cannot | Nick, his own words (19:36 to 19:54); orchestrator added "reading is not returning" and "carried = same object" | not recorded | guidance for agents and humans | yes |
| K214 to K216 | Validated once by a context-free agent; adding two tensors: zero; adding two tangents: the agent's answer stands; page not tuned to reproduce ours | Nick (20:10, 20:17): "If we try too hard to make the agents match our decisions in borderline cases, we are trading lower variance for higher bias." | not recorded | | yes |
| K218 | No new cases or precedent in the guidance page unless a strong reason is stated | Nick, his own words (20:28) | **firm** | length costs; keep the validated bias/variance | yes |
| K219, K222 | Fix A (two finite-junk reads) and B (sure cases of made results with junk); leans left; fixes use the module's existing product masks | Nick: "Fix A, B"; mechanism: "This requires further thought." | not recorded | hold whichever way the mechanism goes | done |
| K220 | Guidelines page made mechanism-neutral; `dev/OPEN_QUESTION_masking_mechanism.md` opened | Nick: "Update the page to mechanism-neutral words ... and list this as an open issue in dev" | not recorded | the page had said "never a multiply" ahead of his decision | yes |

### 4.6 Routine entries, grouped

- K6, K7: push timing and disk space at the start.
- K9 to K11, K13: test mechanics of the K0 deletion (negative controls replaced, a test helper keyword kept,
  a control deleted with its kernel).
- K15, K30, K93, K99, K105, K124, K143, K162, K181: design approvals and their round counts.
- K17, K20, K21, K35, K42, K44, K52, K55, K59, K71, K76, K90, K101, K104, K106 to K108, K112, K113, K126, K137,
  K148, K152, K156, K167: agent replacements and hand-overs (context exhausted).
- K26, K27, K36, K38, K39, K43, K50, K63, K65, K66, K70, K72, K74, K79, K88, K91, K100, K111, K130, K139, K150,
  K151, K153, K163, K164, K186: points from reviewers' preparations passed to builders; audits, mutants, missing
  test cells.
- K32, K37, K50, K69, K75, K82, K94, K111, K115, K132, K135, K140, K150, K153, K158, K166, K169, K174, K185,
  K187: parts approved and committed, with evidence.
- K49, K51, K97 (message words), K107, K110 (b), K173: wording of docstrings and refusal messages.
- K83, K188: summaries (K1 in numbers; K7's CI green).

## 5. Open items

Grouped by when they are scheduled. Each names its source.

**P17 (rewrites the examples and pages; removes the old call form's translation)**
1. Rename the test helper keyword `sum_over_probes` in `tests/_derivative_data.py` (about 60 call lines; still
   63 occurrences in `tests/`, checked) (K10).
2. When P17 removes the translation of the 2026.5.0 call form: a regression of that form introduced inside the
   refactor (packed probe data on a uniform start, refused from P16 to K1 part 3) went unseen because none of the
   19 pins taken before P16 used packed data; K4 pinned 2026.5.0's numbers for the old forms (K73, K118 (a), K121).
   What happens to those pins and to the released form is P17's to decide.

**The seed-route slice for `c` (between K7 and P17; with the small `from_t3` slice)**
3. Design and build the seed route (K144 to K146): 18 backend wrappers hold a transpose's or two-hole's `c` (type
   `Y`) in the engine's `Jp` or `r` slot (type `Y*`): 12 `HeldVariables(Jp=c)` and 6 `HeldVariables(r=c)` at
   `probing.py` 171, 355, 410; `apply.py` 216, 313, 365; `entries.py` 231, 332, 386; `utv_sampling.py` 128, 147,
   164; `ut3_sampling.py` 135, 169, 208, 265, 287, 307 (at `614676f9`; K5 rewrote the six uniform wrappers since,
   so the lines may have moved). The design must settle: the engine's public seed entry carrying a stack `K` (today
   only the private `_Jp.w_tilde`) and its name; a public way to turn a forward-order `c` (today `jets._flipped`);
   the six doctests and two examples passing `Jp` or `z` where `c` is due ("to decide with the orchestrator when we
   get to it", Nick via K146 (c)); the "one contract on a value" paragraph; whether holding `c` as `Jp` is then
   refused. Not yet checked: apply and entries kinds and the uniform layout on the seed route. Evidence: every
   wrapper bitwise what it returns today. Source of the finding: `dev/validator/FOR_THE_REFACTOR.md`, ruling 17.
4. The `from_t3` slice (M "Still pending"; `K_ORCHESTRATOR_HANDOFF.md` §1). Its content is not in this set.
5. Per the handoff, none of the remaining Part 1 slices is to start until the maintainer's new process exists
   (`K_ORCHESTRATOR_HANDOFF.md` §0; K204 (4)).

**P19 (the documentation slice: pages, release and upgrade notes, `CLAUDE.md`)**
6. Upgrade notes for released names: `flat_draw(batch, batch_size)` and the old call form (the only K1 changes to
   released names) (K22, K80); `ut3_operations.pack_vectors`/`unpack_vectors` (parameter renamed `mode_sizes`,
   stricter refusals, deleted in K5) (K87); `format_newton_iter`: "remove the fourth argument" (`obj_unweighted`;
   an old positional call passes silently) (M20); `residual=` becomes `c=`, positional calls unaffected, no shim
   (M24); the geometry member `aligned_padded_frame` returns four elements and takes `timing` (custom members of
   2026.5.0 returned two and are broken on the branch since P16) (K160, K161); `UT3Variations.randn`/`randn_like`
   now zero the padding by default (K221); `UNIFORM_COREWISE.project(v)` no longer returns `v` itself (K203);
   uniform `corewise_equal` reads real slots only (K190, K196); `local_model(frame=F)` keeps the caller's frame (one
   sentence, `carried_frame/LOOK.md`) (K202); adam on a manifold: warning reworded (K123, K125).
7. "Fixed" lines: the same-frame guard shipped unmasked since 2026.2.0, both halves (wrongly refused frames
   differing in padding in safe mode; wrongly accepted other rank masks in unsafe mode and under `jit`) (K179,
   K180); the three `allclose` methods now behave as the 2026.2.0 notes said (K197); `common.xcat` returning a
   tuple with an empty side is a fix (K94). A candidate the log does not mark for P19: a ragged mode wider than its
   width, dropped silently in 2026.5.0 by the uniform backend, is now refused ("for the maintainer's record", K141,
   K152).
8. Released behaviours now refused or read differently: `x.entries((True, 0, 1))` ran in 2026.5.0 (bool read as 1)
   and is refused after K3 (K100); a uniform bool mixed with ints is promoted by numpy before any check (closed by
   K4's refusal of a tuple; a note) (K106); a ragged member list mixing bools and ints is read as ints, as in
   2026.5.0, closed by no slice (K112).
9. Page fixes: add the new names to `docs/api_reference.rst` (K14); the `ω` wording in two lines of
   `t3toolbox/fitting.py` and in `backend/geometry.py` and `t3toolbox/optimizers.py` (K76, K80); the table in
   `docs/entries_apply_probe.md` §4 shows the transposes' old argument orders (K110); `docs/fitting_and_optimization.md:125`
   still calls the old call form's index a "(d,)+W integer grid" (K114); `docs/fitting_and_optimization.md:114`
   ratio sentence (M23); the plan's function-type table onto a page (M25); a sentence in
   `docs/batching_and_stacking.md` §7 that ragged `vmap` needs jax newer than 0.4.30 and the library's stacks are
   the recommended way (K128); `docs/numerical_contracts.md`'s row on `fitting.LocalModel` ("checked numerically")
   and two sentences of `docs/contributor/numerical_contract_catalog.md` state the old guard behaviour (K185); the
   engine's `'w'` echo's three docstrings (K199); `utv_to_ut3`'s docstring says the appended boundary mask slots
   are "FULL ones" where the code appends zeros (K203); about 80 short references on the touched modules' pages
   render unlinked, predating K4 (K136; P19 or a docs pass); stale content of the two signature-convention pages
   (grammar left to the matcher arc) (K146 (b)).
10. `CLAUDE.md`: its release command does not run the slow rows of `tests/test_sampling_uniform.py`, which
    `run_gate.sh` now does (K151); its open-questions list lacks `dev/OPEN_QUESTION_masking_mechanism.md` (K220;
    the handoff asks whether to add the pointer now or in P19).
11. Row E7's second ending (a probe kind's held `f` told about "an apply or entries c") was left "for K7 or P19"
    (K156, K157). `K7_DESIGN_NOTE.md` §2 lists "E7 to E9's words"; whether E7's ending was changed is not
    confirmed here.

**The matcher arc (between Part 1 and Part 2)**
12. The `typ.Any` audit of the sampling layer and what is downstream, `sampling_definitions` exempt (K, after K31;
    K146 (a)). Start from the handovers' lists (`K_BRIEF.md` §5) and the counts in K (after K31: 492 in the library
    at K0; after K41: 153 at the base, 532 on `k1-wip`, 242 new to the refactor outside the exempt module). Named
    cases: the batch's `sample`, `y`, weights (K34); 17 sites left by K92's scope rule (K89, K92); 67 left on K1's
    signatures (K79); `Jp_norm_sq_step`'s `Jp` also runs with a number (K158).
13. The grammar of the two signature-convention pages (K146 (b)).

**Part 2 (performance)**
14. The masking mechanism: multiply or select, and where (`dev/OPEN_QUESTION_masking_mechanism.md`; K219, K220).
    The maintainer's; touches traced masks and rank changes without recompiles. About forty public calls fail with
    `nan`/`inf` in core padding through the three product-masking functions; nothing is converted meanwhile.

**Part 3 / backlog**
15. Repair the existing pytree classes so `jax.vmap` works on jax 0.4.30 (on that jax,
    `jax.vmap(lambda y: y.norm())(x)` over a stacked `TuckerTensorTrain` fails); a bullet in `dev/HANDOFF.md`'s
    backlog (K127 to K129). Related, left: a wrong `in_axes` over a `PackedVectors` on the floor's jax surfaces as an
    `AttributeError` from its `repr` (K132).
16. A Riemannian adam with transported moments: new design work, "for the ledger of deferred items" (K123). Also
    noted: no battery of P12a or P16 ran adam on a manifold geometry against the release (K123).
17. `test_fitting::TestUniformLayerLocalModel::test_same_frame_guard` draws from the global random generator
    unseeded (K135).
18. The audit of the uniform retractions (named "the backlog's" in K176 O3; the corewise retraction was fixed in
    K203, the rest not recorded).
19. The survey's lean cases, left: scaling a tensor, the weights' `concatenate`/`kronecker`, `ut3_absorb_weights`,
    tying Tucker factors, one tangent helper (K219; list from `K_ORCHESTRATOR_HANDOFF.md` §0).

**Unscheduled (left as found, or awaiting the maintainer)**
20. CI's documentation-doctest step (`.github/workflows/tests.yaml:61-63`, still `python -m doctest $(ls ...)`,
    checked) stops at the first failing page, hiding later failures; flagged "for the maintainer's attention after
    the arc" (K57).
21. The end-of-arc discussion of K's decisions with the maintainer has not been held (K, header; K146; §4.1).
22. The sampling audit's decision 3 (corewise as point methods or as `COREWISE` tangent operations) and decision 4
    (the name "Hessian", `t3_inner_product_corewise_hessian`), kept pending by the maintainer (M "Still pending";
    still pending per `K_ORCHESTRATOR_HANDOFF.md` §1). Source: `SAMPLING_AUDIT.md`.
23. The tangent transposes return `X*` in a `T3Tangent` container: "left as it is for now" (M25).
24. Three questions left for the maintainer when the session closed (`K_ORCHESTRATOR_HANDOFF.md` §0): whether the
    tensor-addition row stays in the guidelines page (added before K218's discipline rule); the `CLAUDE.md` pointer
    (item 10); whether to run a second validation of the guidelines.
25. Deleting the side branches (`k1-wip` to `k7-wip`, `corewise-mask`, `allclose-fix`, `carried-frame`,
    `padding-gaps`, `randn-padding`, `randn-keyword`, `padding-ab`): part of the cleanup, his call (handoff §0).
26. Recorded, not changed: the batch's `take` does not itself refuse a `y` with a sample axis of 1 (K78); a sample
    with no jet axes has its `W` axis scaled as a jet axis, "not closable" without telling the function `len(W)`
    (K161); a `None` leaf in a mask tree is accepted silently and numpy's warning for `inf` in the padding is not
    silenced (K196); the frontend batch's `take` passes the caller's padding through (K186, K200).
27. A guidelines gap the validation agent named and K216 did not clearly address: which object to hand back when
    two operands' frames are equal but distinct (K215). By K218 the page changes only for a strong reason.
28. Possibly resolved, not confirmed here: K134 left "to K5 or K6" a `PackedVectors` given as the ragged apply or
    entries `c` or the old form's entries index (raw messages); K6 and K7 added `.unpack()` refusals elsewhere
    (commit messages), but these three cases are not named.
29. Standing caveat (by design): a bare packed array built for other mode sizes at the same `N` is accepted by the
    uniform backend and read wrongly; a stated precondition (K141, K142 (g)).

Resolved in this set (listed so they are not re-opened): K11 (`TestKpAtTTSlack` for apply and entries, K5 part T);
K29 (K85 (a)); K43, K72 (b) (selection before the cast, K5); K53, K78 (K85 (c)); K64 (block-weight duplicate gone,
checked); K94's `W = (0,)`, K153's three minors, K157's E8/E9 widths (K7, per `K7_DESIGN_NOTE.md` §2 and K7's
commit); K95 (b) (dead nested copies deleted in K6); K109's uniform examples (K4 commit); K154 store refusal (K7);
K176's corewise padding (K203); K201's `randn` (K206); K216's tensor `+` (K222); M22 `frame_stack_shape` public
(K2, checked).

## 6. Story material

- **Duration.** The M arc ran overnight, 2026-11-22 to 23 (six slices in about 14 hours). The K arc was planned on
  2026-11-25 and finished on 2026-12-05 11:53, with a four-day gap (11-26 to 11-30) and a 13-hour pause on 12-02.
  The maintainer expected "a few slices of a few hours each"; it took "a week" (K195).
- **Agent churn.** K1 alone used ten implementers and ten reviewers (K83); "an agent lasted about one part after its
  orientation" (K21, K83). K3 had four builders for part A (K113); K4's part R review needed a sixth reviewer
  (K137). Tokens: K0 about 2.0M, K1's first half about 3.6M (K41). Lesson repeated: reviewers ran out of context
  at the end, where the long runs are (K56, K137).
- **What the reviews caught** (K83): a dtype rule that would have silently turned float64 data to float32; an
  oracle path that never reaches the engine and would misread a weight; a returned block weight aliasing the
  caller's array; a regression of the released call form carried since P16; the gate's pages step stopping at the
  first failing page. Later: the uniform backend's released silent drop of wide modes (K141); the same-frame guard
  wrong since 2026.2.0 in both directions (K175, K180); three `allclose` methods dead since 2026.2.0 because newer
  definitions were added above older ones (K192).
- **The adam scare** (K122, K123, K125): a 3e-4 difference from 2026.5.0 turned out to be adam's instability under
  rounding in the release itself. The maintainer: "I don't think adam actually makes sense on the manifold because
  the entries of the representation have no meaning there." (2026-12-02)
- **The K7 turning point** (K175 to K178): a plan to wrap the library in every test run. The maintainer
  (2026-12-05): "This feels like an overly complicated solution which arises when trying too hard to satisfy
  mis-specified constraints ... Automatically preventing drift in the uniform layer padding is a small goal in the
  grand scheme of the library, but the proposed solution involves a complete restructuring of the way testing is
  done." The orchestrator conceded it had let a proxy become the goal and quoted a number measured with the
  dedicated tests switched off. The lean design took about 250 lines of note.
- **The carried frame** (K186, K191, K198): the registry's known-gap text would have zeroed a tangent's frame. The
  maintainer: "A user who asks for their tangent vector to be projected does not intend to get a new frame."
- **Process critique** (K195, 2026-12-05): "trying too hard to satisfy mis-specified constraints, rather than taking
  a look at the constraints themselves ... where the constraints came from; their spirit and limitations"; worse
  after a new agent or a compaction; tentative agreements recorded as hard decisions.
- **After the critique, light pieces:** the corewise mask took about three hours (K196), the `allclose` fix about
  forty minutes (K197); several pieces went without a reviewing agent (K202, K203, K221, K222).
- **On validation:** "If we try too hard to make the agents match our decisions in borderline cases, we are trading
  lower variance for higher bias." (2026-12-05, K216)
- **On history:** masks were once float arrays traced on device, unifying masking and weighting (K219; full quote
  in `dev/OPEN_QUESTION_masking_mechanism.md`).

## 7. Doubts

- **Who ruled selection masking.** `PACKING_PLAN.md` §1.3 says the engine masks "by selection ... (ruled,
  2026-11-25)"; on 2026-12-05 the maintainer says the K5 selection rule "cuts against the main way masking has been
  done" (K219). Whether he made the 11-25 ruling himself is outside this set; flagged, not judged.
- **The "junk in, clean out" rule.** Its statements in K (K118 (c), K142 (a) "has no exception", K147, the
  registry's known-gap fix in K186) read G2 as absolute; K191 and K198 recast it; K208 calls it a principle "and not
  a rule". The K4 commit message still states "What the library returns has zero padding" as a property.
- **"The decisions are fine" (11-30).** Its scope is not stated; I read it as covering K1 to K41.
- **K152 (3) vs K168.** A Python float is a `TypeError` where one array is due, but a number among a ragged
  sequence's members is a `ValueError`. K168 argues they do not conflict; a reader may still find them at odds.
- **"The maintainer's rule: the type written is exactly true" (K157, K158)** is the orchestrator's reading of K92
  ("spell out the exact type", about not aliasing a union), stated as his.
- **Stale pointers.** K208 names `dev/ZEROING_GUIDELINES_DRAFT.md`, which no longer exists (moved to
  `docs/contributor/padding_zeroing_guidelines.md`, K213). K144's line numbers are at `614676f9`, before K5 rewrote
  the uniform wrappers. K says "220 entries so far" in the handoff §0; the log has 222.
- **M13 (f)** was never put to the maintainer (§4.1).
- **E7's second ending** (item 11): K7's design covers "E7 to E9's words", but its commit message mentions only
  "two fixes name the frame's widths" (E8, E9); whether E7 changed is unknown.
- **The audit of the uniform retractions** (item 18): named as backlog in K176 O3; K203 fixed the corewise
  retraction only. Whether the manifold retractions were audited is not recorded.
