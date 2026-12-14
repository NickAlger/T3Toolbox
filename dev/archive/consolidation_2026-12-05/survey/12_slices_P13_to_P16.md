# Survey 12: the records of slices P13 to P16 (Part 1 of the graded-messages refactor)

Surveyor: an agent, 2026-12-05. Read-only survey of every file in `dev/graded_messages/implementation/` whose name
starts with `P13_`, `P13a_`, `P13b_`, `P14_`, `P14b_`, `P15_` or `P16_` (45 files). Paths without a folder are in
that folder. Handovers, design notes and design reviews were read in full; the review rounds and responses of P16
parts 2 to 4 were read for verdict, findings deferred or disputed, and decisions in passing (the maintainer's change
of depth, relayed mid-task); the earlier ones (P13 to P16 part 1) had already been read in full. The expected-red
lists were read for their headers and scanned. A few facts outside the set were checked in `LOG.md` (lines
1005 to 1345), in `git log`, and in the code, and are marked so.

**Vocabulary used below.**
- *Slice*: one reviewed unit of the refactor's Part 1 plan (`dev/graded_messages/PART1_PLAN.md`), named P0 to P20.
- *The engine*: `backend/sampling_variables.sampling_variables`, the one function that computes every sampling
  quantity (`f`, `g`, `JtJp`, `Kp`, ...) from a frame, a sample and a list of wanted names (`want`).
- *Held variables* (`held`, `HeldVariables`): intermediate engine results (`xi`, `mu`, `nu`, `eta`, `r`) passed back
  into a later engine call so it need not recompute them.
- *Jet*: a sample given as Taylor coefficients along a line or plane (`affine_jet(ww, pp)`); `order` is the jet shape,
  e.g. `(2,)` for coefficients 0..2 along one line, `(1, 1)` for a plane.
- *Taylor vs derivative convention*: the merged methods return Taylor coefficients `T_t`; the old `*_derivatives`
  methods returned derivatives `D_t = t! T_t`. `taylor_to_derivatives` multiplies slot `t` by `t!`.
- *Frame / centers*: a manifold point's orthogonal frame (`D, U, L, R`) and its "centers" `(Vc, Hc)`, the point's cores
  in the frame's doubled-rank representation.
- *Stacks*: `C` the frame stack (base points), `W` the sample stack, `K` the tangent stack.
- *Frame route vs point route* (P16, D9): the objective at a point read through its frame and centers (the model's
  `f`) or read at its raw cores (`point_objective`). Equal to rounding, rounded differently.
- *Expected red*: during P16 (built in parts on a side branch), the measured list of test ids allowed to fail between
  parts, each with its reason; the next part's reviewer judged regressions against it.
- *The translation*: a temporary decorator on the four frontend optimizers that accepts the 2026.5.0 call form
  (a kind string in the second position) and rebuilds the new call; P17 deletes it.
- *Gate*: the six-step local check (suite, module doctests, quickstart, page doctests, examples, Sphinx `-W`), plus
  the slow tier at a slice's end.
- *O-n, N-n, Dn*: numbered rulings of the plan's open-question list (O), the naming list (N), and P16's design
  decisions (D1 to D9).

## 1. Inventory

| Path | What it is | Dates | Status | Disposition |
| --- | --- | --- | --- | --- |
| `P13_DESIGN_NOTE.md` | Design of merged frontend sampling methods; P13a/P13b split proposed | 2026-11-21 | RECORD | ARCHIVE |
| `P13_DESIGN_REVIEW.md` | Design review; finding A (silent positional swap on probe transposes) | 2026-11-21 | RECORD | FOLD (finding A, CHANGELOG note) |
| `P13a_HANDOVER.md` | P13a built: merged signatures, six corewise methods, checks, finding A doctests | 2026-11-21 | RECORD | FOLD (CHANGELOG note) |
| `P13a_REVIEW_r1.md` | Review: sign off; two items carried to P13b | 2026-11-21 | RECORD | ARCHIVE |
| `P13b_HANDOVER.md` | P13b built: 24 `*_derivatives*` methods removed; `chunking.md` removed | 2026-11-21 | RECORD | FOLD (perf note, P19/P20 items) |
| `P13b_REVIEW_r1.md` | Review: sign off; helper conversion derived independently | 2026-11-21 | RECORD | ARCHIVE |
| `P14_DESIGN_NOTE.md` | Design of `LeastSquaresOracle`, `LeastSquaresBatch`, `take`, `pack_batch` | 2026-11-21 | RECORD | FOLD (oracle design) |
| `P14_DESIGN_REVIEW.md` | Review: `keep=`, frame reader name, both-directions rule, `f_resolution` order | 2026-11-21 | RECORD | ARCHIVE |
| `P14_HANDOVER.md` | P14 built: oracle, batch, `frame_form`, `keep=`, Oracle protocol | 2026-11-21 | SUPERSEDED in part by P14b (`keep=` gone) | FOLD (oracle definition) |
| `P14_REVIEW_r1.md` | Review: packed probe `y` padding read; float32 `eps`; `check_batch` ban | 2026-11-21 | RECORD | ARCHIVE |
| `P14_RESPONSE_r1.md` | Response: the three fixes | 2026-11-21 | RECORD | ARCHIVE |
| `P14_REVIEW_r2.md` | Review: sign off | 2026-11-21 | RECORD | ARCHIVE |
| `P14b_DESIGN_NOTE.md` | Design of `computed_names` replacing `keep=` | 2026-11-21 | RECORD | ARCHIVE |
| `P14b_HANDOVER.md` | P14b built: `computed_names`, `_closure_facts`, `frame_shape`; plan edits | 2026-11-21 | RECORD | FOLD (engine readers) |
| `P14b_REVIEW_r1.md` | Review: sign off | 2026-11-21 | RECORD | ARCHIVE |
| `P15_DESIGN_NOTE.md` | Design: backend geometry `frame(x)` returns `(frame, centers)` | 2026-11-21 | RECORD | ARCHIVE |
| `P15_HANDOVER.md` | P15 built; the "centers = 2d X" correction | 2026-11-21 | RECORD; §1/§4 on `aligned_padded_frame` SUPERSEDED by P14b §6 | FOLD (centers fact) |
| `P15_REVIEW_r1.md` | Review: surviving "equivalent" mutant is not equivalent (factor `2d`) | 2026-11-21 | RECORD | ARCHIVE |
| `P15_RESPONSE_r1.md` | Response: `TestPointNormSq`, docstrings corrected | 2026-11-21 | RECORD | ARCHIVE |
| `P15_REVIEW_r2.md` | Review: sign off | 2026-11-21 | RECORD | ARCHIVE |
| `P16_DESIGN_NOTE.md` | P16 design: four parts, D1 to D8, risk list | 2026-11-21 | RECORD | FOLD (design facts) |
| `P16_DESIGN_REVIEW.md` | Design review of D1 to D8; test additions; Part 2 notes | 2026-11-21 | RECORD | FOLD (§4 notes, unchecked doc items) |
| `P16_REVIEWER_HANDOFF.md` | Reviewer's handoff to part 4's reviewer; risk table; tools in `/tmp` | 2026-11-21 | RECORD (its scratch tools are not durable) | ARCHIVE |
| `P16_part1_HANDOVER.md` | Part 1 (geometry): corewise frame is the point; padded centers | 2026-11-21 | RECORD | FOLD (`from_t3` item; `Kp` re-sweep) |
| `P16_part1_REVIEW_r1.md` | Review: three should-fix (dispatch tests, red list, silent four-store frame) | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part1_RESPONSE_r1.md` | Response: `_require_frame_form`; measured red list | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part1_REVIEW_r2.md` | Review: four ids missing from the red list | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part1_EXPECTED_RED.txt` | 67 test ids red after part 1, with reasons | 2026-11-21 | DATA (obsolete) | ARCHIVE |
| `P16_part2_HANDOVER.md` | Part 2 (backend model, optimizers); D9; 36-case side-by-side table | 2026-11-21 | RECORD | FOLD (D9 invariant, radius tie, one-`y`) |
| `P16_part2_REVIEW_r1.md` | Review: not yet, on D9 only; (d) recommended and prototyped | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part2_RESPONSE_r1.md` | Response: D9 built as (d); route-independent test mechanisms | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part2_REVIEW_r2.md` | Review: sign off; floor-scale argument | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part2_EXPECTED_RED.txt` | 103 ids red after part 2 (13 display, 90 frontend) | 2026-11-21 | DATA (obsolete) | ARCHIVE |
| `P16_part3_HANDOVER.md` | Part 3 (display and record) | 2026-11-21 | RECORD | FOLD (CHANGELOG: diagnostics shape) |
| `P16_part3_REVIEW_r1.md` | Review: numerator and denominator on different batches | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part3_RESPONSE_r1.md` | Response: errors on the display's own batch | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part3_REVIEW_r2.md` | Review: sign off | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part3_EXPECTED_RED.txt` | 90 frontend ids red after part 3 | 2026-11-21 | DATA (obsolete) | ARCHIVE |
| `P16_part4_HANDOVER.md` | Part 4a (frontend library, translation); "in progress", context full | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part4a_REVIEW_r1.md` | Review of 4a: ten findings; translation vs pre-P16 library | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part4a_RESPONSE_r1.md` | Response: all ten ruled; decisions A to D named | 2026-11-21 | RECORD | FOLD (decision D) |
| `P16_part4a_REVIEW_r2.md` | Review: sign off; two tests handed to 4b | 2026-11-21 | RECORD | ARCHIVE |
| `P16_part4b_HANDOVER.md` | Part 4b: tests, translation tests, pages, examples; gate | 2026-11-21 | RECORD | FOLD (P17, P19, CHANGELOG lists) |
| `P16_part4b_REVIEW_r1.md` | Review: sign off; full suite green; three minor notes | 2026-11-21 | RECORD | FOLD (notes) |
| `P16_CI_FIX.md` | CI failure of a float32 test after the squash; test-only fix | 2026-11-21 | RECORD | ARCHIVE |

Pointers out of the set: scripts named in these records live in `dev/graded_messages/implementation/bench/`
(`p16_part2_side_by_side.py`, `p16_part4_frontend_side_by_side.py`, the slowdown benchmarks): TOOL, usable until P17
deletes the translation, and they need the pre-P16 library from `git archive 0acf7868 t3toolbox`. The reviewers'
scratch folders under `/tmp/claude-1000/...` (`reviewer2/`, `reviewer3/`, `cifix/`) are not durable.

## 2. What was done

All dates are 2026-11-21 (US Central time, per `git log`), from about 00:20 to 23:56; the data-metric work that
followed the pause starts 2026-11-22.

**P13: the frontend sampling methods** (design note at `df7422eb`, P12 complete).
- Design (`P13_DESIGN_NOTE.md`, `P13_DESIGN_REVIEW.md`): merge the frontend methods under rule N16 (sample, then what
  is applied, then `order=()`, then `sum_over_samples`); split into P13a (signatures, additive) and P13b (removals).
  The review raised finding A (section 4); the maintainer ruled it (commit `f827a784`).
- **P13a** (commit `986247bb`). `TuckerTensorTrain` (15 methods), `UniformTuckerTensorTrain` (12, no ambient
  transposes), `T3Tangent` and `UT3Tangent` (6 each) take the merged forms; new per tensor-train class:
  `{probe,apply,entries}_corewise_tangent` and `{...}_corewise_hessian`. `jets.check_sample` runs in every
  sample-taking method; `_check_core_directions` guards the direction form (`TypeError` naming `y.data`); `_as_index`
  (`np.asarray`) in all 13 entries entry points. 98 test calls rewritten by a parser-based rewriter
  (`sum_over_probes` became `sum_over_samples`; the old default `False` made explicit). New
  `tests/test_frontend_sampling.py`. Gate at `-n 2`: 1,835 passed, 90,480 subtests; 331 module doctests; 48 pages;
  14 examples; Sphinx 0 warnings. Review: one round, sign off, two items carried to P13b (all 13 entries methods in
  the nested-list test; a derivative-conversion test independent of `affine_jet`/`taylor_to_derivatives` that
  outlives P20).
- **P13b** (commit `d1a4335c`). The 24 `*_derivatives`, `*_derivatives_transpose`, `*_corewise_derivatives_transpose`
  methods removed from the four classes. 162 test calls moved onto a new test helper `tests/_derivative_data.py`
  (`dd.forward`, `dd.tangent_transpose`, `dd.corewise_transpose`: the merged method at the jet, then
  `taylor_to_derivatives`; transposes of `taylor_to_derivatives(c)`), verified against the old methods to 4.7e-16.
  Doctests of `optimizers.py`, `fitting.py` and two pages, and six examples' dense ground truth, moved to
  `taylor_to_derivatives(kind, (n,), X.<kind>(affine_jet(ww, pp), (n,)))`. `docs/chunking.md` deleted with its
  `design_notes.rst` entry and `:doc:` links. `TestTheDerivativeConversion` added. `tests/test_probe_derivatives.py`
  kept (it tests the old kernels, which stay until P20). Gate: 1,836 passed, 90,493 subtests; 315 module doctests;
  47 pages. Review: one round, sign off. Noted: `fit_hilbert_from_apply_derivatives.py` slowed from 5.8 s to about
  11 s.

**P14: the oracle and the batch** (design at `d1a4335c`; committed `ea20b9b0`).
- Built: public `frame_form(frame) -> (layout, call)` in the engine; an engine keyword `keep=` (later removed);
  `LeastSquaresBatch` and `LeastSquaresOracle` in `backend/fitting.py`, re-exported from `t3toolbox.fitting`;
  `pack_batch` in `backend/uniform_fitting.py`; the `Oracle` protocol as documentation in `backend/optimizers.py`. The
  P3 test that banned checkers in the backend now allows `check_sample`/`check_data`/`check_weight` inside
  `check_batch` only, and asserts nothing in any backend module calls `check_batch`. New
  `tests/test_least_squares_oracle.py` (14 tests). Gate: 1,851, then after round 1 1,852 passed, 90,556 subtests; 319
  module doctests.
- Review: two rounds. Round 1 found a uniform-contract break (`y_block_sumsq` and `f_resolution` summed a packed probe
  `y`'s padding; off by 8.7e5 and 14 with garbage padding) plus a float32 `eps` gap; fixed; round 2 sign off.

**P15: the backend geometry's frame returns the centers** (design at `97d12113`; committed `70489fe6`).
- `frame(x)` on the four backend geometries returns `(frame, centers)`: manifold the second result of
  `t3_orthogonal_representations`, uniform manifold the two supercores `(Vc_sc, Hc_sc)`, corewise `None`. Three
  library and 27 test call sites updated. Gate: 1,854 passed, 90,562 subtests.
- Review: two rounds. Round 1: the implementer's "equivalent" surviving mutant (`point_norm_sq` read from the
  centers) was wrong by a factor `2d`; `TestPointNormSq` added against dense `|X|^2`; three docstrings corrected; the
  suggestion to P16 retracted. Round 2 sign off.

**The third planned pause** (commits `dd744065`, `0e71fec8`, `67ce6661`, `5faf391c`, `1b1ab342`; `LOG.md`
1095 to 1117). The maintainer replaced `keep=` by `computed_names`, kept `frame_form`, approved `frame_shape`,
settled the notes carried to P16 (reversing P15's ruling: the aligned padded frame returns centers), asked why the
example slowed (answer: not architectural; the forward step's contraction order, carried to Part 2), and ordered a
fresh implementer/reviewer pair for P16 with P16 built in parts on a local side branch `p16-wip`.

**P14b: `computed_names` in place of `keep=`** (design at `0e71fec8`; committed `959eb70b`).
- `keep=` removed; private `_closure_facts` (one reading of a call's facts and its closure) shared by the engine and
  the new public `computed_names(kind, frame, sample, want, ...) -> frozenset`; the oracle holds
  `HOLD ∩ computed_names(...)`. Added after the gate at the maintainer's request: public `frame_shape(frame)`. Plan
  text edited (`PART1_PLAN.md` 2.2, 2.4, P14, P16). Gate: 1,857 passed, 90,794 subtests; 320 module doctests. Review:
  one round, sign off.

**P16: the switch, first part** (started `0acf7868`/`327ca436`; designed `1baf1335`; squashed onto
`graded-messages` as `eb4d5732`, 23:05).
- Design (`P16_DESIGN_NOTE.md`, `P16_DESIGN_REVIEW.md`): four parts with measured expected-red lists between them;
  decisions D1 to D8 (section 4). The maintainer decided D1 and D7 (`06c0ba11`) and the `from_t3` slice (`eb2abb4e`).
- **Part 1, geometry** (`5be5dc28`). Corewise frame is the point (`((B, G), None)`, uniform
  `(B_sc, G_sc, shape, masks)`); `base_point` returns it; a direct uniform additive retraction
  (`_uniform_additive_retraction`, no longer via `ut3_corewise_frame`); `aligned_padded_frame` returns
  `(frame, centers, movements[, seconds])` with the old centers zero-padded (`_fv_padded_centers`,
  `_ufv_padded_centers`); private `_require_frame_form` makes the old four-store frame raise. Review: round 1 not yet
  (three should-fix: two `test_dispatch` tests, a predicted not measured red list, the old four-store frame giving a
  regularizer value 54.41 instead of 33.47 silently); round 2 not yet on bookkeeping only (four ids), which Claude
  added. Expected red: 67 ids plus three page lines.
- **Part 2, backend model and optimizers** (`eec7b0fb`). New `LocalModel` fields; `local_model`, `point_objective`,
  `flat_draw`, `padded_start`; optimizers on `(geom, oracle, batch, x0, regularizer)`; `point_data` geometry member
  (D1); D5's guard; `pack_sample`/`pack_data` in their `(kind, order, ...)` forms; `PhaseSeconds` lap `oracle`
  replaces `sweep` and `residual`; the floor `f_resolution + eps|rho|`. Removed: `Problem`, `least_squares_problem`,
  `_minibatch_step_problem`, `_ScaledRegularizer`, `uniform_least_squares_problem`. New test helper `tests/_fits.py`.
  Side by side against the pre-P16 library: 35 of 36 cases the same to 1e-9, one difference traced to a rounding tie
  in the default trust-region radius; the reviewer's 18 extra cases all the same. Review: round 1 not yet on D9 only;
  D9 ruled (d), built; round 2 sign off. 20 mutants killed. Expected red: 103.
- **Part 3, display and record** (`322baefd`). `make_newton_display(oracle, batch, val_batch=None, ...)`,
  `format_newton_iter(..., order=None, error_table=True)`, multi-index error table for two or more jet variables,
  records in the weight's shape. Review: round 1 not yet (numerator and denominator could come from different
  batches: recorded 0.550 against a true 2.469); ruled and fixed; round 2 sign off. Expected red: 90.
- **Part 4a, frontend library and translation** (unreviewed checkpoint `4047ed53`, reviewed `c6b62ba0`). Frontend
  `LocalModel(geometry, backend)`, `local_model`, new optimizer heads, `_setup`, `@_translates`, removal of the six
  model factories and `chunk_size`; top-level exports (D7). The implementer's context filled mid-part. Review (a
  fresh reviewer): round 1 not yet, ten findings, none blocking; all ten ruled by Claude and fixed by the 4b
  implementer; round 2 sign off. The translation matched the pre-P16 library on 25 old-form calls (dx at most
  1.4e-14; Adam 9e-8 by its `eps`).
- **Part 4b, tests, translation tests, pages, examples** (`572de7b1`). `test_fitting` rewritten; `TestTheTranslation`
  with 19 results pinned from the pre-P16 library; frontend-only fit; pages' and five examples' factory calls moved to
  `local_model`. Gate: suite 1,897 passed, 5 skipped, 1 xfailed, 90,942 subtests (the reviewer's re-run, 39 min);
  321 module doctests; 47 pages; 14 examples; Sphinx 0 warnings; slow tier 66 passed, 13,173 subtests. Review: one
  round, sign off.
- Agents: three implementers (part 1; parts 2 to 4a; 4b) and two reviewers (parts 1 to 3; part 4), plus the
  orchestrator. Each full suite took 31 to 39 minutes at `-n 2`; lowest MemAvailable about 3.5 to 4.3 GB.
- After the squash: `2802b490` HANDOFF at the pause; `8411095d` `dev/graded_messages/SAMPLING_AUDIT.md` (an agent).

**The CI fix after P16** (`P16_CI_FIX.md`; commit `25fdfed1`, 23:56). CI run 44988706632 failed
`tests/test_dispatch.py::TestSwitchNewton::test_rounding_gate_at_float32` on both legs (relative 4.8e-4 and 7.3e-4
against a 1e-4 tolerance; green on the laptop). Cause: the test rebuilt the floor from the history's misfit, which
since D9 is the point route's, while the gate reads the model's frame-route misfit; float32 legitimately differs
between routes. Fixed in the test only: the model's misfit via `callback=`, and a tolerance derived from float32
rounding, `(N/2 + 16) eps` (about 3.8e-5; measured at most 1.2e-7). Six of seven gate mutants killed by the test (the
seventh is killed elsewhere). The sibling float32 test had been fixed the same way in part 2. The CI result after the
fix is not recorded in these files.

## 3. The design as it stands (after P16)

**Frontend sampling methods (P13).**
- Argument order (N16): the sample (`ww`, or `index` for entries), then what is applied (`residual`,
  `core_directions`), then `order=()` (probe and apply only; entries has no `order`), then `sum_over_samples`.
- Defaults: `sum_over_samples=True` on corewise and tangent transposes and Hessians; `False` on the static ambient
  transposes `probe_ambient_transpose(ww, residual, ...)`, `apply_ambient_transpose(...)`,
  `entries_ambient_transpose(index, shape, residual, ...)` (ragged `TuckerTensorTrain` only).
- `T3Tangent`/`UT3Tangent` transposes are static constructors taking the frame first:
  `probe_transpose(frame, ww, residual, order=(), sum_over_samples=True)`; they return a tangent at `frame` with
  tangent stack `[W] + [K]`.
- `core_directions` has one form: the pair `(tucker cores, tt cores)` (two supercores on the uniform class);
  anything else raises `TypeError` pointing to `y.data`.
- Derivative data are made from the merged methods: `taylor_to_derivatives(kind, (n,), x.probe(affine_jet(ww, pp),
  (n,)))`; entries derivatives are apply at the one-hot jet `affine_jet(index_to_one_hot(index, shape), pp)`. The old
  derivative transposes equal the merged transposes of `taylor_to_derivatives(c)`.
- The probe transposes' `residual` is positional (finding A); an old positional call with `ww` and the residual
  swapped runs silently (for `d >= 3`) and is documented by right-and-wrong doctests.
- The corewise "Hessian" methods are the derivative of the corewise transpose along a direction (second derivative
  of `<c, z(x)>`); their name was questioned at the pause (section 5, item 31).

**`LeastSquaresBatch` (P14).** Fields `sample`, `y`, `weight`, `minibatch_scale`, `drawn_indices`; a registered pytree
with every field a leaf (`None` allowed); `==` and hashing refused. `y` has no frame-stack axis `C`: one `y` serves
every element of a stacked point (`check_batch` rejects a `y` with `C`). The weight is a leaf, so a new weight or a
new draw does not recompile (only the first draw does, when the scale goes from `None` to a float).

**`LeastSquaresOracle(kind, order)` (P14, P14b).**
- Value-hashed (`ValueHashedFields`); `order` required (O-44); entries only with `order=()` (O-46; otherwise the error
  names the apply kind at the one-hot jet).
- `query(frame, batch, want, Vc=None, variations=None, core_directions=None, held=None) -> (values, held)`: one engine
  call. It also asks for the hold-list names (`xi, mu, nu, eta, r`) that `computed_names` says the call computes
  anyway, and returns `held` = the `held` passed in plus `HOLD ∩ computed_names(...)`. Nothing is computed only to be
  held.
- `optional_outputs = ('Kp', 'Jp', 'r', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution')` (O-7).
- `y_block_sumsq` = per-(mode, slot) sums of squares of `y` over `W` (a packed probe `y` is unpacked by
  `frame_shape(frame)` first). `f_resolution = eps (|w y| sqrt(2 f) + f)` from the unscaled batch values, then times
  the scale once; `eps` from `f`'s dtype.
- The minibatch scale (O-21) multiplies `f`, `g`, `JtJp`, `Jp_norm_sq`, `Kp`, `f_resolution`; `r`, `Jp` and the block
  sums stay plain.
- On a corewise point (told by `frame_form`) the direction goes to the engine as `core_directions`; if both
  `variations` and `core_directions` are given they must be the same arrays leaf by leaf, else `ValueError`.
- `check_batch(batch, shape)`: composes the three checkers on the ragged form; never called by `query` nor by any
  backend module (O-18, O-29); the frontend calls it.
- `n_measurements(batch)` = `prod(W)`. `take(batch, indices)` is a draw: gathers over flat `W`, skipping the jet axes,
  sets `drawn_indices` and `minibatch_scale = n / len(indices)` (times any existing scale). A plain unscaled subset is
  `dc.replace(sub, minibatch_scale=None)`.
- `held` is valid for one frame and one batch; nothing guards it (no batch identity under jit); the contract and
  tests do.
- Engine readers (public, `sampling_variables`): `frame_form(frame) -> ('ragged'|'uniform', 'manifold'|'corewise')`
  (a count of four means a ragged manifold frame or a uniform corewise point, told by `is_ndarray(frame[0])`);
  `frame_shape(frame)` (mode sizes; the static shape on uniform, never `N`); `computed_names(...)` (public names only,
  excludes held names and `'w'`, raises the engine's errors).
- `pack_batch(kind, order, batch, N)` packs the sample with `len_J=len(order)` and probe `y` to `N`, via
  `pack_sample(kind, order, sample, N)` and `pack_data(kind, order, y, N)` (forms changed in P16).
- The `Oracle` protocol (`backend/optimizers.py`) is documentation; the optimizers rely on `held` per frame and
  batch, on the optional outputs each feature needs (`Kp` for exact and switch modes, `Jp` for `jacobian`, `r` for
  `residual`), and on `take`/`n_measurements` for the default draw. `backend/optimizers.py` imports nothing
  T3-specific.

**Geometry (P15, P16 parts 1 and 2).**
- Backend `frame(x)` returns `(frame, centers)`. Manifold centers `(Vc, Hc)` (uniform: the two supercores). Each
  center in the frame's hole gives the point, so `(frame, centers)` read as a tangent is `2d X`, not `X`; the point as
  a tangent is `point_tangent(frame)`.
- Corewise geometries: the frame is the point, `((B, G), None)`, uniform `((B_sc, G_sc, shape, masks), None)`;
  `base_point(frame)` is the frame (uniform: its first two elements). The frontend corewise frame is still the
  four-store `(B, G, G, G)` (O-4), derived for the frontend `LocalModel`.
- `_require_frame_form` (private, via `frame_form`) in `base_point` of all four geometries and `point_tangent` of the
  two manifold ones: a frame of another form raises `ValueError`.
- `point_data(x_cores)`: a required geometry member giving the point as the engine reads it (ragged: the cores;
  uniform: `(B_sc, G_sc, shape, masks)` with the geometry's point masks).
- `aligned_padded_frame(...)` returns `(frame, centers, movements)` (plus `seconds` with `timing=True`); the centers are
  the old point's zero-padded on every rank axis (zeros from the zero tensor); uniform gathers real slots first.
- `UniformManifoldGeometryOps.from_point` raises for a non-minimal point (shared minimality with `sharing`);
  `from_frame` does not (the frontend `local_model` uses it, so a non-minimal uniform point works there).

**Backend model and optimizers (P16 part 2).**
- `LocalModel` fields: `geom, oracle, batch, frame, centers, held, f, regularizer, geom_aux, curvature`. Each method
  is one `oracle.query` at the model's frame with `held` and a literal `want` (asserted by an AST test): `gradient`
  `('g',)`; `gn_quadratic` `('Jp_norm_sq',)` at `Πp`; `hvp` `('JtJp',)`, exact mode one query `('JtJp', 'Kp')` with
  `variations=Πp`, `core_directions=lift(Πp)`; `curvature_*` `('Kp',)`; `jacobian` `('Jp',)`; `residual` (a property)
  `('r',)`. Given the build's `held` at a frame with centers, no plain sweep is recomputed (pinned by a test).
- `local_model(geom, oracle, batch, x_cores, regularizer=None, hessian='gauss_newton', curvature_damping=None,
  frame=None, centers=None)`: centers without a frame raise; a wrong frame or wrong centers is a silent wrong answer
  (documented; the backend checks nothing numerical).
- `point_objective(geom, oracle, batch, x_cores, regularizer=None)`: `('f',)` at `point_data(x)` plus `rho(x)`.
- Optimizer heads: `newton_cg(geom, oracle, batch, x0, regularizer=None, ...)`, `gradient_descent(...)`,
  `mc_sgd(geom, oracle, batch, x0, rng, batch_size, regularizer=None, draw=None, ...)`, `adam(...)`;
  `flat_draw(oracle, batch, batch_size)`; `padded_start(geom, oracle, batch, x0, x_old, ..., use_jit=False) ->
  (frame, centers, movements)`.
- The minibatch rule: each stochastic step builds a fresh model on the drawn batch; the misfit is scaled by `n/b`,
  the regularizer is not (O-21 as corrected 2026-11-21). MC-SGD reproduces the old iterates (the Cauchy step is
  scale-invariant); Adam differs only through its `eps`.
- D9: `newton_cg` and `gradient_descent` score the start once with `point_objective` and carry the accepted trial's
  value; the history's `objective`, `misfit`, `regularization`, `losses` are that point-route value;
  `LocalModel.misfit` is the frame route's (read by the floor and the display). Invariant: any step that changes `x`
  between iterations must recompute the carried value.
- The floor: `f_resolution + eps|rho|`, or `eps (|f| + |rho|)` without `f_resolution`; queried only where read.
- `PhaseSeconds` fields: `previous_callback, frame, oracle, companion, curvature, gradient, reference, cg, forms,
  trial_retraction, trial_objective, tracking, remainder`.
- The alignment projector is memoized per `(geom, oracle)` and projects with `geom.with_frame(frame)` at each pass;
  nothing is held across passes.

**Display (P16 part 3).** `make_newton_display(oracle, batch, val_batch=None, print_fn=print, fmt='%.1e',
record=True, error_table=True)` reports errors on the batch it is given: on the run's own batch (`is`) through the
held `r` (no sweep), otherwise a held-free forward; validation never uses `held`; block sums are unweighted and
unscaled; records `train_err`/`val_err` keep the weight's shape (`(d,)+F` probe, `F` apply, `()` entries); `(unwt …)`
is shown only on the run's batch and when it differs from `lm.misfit`. `format_newton_iter(..., order=None,
error_table=True)` takes the jet shape explicitly (D4). The display prints no floor.

**Frontend (P16 part 4).**
- `fitting.LocalModel(geometry, backend)`: the frame is a cached property derived from the backend frame (D6);
  read-only `oracle`, `batch`, `held`, `residual`; pytree child `backend`, aux `geometry`; `retract` reuses
  `backend.geom_aux`.
- `fitting.local_model(geometry, oracle, batch, x, regularizer, hessian, curvature_damping, frame)`: `frame=` only on
  a manifold geometry (structural error on corewise); a given frame checked in safe mode by `check_given_frame`
  (orthonormal at `safety.effective_rtol`, consistent, represents `x`, tied on a shared geometry); a shared `x` is
  tied first; the batch goes through `prepare_batch(oracle, batch, x, check=True)` (checked unless already packed for
  a uniform `x`; packed for a uniform `x`).
- Frontend optimizers: `newton_cg(geometry, oracle, batch, x0, regularizer=None, verbose=False, error_table=True,
  val_batch=None, callback=None, use_jit=False, ...)` and the other three likewise; `_setup` checks, reduces `x0` to
  minimal ranks (manifold; always on uniform), builds the backend geometry, packs. Under `use_jit` the batch is
  converted before the display is built, and `_prepare_jit_inputs` returns an all-jax tree as the same object.
- Top level (D7): `local_model`, `LeastSquaresOracle`, `LeastSquaresBatch`; the six factories, `least_squares_problem`,
  `LeastSquaresSetup` and `chunk_size` are gone.
- The translation (`@_translates`, until P17): a string in the oracle's position or `kind=` marks the old form; plain
  kinds use the old canonical weight (a probe weight of length 1 broadcasts; extra rows dropped); derivative kinds go to
  `affine_jet` with the weight times `t!` via `prepare_derivative_data`; `entries_derivatives` becomes apply at the
  one-hot jet; order 0 becomes `(0,)`; `val_sample`/`val_data` both or neither, into `val_batch`; `batch=` becomes
  `batch_size`; an old custom draw is wrapped with the full per-draw conversion and `minibatch_scale = n / min(batch,
  n)`; `chunk_size` accepted and dropped; ragged old forms only.

## 4. Decisions

| Source | Decision | Who | How firm | Purpose and limit | In force? |
| --- | --- | --- | --- | --- | --- |
| `P13a_HANDOVER.md` head; `LOG.md` 1009-1013 | Finding A: the probe transposes keep `residual` positional (N16 order), not keyword-only; documented by right-and-wrong doctests at `d = 3` and a CHANGELOG note | Nick (against the reviewer's recommended keyword-only); his words not quoted in the records | firm (not recorded as tentative) | Keeps one argument rule; accepts a silent wrong answer on old positional calls | Yes. **REVISIT**: knowingly leaves a silent-wrong-answer path (the library's top bug class) for upgrading users |
| `P13_DESIGN_NOTE.md` §5 | Split P13 into P13a (additive) and P13b (removals) | agent, ruled by orchestrator | firm | Reviewable units, gate green between | Done |
| `P13_DESIGN_REVIEW.md` §3, §4 | Guard the direction form generally (`TypeError` unless a pair of core sequences); `np.asarray` on every entries index | agent; ruled by orchestrator | firm | Keeps 2026.5.0 behaviour for list indices; names the `y.data` trap | Yes |
| `P14_DESIGN_REVIEW.md` §1; `LOG.md` 1043 | Engine keyword `keep=` | orchestrator | tentative (names put to Nick) | Avoid a second reading of the closure | Replaced at the third pause |
| `LOG.md` 1097; `P14b_HANDOVER.md` | `keep=` dropped; pure public `computed_names` with the engine's signature; one private `_closure_facts` | Nick (computed_names); orchestrator (shared `_closure_facts`, "without a design review") | firm | Engine returns exactly `want`; the two readings cannot diverge | Yes |
| `P14_DESIGN_REVIEW.md` §2; `LOG.md` 1104 | Public reader named `frame_form` (not `structure`, already taken); kept by Nick; `frame_shape` added at his request | reviewer proposed; Nick kept | firm | One reader of the count-4 ambiguity | Yes |
| `P14_DESIGN_REVIEW.md` §3 | `take` is a draw: sets `minibatch_scale = n/b` and `drawn_indices` | agent; orchestrator ruling 4 | firm | Drawn batch unbiased by construction | Yes |
| `P14_DESIGN_REVIEW.md` §5 | `f_resolution` from unscaled values, scaled once; the optimizer adds `eps|rho|` | reviewer; orchestrator | firm | Avoids an `s^(3/2)` error; reproduces 2026.5.0's floor | Yes |
| `P14_HANDOVER.md` §6 | P3's "no checker in the backend" test relaxed: allowed inside `check_batch` only; nothing in the backend may call `check_batch` | implementer; reviewer agreed | firm | Keeps "checkers, not guarantees" (O-18) | Yes |
| `P15_HANDOVER.md` head | Uniform centers are the two supercores | orchestrator | firm | Mirrors the ragged pair | Yes |
| `P15_HANDOVER.md` §1; `P14b_HANDOVER.md` §6 | `aligned_padded_frame` returns a frame only; reversed at the third pause to `(frame, centers)` with zero-padded old centers | orchestrator, then Nick ("The notes carried to P16, settled", item 3, `TARGET_DECISIONS.md`) | firm | Every library-built frame carries its centers (no extra sweeps) | Reversed form in force |
| `LOG.md` 1113-1116 | Fresh agent pair for P16; P16 built in parts on local branch `p16-wip`, squashed at the end | Nick | firm | Context limits; reviewable parts | Done |
| `LOG.md` 1133-1136 | Regularizer not scaled in minibatch steps (plan P16 vs P17 in conflict; P17 text and a TARGET_DECISIONS note corrected) | orchestrator; "the maintainer told" | not recorded | O-21: objective `(n/b) misfit_b + rho` | Yes. **REVISIT** (d): semantics of the stochastic objective decided by the orchestrator, Nick informed only |
| `P16_DESIGN_REVIEW.md` D1; `LOG.md` 1152 | `point_data(x_cores)` a required geometry member (the reviewer had proposed `corewise_point`) | Nick, agreeing to a recommendation (name proposed by Claude) | firm | Uniform point form for the engine; a protocol change | Yes |
| D7, `LOG.md` 1152 | Top level exports `LeastSquaresOracle`, `LeastSquaresBatch`, `local_model` | Nick, agreeing to a recommendation | firm | Top-level optimizers need them | Yes |
| D2, D3, D4, D6, D8 (`LOG.md` 1141-1146) | `padded_start` head; backend `local_model(frame=, centers=)`, centers without frame raise; `order` explicit in the display; frontend `LocalModel(geometry, backend)` frame derived; lap rename and floor in part 2 | orchestrator | firm | Listed in section 3 | Yes |
| D5, `LOG.md` 1143 | Minimal-rank guard in `UniformManifoldGeometryOps.from_point`; frontend `local_model` uses `from_frame` | orchestrator | firm | Retraction cannot desync masks mid-run | Yes |
| `P16_part1_RESPONSE_r1.md` §3 | `_require_frame_form` on `base_point`/`point_tangent` | reviewer finding; orchestrator | firm | Old four-store frame silently tripled `G` in the regularizer | Yes |
| `P16_DESIGN_REVIEW.md` §2; `P16_part1_HANDOVER.md` | Direct uniform additive corewise retraction (frees `ut3_corewise_frame` there) | orchestrator | firm | One fewer caller kept into P20 | Yes |
| `P16_part2_RESPONSE_r1.md`; `LOG.md` 1188 | D9 option (d): carry the accepted trial's `point_objective`; history reports point-route values | orchestrator (reviewer: "your call rather than the maintainer's") | firm | Compare like with like at the floor; one forward per run | Yes. **REVISIT** (b): two objective values per point (point route reported, frame route in the floor and display) already broke two float32 tests, one on CI |
| `P16_part3_RESPONSE_r1.md`; `LOG.md` 1209 | Display reports errors on the batch it is given (not the reviewer's alternative: denominator on the run's batch) | orchestrator | firm | Gives `batch` its meaning | Yes |
| `P16_part4_HANDOVER.md` §5; `LOG.md` 1227 | Old-form optimizer calls in tests are converted in P17, not P16 | orchestrator ("as the plan already says") | firm | The translation keeps them working | Yes; owed in P17 |
| `P16_part4a_RESPONSE_r1.md` 3 (decision A) | `frame=` on a corewise geometry raises structurally | orchestrator | firm | A corewise frame is the point | Yes |
| `P16_part4a_RESPONSE_r1.md` 4 | Safe-mode tie check on a given frame of a shared geometry, also widening `newton_cg(start_frame=)` beyond 2026.5.0 | orchestrator ("ruled in scope") | firm | An untied frame gave a silent wrong model | Yes. **REVISIT** (d): changes released behaviour; the reviewer offered "backlog instead" |
| `P16_part4b_HANDOVER.md` §4 (decision B) | Old kinds' own tests deleted (`TestBlockSumsq`, old-kind halves of two classes) | orchestrator | firm | Nothing calls the old kinds | Yes |
| `P16_part4b_HANDOVER.md` §4 (decision C) | Test-only 2026.5.0 vocabulary helpers listed for P17 | orchestrator | firm | P17's search would miss them | Owed in P17 |
| `P16_part4a_RESPONSE_r1.md` 5; `LOG.md` 1239-1242 (decision D) | One `y` per stacked local model; the old factories took a residual per element | orchestrator ("a capability narrowing, accepted for P16"); put to Nick's pause | tentative ("to discuss with the data-space design") | The oracle's `y` has no `C` axis | **REVISIT** (c, d): a capability narrowing, explicitly left for discussion; its status after the M arc is not in these records |
| `P16_part4b_HANDOVER.md` §1; `LOG.md` 1280 | Weight is a batch leaf: a new weight does not recompile; a 2026.5.0 test assertion inverted | orchestrator (from the plan) | firm | Compile once across weights | Yes |
| `P16_part1_HANDOVER.md` §6; `LOG.md` 1150 | `UniformTuckerTensorTrain.from_t3` raises for `n` or `r` below a rank, pointing to `resize`; a small slice after P16 | Nick | firm | A silent truncation was found (30% error) | Owed (not built; checked in code) |
| `P16_part3_HANDOVER.md` §4; `LOG.md` 1205 | "The display reads `f_resolution`" means the floor; no printed floor cell | orchestrator | firm | — | Yes |
| `LOG.md` 1237 | A pause after P16 on first-class data-space weights | Nick, his own words (section 6) | firm | — | Led to the M arc |
| Routine | P13 to P16 review-round fixes (test gaps, docstrings, red-list bookkeeping, form items) | agents | — | — | Done |

## 5. Open items

Each item: what, source, schedule.

**Owed CHANGELOG / upgrade notes (P19 unless said otherwise).**
1. The probe transposes' silent positional swap: `TuckerTensorTrain.probe_corewise_transpose`, its uniform twin and
   `probe_ambient_transpose` take `(ww, residual, ...)` where 2026.5.0 took `(ztildes, ww, ...)`; an old positional
   call at `d >= 3` runs and returns `grad <ww, z(x; ztildes)>`; the ambient one keeps even its shapes. Name exactly
   these methods and the symptom. Also the corewise default flip (`sum_over_probes=False` became
   `sum_over_samples=True`). Source: `P13_DESIGN_REVIEW.md` A; `P13a_HANDOVER.md` "Finding A"; `TARGET_DECISIONS.md`
   "Old positional calls to the probe transposes". P19.
2. A stacked local model now takes one `y` for all its elements (decision D); 2026.5.0's factories took a residual per
   element. Source: `P16_part4b_HANDOVER.md` §4; `P16_part4b_REVIEW_r1.md` note 3. P19 (and see item 31).
3. `stats['diagnostics']`'s `train_err`/`val_err` now have the weight's shape, not the `(n_mode, n_order)` matrix
   (verbose records of shape `(d,)`, was `(d, 1)`). Source: `P16_part3_HANDOVER.md` §6. P19.
4. Only the per-step minibatch objective changes by the factor `n/b`; the full-batch losses MC-SGD and Adam record are
   unscaled and unchanged. Source: `P16_DESIGN_REVIEW.md` §4. P19.
5. Behaviour changes recorded without an explicit "CHANGELOG" tag, for P19 to judge: history values are point-route
   (D9); in the new form a probe weight must have exactly `d` rows (extra rows are truncated only through the
   translation); a ragged point given an ndarray sample is now refused by `check_batch`; a given `start_frame` is now
   also checked for consistency and, on a shared geometry, for tied factors; the six factories,
   `least_squares_problem`, `Problem`, `uniform_least_squares_problem`, `chunk_size` and `docs/chunking.md` are gone; a
   new weight no longer recompiles. Sources: `P16_part2_HANDOVER.md` §4; `P16_part4b_HANDOVER.md` §1;
   `P16_part4a_REVIEW_r2.md` A3; `P16_part4a_RESPONSE_r1.md` 4. P19.

**Owed prose (P19).**
6. Plain-text mentions of `docs/chunking.md` in code comments and the `chunk_size` glossary entry. Source:
   `P13b_HANDOVER.md` §1; `P13b_REVIEW_r1.md`.
7. Prose naming removed methods: `docs/entries_apply_probe.md:182`, `docs/naming_conventions.md:14`
   (`v.apply_derivatives(...)`); the docs' prose tables of the sampling methods. Source: `P13b_REVIEW_r1.md`;
   `P13a_HANDOVER.md` §1.
8. Prose naming the removed factories: `docs/api_reference.rst`, `docs/glossary.md`, `docs/user_guide.rst`, the
   contributor pages, the paragraph above `docs/fitting_and_optimization.md` §4.6's doctest. Source:
   `P16_part4b_HANDOVER.md` §4.
9. Stale docstrings naming `uniform_least_squares_problem` in `tests/backend/test_uniform_curvature.py` (lines 26,
   1250, 1267, 2057, 2173) and `tests/backend/test_uniform_fitting.py` (641). Source: `P16_part4b_HANDOVER.md` §5.
   P19 or the next touch of those files.
10. The P16 design note put the uniform corewise retraction's use of `ut3_corewise_frame` on P19's list for the P20
    check-in; part 1 removed that use, but the frontend `LocalModel` now derives its `(B, G, G, G)` frame through
    `t3_corewise_frame`/`ut3_corewise_frame` (part 4), so those functions still have callers when P20 decides their
    fate. Source: `P16_DESIGN_NOTE.md` part 1; `P16_part4_HANDOVER.md` §1; `P16_part1_REVIEW_r1.md` finding 3 ("P20 may
    delete `t3_corewise_frame`"). P19/P20.

**Owed in P17.**
11. Delete the translation: `@_translates`, `_old_fit`, the `_old_*` stubs, `_old_draw`, and `_canonical_weight`.
    Source: `P16_part4_HANDOVER.md` §1. P17.
12. Convert every remaining old-form optimizer call: tests (`test_optimizers_frontend`, e.g. `TestFrontendOptimizers`,
    `TestFrontendUniformOptimizers`; `test_sharing`; `test_jax_absent`'s script; `test_dispatch`;
    `tests/oracle_sweeps/sweep_optimizers.py`), pages (`docs/fitting_and_optimization.md`, `docs/sharing.md`,
    `getting_started.rst`) and examples. Source: `P16_part4_HANDOVER.md` §5; `P16_part4b_HANDOVER.md` §4. P17.
13. Convert or rename the test-only 2026.5.0 vocabulary that P17's search for the old form will not find:
    `tests/_fits.old_factory`, `old_model`, `old_vocabulary`, `_one_over_the_stack`; `tests/test_dispatch._fmodel`;
    `tests/test_fitting._model`/`_pair`. Source: `P16_part4a_RESPONSE_r1.md` (decision C); `P16_part4b_HANDOVER.md` §4.
    P17.
14. `TestTheTranslation` and `bench/p16_part4_frontend_side_by_side.py` go with the translation. Source:
    `P16_part4b_HANDOVER.md` §4. P17.
15. The comments of `examples/fit_per_mode_weight_probes.py` and `examples/fit_hilbert_from_apply_derivatives.py` still
    name removed factories. Source: `P16_part4b_HANDOVER.md` §4 ("P17's"). P17.
16. `point_value_and_gradient` (O-50, N47) belongs to P17, beside `point_objective`, and must use the same minibatch
    rule (misfit scaled, regularizer not). Source: `P14_DESIGN_NOTE.md` head; `P14_DESIGN_REVIEW.md` §5;
    `P16_DESIGN_REVIEW.md` D1. P17.
17. `tests/_derivative_data.py` (P13b's helper, in the derivative convention, accepting and ignoring `chunk_size`): its
    fate is not stated in these records; it is an old-vocabulary test convenience like item 13. Source:
    `P13b_HANDOVER.md` §1. Unscheduled (probably P17 or P20).

**Owed in P20.**
18. `tests/test_probe_derivatives.py` goes with the backend `sampling_derivatives` kernels; the old kinds
    (`ProbeDerivativesKind` etc.) and the old uniform kinds go, with their own tests, the temporary "bridge" test rows
    (old kinds' forward/transpose comparisons, e.g. P14's bridge test), and `_old_pack_sample` in
    `test_uniform_curvature.py`. P20's grep for removed names (the example helpers were renamed
    `dense_apply_jets`/`dense_probe_jets` for it). Source: `P13b_HANDOVER.md` §1; `P16_DESIGN_NOTE.md` §4;
    `P16_part2_HANDOVER.md` §2. P20.

**Small slice after P16.**
19. `UniformTuckerTensorTrain.from_t3(x, n=, r=)` silently truncates a rank above the given width (ranks `(5, 5, 2)`
    at `n = 4` became `(4, 4, 2)`, 30% error). Decided by Nick 2026-11-21: raise for `n` or `r` below a rank, pointing to
    `resize`. Not built (checked: neither `from_t3` nor `ut3_conversions.t3_to_ut3` raises). Source:
    `P16_part1_HANDOVER.md` §6; `P16_part2_HANDOVER.md` §6. The small slice named in the brief.

**Part 2 (performance) and costs noted.**
20. `fit_hilbert_from_apply_derivatives.py` went from 5.8 s to about 11 s; investigated at the third pause: not
    architectural, overhead per call at small sizes and the forward step's contraction order (plan row 5.5). Source:
    `P13b_HANDOVER.md` §3; `LOG.md` 1110-1112; `TARGET_DECISIONS.md` "Carried to Part 2". Part 2.
21. Exact mode on a manifold frame recomputes `nu_L` and its tilde at every `Kp` query (not on Part 1's hold list);
    parity with 2026.5.0's two-hole re-sweeps; "one line for Carried to Part 2". Source: `P16_DESIGN_REVIEW.md` §4;
    `P16_part1_HANDOVER.md` §7; `P16_part2_REVIEW_r1.md` §1. Part 2 (whether the line was added is not in these
    records).
22. Costs accepted in P16, unscheduled: the floor's `f_resolution` is queried per rejection (O(data)), where 2026.5.0
    cached `|w y|` once per run; the display's slow path costs one forward per row on another batch; a `start_frame`
    without centers costs one extra compile under `use_jit` and (probe) recomputes `nu`, `eta` in every Hessian
    product; the alignment loop recomputes the forward at each pass (probe without centers: one right sweep more per
    pass). Source: `P16_part2_HANDOVER.md` §4; `P16_part3_HANDOVER.md` §1; `P16_DESIGN_NOTE.md` §2. Part 2 or
    unscheduled.

**Backlog.**
23. The default trust-region radius is a rounding tie: CG's first iterate equals the default radius to the last bit,
    so the boundary flag (and the first expansion) is decided by the last bit. A relative tolerance on the boundary
    test would remove it. Source: `P16_part2_HANDOVER.md` §6; `P16_part3_HANDOVER.md` §7. Unscheduled (backlog).
24. Optional: `test_dispatch.test_jit_ragged_local_model_parameterized_kind` could assert that the eager products differ
    (e.g. `2w` gives four times `w`'s product). Not found in the test (checked). Source: `P16_part4b_REVIEW_r1.md`
    note 1. Unscheduled.

**Caveats later work must respect.**
25. D9 invariant: the carried objective is the point-route value of exactly the current `x`; any future step that
    changes `x` between iterations (the backlog's re-gauging is named) must recompute it. Source:
    `P16_part2_REVIEW_r1.md` §2; `P16_part2_RESPONSE_r1.md`.
26. Tests must not mix routes: a hand-built floor reads `lm.misfit` (frame route), not the history's misfit. Source:
    `P16_CI_FIX.md`; `P16_part2_RESPONSE_r1.md` (float32 floor).
27. `held` is valid for one frame and one batch only, unguarded; wrong centers given to `local_model` are a silent
    wrong answer, unchecked in the backend. Source: `P14_DESIGN_NOTE.md` §2; `P16_DESIGN_REVIEW.md` D3.
28. "Equivalent" mutants are claimed only with a numeric check (P15's lesson). Source: `P16_DESIGN_NOTE.md` §4;
    `P16_REVIEWER_HANDOFF.md`.
29. The translation handles ragged old forms only (no packed sample). Source: `P16_DESIGN_NOTE.md` part 4.

**Documentation items whose status these records do not show (unknown; check before P19).**
30. Say that a user oracle's batch must be a pytree under `use_jit` (`P16_DESIGN_REVIEW.md` §2); say in
    `from_point`'s docstring that a non-minimal geometry's `retract` is where the masks desync (D5); document that the
    frontend takes the ragged batch or a batch already packed for a uniform `x` (§2, resolved in code by
    `prepare_batch`). (`_gauss_newton_view`'s docstring and the `start_frame` extra-compile note were checked in the
    code and are done; the `_objective_resolution` sentence is done, part 3.)

**Questions from the pause (put to Nick; their outcome is outside these records).**
31. First-class data-space weights in all sampling functions; the typing `J: X -> Y'`, `J^T`, `W: Y' -> Y`; whether
    corewise operations are methods or functions and where the sampling functions live; renaming the corewise
    "Hessian" (candidate `*_corewise_transpose_derivative`); the one-`y` narrowing "to discuss with the data-space
    design". `LOG.md` 1329 records audit decisions 1 and 2 taken (the data metric, built as the M arc) and 3 (corewise
    representation) and 4 (names) "still with him". Source: `LOG.md` 1232-1345. Status after the M arc: not in my
    set; listed as possibly open.

## 6. Story material

- **One day.** P13 through P16 and the CI fix all happened on 2026-11-21, within about 24 hours of commits: five slices
  (P13a, P13b, P14, P15, P14b) and P16 in six reviewed parts, with a planned pause (the third) in the middle.
- **Finding A** (P13): a reviewer noticed that moving the sample to the front made an old positional call to the probe
  transposes run silently with the two `d`-vector arguments swapped (wrong by a relative 2.4 corewise, 55 ambient).
  Nick chose to keep the argument rule and document the trap rather than make `residual` keyword-only.
- **"Equivalent" mutants that were not.** In P15 the implementer called a surviving mutant equivalent; it was off by a
  factor `2d` (each of the `2d` centers reproduces `X`), and it survived because the only test compared the function
  with itself. In P16 part 1 the reverse happened: an obvious "wrong centers" mutant was truly equivalent. The lesson
  went into the P16 brief: claim equivalence only with a number.
- **A silent tripling.** The old four-store corewise frame `(B, G, G, G)` handed to the new corewise geometry made the
  regularizer count `G` three times (54.41 against 33.47) with no error; a structural check through `frame_form` closed
  it.
- **Predicted lists drift.** Part 1's expected-red list was predicted and wrong (66 measured ids, several predicted red
  that were green and many red not predicted); from then on every list was measured from a full 31 to 39 minute
  suite. The reviewer's handoff: "Insist on a measured list from a full-suite run, then diff it yourself."
- **D9, two routes to one number.** Near the floor the model's frame-route `f` and a trial's raw-cores `f` rounded
  differently, so the line-search exhaustion never fired and float32 exact Newton accepted a spurious step. Fixed by
  carrying the point-route value. The same route split then broke a float32 test in part 2 and, after the squash, CI
  on both legs (`P16_CI_FIX.md`), each time a test mixing the routes.
- **Old against new.** P16 was checked against the pre-P16 library itself (`git archive 0acf7868`): 36 + 18 backend
  cases and 25 old-form frontend calls ran to the same points to rounding; 19 of those numbers are pinned in
  `TestTheTranslation`.
- **Agents.** P13 to P14b: one implementer/reviewer pair. P16: three implementers (part 4's ran out of context
  mid-part, so 4a was committed as an unreviewed checkpoint) and two reviewers, plus agents for the audit and the CI fix.
- **The pause.** While part 4 was being reviewed, Nick asked why `t3_probe_corewise_hessian` has no weights, and
  called a pause after P16. The audit he asked for became `dev/graded_messages/SAMPLING_AUDIT.md`, and its decisions 1
  and 2 became the data-metric arc (M0 to M5).
- **Nick, verbatim (`LOG.md`, all 2026-11-21):**
  - "almost all fits will involve data-space weights of some kind, so weighting should be first-class in all these
    functions. Let's work in a pause after P16 to discuss this more." (line 1237)
  - "any place where there is a silent conversion of a data space co-vector to vector without the option to use
    weights should be viewed as a kind of type error." (1250)
  - "the transpose should take a vector. J: X -> Y', J^T: Y'' -> X' or Y -> X'. The (Gauss-Newton) Hessian: Hgn = J^T
    W J, where W: Y' -> Y is the Riesz map. We need to get this all settled and typed consistently. I think we may be
    mixing and matching Banach space transposes with Hilbert space transposes." (1270)
  - On where the sampling functions live (a proposal, "not a decision"): "This refactor is the easiest time to
    reorganize sampling functions. Let's get it right now instead of having to break things again if we do it later."
    (1292); refined: the dividing line is "whether it depends on the objective function" (1301).
  - His lean (thinking aloud, "not final"): raw sampling operations, derivatives and transposes as methods; the
    Hessian-related ones as functions (1262).

## 7. Doubts

- **Dates.** The assignment says "about 2026-11-20 to 22"; every record and commit here is 2026-11-21 (US Central).
- **P15's P16 note is stale.** `P15_HANDOVER.md` §4 ("at a padded-start frame the oracle runs without `Vc`") and §1
  ("keeps returning a frame only") were superseded by P14b §6 and the third pause; the file marks §1/§4 superseded, but
  §4's suggested test no longer applies (padded frames carry centers; part 2 tests `padded_from` against
  `start_frame=` to 1e-12 instead).
- **`P14_HANDOVER.md`** still says "The maintainer has not yet seen `keep=` and `frame_form`"; resolved at the third
  pause (`LOG.md` 1097-1104), not in the file.
- **P16 part 1, round 2** ended "NOT YET" on bookkeeping; there is no round 3; `LOG.md` 1167-1168 says Claude added the
  four ids and "the reviewer signs off on that alone". The sign-off is the orchestrator's reading.
- **`ut3_corewise_frame`'s fate** (item 10): the design note's P19 list entry rests on a use that part 1 removed, while
  part 4 added new callers. Whether P19's list was updated is not recorded.
- **Decision D's status.** Recorded as "accepted for P16 ... to discuss with the data-space design"; whether the M arc
  settled it (kept, or restored a per-element `y`) is outside these records.
- **CI after the fix.** `P16_CI_FIX.md` did not run the full suite or the floor leg ("CI will run both"); the outcome is
  not recorded in these files (later LOG entries report green CI for K0 onward).
- **The regularizer-scaling rule** came from the orchestrator resolving a conflict between the plan's P16 and P17
  texts, and correcting a TARGET_DECISIONS note "which Claude had worded wrongly" (`LOG.md` 1133-1136); the
  maintainer was told, not asked.
- **Probe weight rows.** The translation broadcasts a length-1 probe weight and drops extra rows, but the new form
  refuses any probe weight not exactly `(d,) + F`; consistent with the design, but a user moving to the new form meets
  a stricter rule than the translation shows.
