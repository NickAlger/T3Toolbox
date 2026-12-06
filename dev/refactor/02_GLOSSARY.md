# 02 · Glossary of the refactor

## Purpose

The notes of the graded-messages refactor grew a private vocabulary: words for the way the work was run, words for
the design, single letters, slice labels, numbered pointers, and some forty variable names, many renamed along the
way. The maintainer's complaint about the old notes was: "I keep having to look up what terms mean and find the
places in the documentation which contain the discussion and definitions." This file is the one place to look. Each
entry says what a word means now, in plain words, and, where it changed, what it used to be.

## What this covers

Every term, label, letter and variable name that the refactor's documents use and that a reader of the library's
ordinary documentation would not know. It does not repeat the library's standing vocabulary (Tucker tensor train,
frame, tangent, gauge, uniform layer, ...), which is in `docs/glossary.md` and `CLAUDE.md`. Decisions appear only as
far as a definition needs them, with who made them and how firmly where the record says; the register of decisions
is `09_DECISIONS.md`.

## Connected documents

Read this beside any of the others. The design is set out in full in `03_DESIGN_sampling.md` (graded messages, the
engine, jets, kinds, the fitting layer) and `04_DESIGN_data_space_and_packing.md` (the data space, weights, forms,
padding and masking, and the principles G1 to G3). What each slice built is in `05_BUILT_part1.md` and
`06_BUILT_packing_and_after.md`; the process words are used in context in `10_PROCESS.md`; open items live in
`07_REMAINING_PART1.md`, `08_ROADMAP.md` and `09_DECISIONS.md`.

*Status: 2026-12-05. Names checked against the code at `8530f679` on the branch `graded-messages`.*

The old notes move to `dev/archive/graded_messages_2026-12-05/`. Two of them decode older text: `NOTATION_HISTORY.md`
there (every name used before 2026-11-16) and `SAMPLE_VARIABLES.md` (the naming rule, and every variable's definition
as a recurrence and as a subnetwork; partly stale, see section 4).

---

## 1. Words of the work itself

### Terms

- **additive phase**: slices P5 to P11, in which the engine was built beside the old kernels and nothing was
  rerouted to it.
- **arc**: a run of slices with one subject. Part 1 is the long arc P0 to P20; inside or beside it ran the jets arc
  (P4a to P4d), the data-metric arc or M arc (M0 to M5), the packing arc or K arc (K0 to K7), and two side arcs: the
  "How do I ...?" pages and the planning of the matcher. The matcher arc itself (V0 to V7) is planned.
- **battery**: a script that records many output arrays on the tree before a change and compares them on the tree
  after, bit for bit or to a stated tolerance. Kept as a record, not as a test.
- **bridge**: (1) temporary tests comparing the engine with the old kernels (`tests/bridge/test_old_kernels_bridge.py`),
  deleted with the kernels in K0; (2) "the external-optimizer bridge", `point_value_and_gradient`, planned for P17.
- **carried**: (1) in the process, an item "carried" to a later slice is owed work moved forward (the "Carried" and
  "For P19" lists of the slice log; "Carried to Part 2" in the design ledger); (2) in the padding rules, a piece of
  output handed back as it was given, as opposed to made (section 2, "carried versus made"); (3) in `jet_contract`,
  the carrier is the operand kept whole while the others are taken one coefficient at a time.
- **carry-over note**: what an agent whose context filled up writes for its replacement (`K_IMPLEMENTER_CARRYOVER.md`,
  `K_REVIEWER_CARRYOVER.md`); a store of practical traps.
- **current leg, floor leg**: the two test jobs of CI. Current: py3.11, numpy 2.x, jax 0.10. Floor: the oldest
  supported stack, py3.9, numpy 1.26, jax 0.4.30. Locally the floor is the `tttt` env (numpy 1.22) and the current
  leg's twin the `t3toolbox` env. CI runs on the branch through draft PR #26 (since 2026-11-19).
- **design note, design review, response, handover**: from P5 on, a slice's plan was written (design note), reviewed
  in rounds (design review), answered (response) and approved before any code; the handover (`<slice>_HANDOVER.md`)
  is the implementer's account of what was built, the tests, the gate's counts and any departures.
- **dry port**: P18's test of the new interface: porting T3Polynomial's main fit to it without changing the library.
- **expected red**: the list, recorded by a real run, of tests a half-built change is known to break, each with its
  cause; the next part's reviewer judged regressions against it (from P16).
- **floor**: (1) the floor leg of CI; (2) the objective floor `f_resolution`, below which `newton_cg` stops with
  `'objective_floor'`; (3) scan floors, minimum counts that keep a source scan in the tests from finding nothing.
- **gate**: the full local check before a slice is committed, `run_gate.sh` (in the refactor's implementation folder,
  `dev/archive/graded_messages_2026-12-05/implementation/` after the move): the suite under pytest-xdist (`-n 2` since
  P9b), module doctests, the quickstart, the doc pages, the examples, Sphinx `-W`, the slow tier where required.
  Other gates: the program-size gate (section 2) and the release gates (`10_PROCESS.md`).
- **"How do I ...?" pages**: the side arc of 2026-12-04/05: task pages in `docs/howdoi/` (merged at `8530f679`), each
  showing a task in every cell of {ragged, uniform} × {T3, tangent} × {frontend, backend}, checked by the drift guard
  `docs/howdoi/check_howdoi.py`. Sampling and fitting are left out while they change. Bugs found:
  `dev/howdoi/LIBRARY_FINDINGS.md`.
- **implementer, reviewer**: the two agents of a slice. The implementer builds (for a plan, the "writer"); the
  reviewer critiques in rounds (for a plan, the "critic") until it signs off. Agents never commit.
- **knife-edge rule**: where a result is decided at rounding level (an Armijo test, a stop test, an SVD sign), change
  the run, not the tolerance (from M2's CI fix, 2026-11-23).
- **light process**: how the small pieces of 2026-12-05 were run: one implementer at medium effort who looks first and
  proposes the smallest change, direct edits on a short branch, the suite once, a reviewer only where judged useful.
- **mutant, mutation pass**: a deliberate small break, made in a scratch copy, to see whether the tests catch
  ("kill") it. Every slice ran one.
- **NOT YET, SIGN OFF, AGREE**: a reviewer's verdict, on the first line of a review. Plan critics wrote AGREE.
- **orchestrator**: the Claude session that runs the work: it briefs the agents, rules on minor issues, keeps the logs
  and commits; also "coordinator", "supervisor" or "Claude" in the notes. Major issues (a departure from a decided
  row, a public name, the slice order) went to Nick.
- **Part 1**: what is computed: names, interfaces, results. Slices P0 to P20, of which P0 to P16 are built. Split
  from Part 2 by Nick on 2026-11-16. Not released alone: both parts stay on the branch.
- **Part 2**: how it is computed: performance only (plans, policies, tuning, perhaps traced masks). It adds optional
  arguments to Part 1's interface and changes no number. Not started.
- **Part 3**: Nick's name for a slice of backlog work after Part 2 and before a release.
- **parts**: a large slice was built in reviewed parts on a local side branch (`k1-wip`, ...), then squashed into one
  commit. Letters: `T` tests converted first on the unchanged library; `A` the additive change; `S` selection masking
  (K5); `R` refusals and removals; `D`, `ABC` K7's library and test parts. In K5 to K7 a "builder" made a part and a
  "closer" re-applied it and ran the long checks. `p16-wip` and `m2-wip` were never pushed and are lost.
- **pause**: a planned stop for Nick's review: after P4d, after P11 ("the second pause", 2026-11-20), after P15.
- **prose edits**: every docstring and error message a slice changes, written in full and reviewed before the code
  (`k<n>/prose_edits.md`, from K1). Its table of refusals labels rows `E1`, `U4`, `B7n`, ...
- **review round**: one pass of a reviewer over a slice or plan (`REVIEW_r1.md`, ...), answered by a response.
- **same value**: equal within rounding; bitwise identity has low weight (Nick, 2026-11-20).
- **simplification pass, full review**: two pieces of work planned before a release (`08_ROADMAP.md`).
- **slice**: one reviewed, committed unit of the refactor, landing as one commit on `graded-messages`. Labels below.
- **slow tier**: the long tests run serially with `T3TOOLBOX_SLOW_TESTS=1`; required at some slices and at a release.
- **squash**: landing a side branch's parts as one commit. In the library, "squash tails" is something else: summing
  the boundary bonds of a tensor train down to size 1.
- **step scripts, `remake.sh`**: from K1, a library change was written as scripts that apply each edit to a scratch
  copy, asserting that each replacement occurs once; `remake.sh` rebuilds a part from its base commit.
- **survey agent**: a read-only agent that measures and reports (the junk-rule survey, the library survey).
- **T3Polynomial**: a separate project of Nick's that fits with this library, the refactor's first consumer; a ground
  rule says it must be able to use every addition without rewriting the optimizers.
- **T4S**: the research paper the algorithms come from (arXiv:2603.21141). No attempt is made to keep its notation
  (Nick, 2026-11-15, firm); P19 owes a paper-to-code page instead.
- **tally**: a comparison, node by node, of two `pytest -v` logs: every test that appears or disappears accounted for.
- **the Claude doc**: a claude.ai document whose tabs mirrored the design notes; abandoned since 2026-11-19.
- **the translation, the old call form**: the 2026.5.0 optimizer call `newton_cg(geometry, 'apply', sample, data, x0,
  ...)`, still accepted on the branch by a decorator in `t3toolbox/optimizers.py` (`_translates`, `_translate`,
  `_old_fit`) that builds a batch and an oracle from it. P17 deletes it.
- **`typ.Any` audit**: a review of every `typ.Any` annotation in the library; moved from Part 1 to the start of the
  matcher arc (V0).
- **witness**: a pytest plugin that records the values computed at chosen points, test by test, to compare two runs.

### Slice labels

| Label | Commit, date | What it did, or is to do |
| --- | --- | --- |
| P0 | `8b57bc1f`, 11-16 | Baseline: the gate script, an inventory of every use of the old names, measured time and memory |
| P1 | `3fcfbe72`, 11-17 | `jet_contract` and `GroupLengths` in `backend/contractions.py` (groups `T`, `A`; rebuilt in P4a) |
| P2 | `a38d1a3a`, 11-17 | The reference module `backend/sampling_definitions.py`; `dense_apply`, `dense_entries` |
| P3 | `625d3ba3`, 11-17 | `backend/jets.py` (dual jets, derivative data, checkers) and `backend/data_preparation.py` |
| P4 | `59917252`, 11-17 | Frame consistency checkers with no dense tensor; `T3Frame.consistency_residual` |
| P4a | `45a92b1f`, 11-19 | `jet_contract` over one jet group of any number of axes; 41 contraction strings became 29 |
| P4b | `d26f1d4c`, 11-19 | Input jets: `affine_jet`, `index_to_one_hot`; dense functions take input jets; entries loses jets |
| P4c | `5a102126`, 11-19 | The reference module in several jet variables (roots of unity) |
| P4d | `53d525fb`, 11-19 | `jets` and `data_preparation` in the jet shape; the `pp` validators removed |
| P5 | `9a94b887`, 11-20 | Engine A: `sampling_steps.py`, `sampling_variables.py`, `HeldVariables`; the probe kind's plain grade |
| P6 | `3cae91e5`, 11-20 | Engine B: the tilde grade and `g`; the bridge; the generic twin |
| P7 | `2aee3c1d`, 11-20 | Engine C: the frame-form dots, `Jp`, `Jp_norm_sq`, `JtJp` through the `_Jp.` twins |
| P8 | `c0bae86b`, 11-20 | Engine D: the raw dots, the tilde-dot grade, `Kp`; the corewise graph derived at import |
| P9a, P9b | `81e1174a`, `9c8bab25` | Engine E: the apply kind, then the entries kind (scatter-add) |
| P10 | `fcb20bcd`, 11-20 | Engine F: the stacks `W`, `K`, `C`; `sum_over_samples=False`; the dtype rule; stack checks |
| P11 | `e34f7ca7`, 11-20 | Engine G: the uniform layout, masks on entry and exit. Ends the additive phase |
| P12a, P12b | `5905b733`, `df7422eb` | Backend sampling functions as engine calls, merged signatures; uniform twins; corewise tangent |
| P13a, P13b | `986247bb`, `d1a4335c` | Frontend methods merged; corewise tangent and Hessian methods; 24 `*_derivatives` methods and `docs/chunking.md` removed |
| P14 | `ea20b9b0`, 11-21 | `LeastSquaresOracle`, `LeastSquaresBatch`, the `Oracle` protocol, `pack_batch` (additive) |
| P15 | `70489fe6`, 11-21 | The backend geometry's `frame(x)` returns `(frame, centers)` |
| P14b | `959eb70b`, 11-21 | `computed_names` replaces the engine keyword `keep=`; `frame_shape` (landed after P15) |
| P16 | `eb4d5732`, 11-21 | The switch, first part: the fitting layer on the oracle; `local_model`; optimizers `(geometry, oracle, batch, x0)`; `error_table`; the translation; six model factories and `Problem` removed |
| P17 | not built | The switch, second part: examples, pages and README off the old call form; the translation deleted; `point_value_and_gradient` |
| P18 | not built | The dry port of T3Polynomial |
| P19 | not built | Documentation: the sampling-variables page and note, the paper-to-code page, release notes, `CLAUDE.md`, the glossary |
| P20 | done as K0 | Deletion of the old kernels, moved to the front of the packing arc. Its check-in with Nick on `t3_corewise_frame` is still open |
| M0 | `64465d8b`, 11-22 | The jet group letter `J` becomes `P`; input jet sizes `J_in_i` become `F_in_i` |
| M1 | `c16aa640`, 11-22 | A kind-free `data_metric` and `blocks_to_weight` (both replaced in K1); the law helpers `tests/_typing_laws.py` |
| M2 | `68c10621`, 11-23 | The data-space rule: `y`, the weight and residuals have the type of `z` |
| M3 | `4e918692`, 11-23 | Block sums weighted, `<r, M r>`; the display's ratios from them; `obj_unweighted` removed |
| M4 | `2ac0013c`, 11-23 | The 42 transposes and second-order transposes take `c`, an element of `Y` (was `residual`) |
| M5 | `fa72e22a`, 11-23 | Algebraic types in the signature comments; a Type column in the engine's table |
| K0 | `282b46a9`, 11-25 | `backend/sampling_derivatives.py` and 161 old names deleted, 98 tests with them |
| K1 | `6229d101`, 12-01 | The two weights `block_weight`, `full_weight`; `y` exact; per-kind metrics; kind and order into the batch |
| K2 | `8771fe33`, 12-01 | `backend/packing.py` (forms, packers, checkers); `frame_stack_shape` public; `RaggedOrPacked` |
| K3 | `13439805`, 12-02 | The ragged layer takes sequences only; the entries index is numpy's multi-index |
| K4 | `614676f9`, 12-03 | The frontend: `PackedVectors`; a frontend `LeastSquaresBatch` with `pack`, `unpack`; uniform methods take `PackedVectors` |
| K5 | `9bf45937`, 12-04 | The uniform backend takes packed only; masking by selection at the doors; `frame_padded_width`; the program-size gate |
| K6 | `e2dbba9b`, 12-04 | Kind-first data-preparation helpers; `aligned_padded_frame` returns four elements |
| K7 | `37415450`, 12-05 | The junk guards: the registry, hostile test helpers, the rule in `testing_strategy.md`; the same-frame guard fixed |
| after K7 | `8cea63d9`, `ba58cc4a`, `99f0d17a`, `d8bc281f`, `402ee628`, `6ade2284`, `b58752e3` (12-05) | The corewise `mask=`; the doubled `allclose`; `local_model(frame=F)` keeps the caller's frame; the padding gaps; `UNIFORM_COREWISE.randn`; the `zero_padding` keyword and the zeroing guidelines; fixes A and B |
| (seed route) | not built | A small slice: a transpose's `c` enters the engine as the seed (section 2) |
| (`from_t3`) | not built | A small slice: `UniformTuckerTensorTrain.from_t3` raises when the padded sizes `n` or `r` are below the tensor's ranks |
| V0 to V7 | proposed | The matcher arc: `typ.Any` audit; `backend/shape_patterns.py`; comment grammar and lint; comments normalized; `validate()` on patterns; the public backend; signature-check mode; the duality lints |

### Labels used as pointers

Labels are numbered per document and collide across documents; read each with its source.

- **row n.m** (2.4, 6.4, 9.6, ...): a numbered decision of the design ledger `TARGET_DECISIONS.md` (groups 0 to 9).
  **RD n**: entry n (1 to 122) of the review log `REVIEW_DECISIONS.md`, 2026-11-14 to 11-17.
- **O-1 to O-50**: open points of the Part 1 plan, answered by Nick. O-12: with both forms of a direction given, the
  public dots are the raw form; O-13: no name with a basis on a corewise call; O-18: the engine checks what it needs
  to run and nothing more; O-36: an integer `order` raises. **O1 to O6** (no hyphen): the packing investigation's.
- **N1 to N47**: rows of the Part 1 plan's table of names (N16: the argument order of the sampling functions).
  **Q1 to Q12**: questions of the data-metric plan. **"M-arc decision n"**: entry n of `M_ARC_DECISIONS.md`.
- **"decision n", KAD n**: entry n (1 to 222) of `K_ARC_DECISIONS.md`, the orchestrator's log of the K arc and after.
- **D1, D2, ...**: a design note's numbered decisions (P16's D9: the carried objective value). D1 to D23 and F1 to
  F22 are also the findings of the two reviews of the first proposal (2026-11-14).
- **F1 to F7**: the packing investigation's findings (F1: a wrong-width vector silently zero-padded).
- **G1, G2, G3**: the packing principles (section 2); G1 was briefly labelled P1. **G-1 to G-4**, with a hyphen:
  library bugs K7 found (G-1: the uniform same-frame guard).
- **E1 to E8**: the packing-plan critic's experiments (E4: non-finite padding). Also refusal rows of a prose table.

---

## 2. Ideas of the design

- **`affine_jet`**: `jets.affine_jet(ww, *directions)` builds the input jet `w + s_1 p_1 + ... + s_m p_m` (slot 0 the
  point, slot `e_j` the `j`-th direction) and returns the form it was given. It replaced the direction argument `pp`;
  "affine" is no longer a concept of the design.
- **arrows**: decision 9.5 (Nick, 2026-11-15, firm): each edge of the network carries an arrow; a leg is a plain
  index where the arrow leaves an array and a dual index where it enters; a contraction is well typed when it joins
  the two ends of one arrow; a frame's arrows point away from its store, towards the hole. Prose says "left-to-right",
  "bottom-to-top", ...; "left", "right", "up", "down" alone name stores. In no shipped file yet (owed to P19, V7).
- **base point**: `(D, L)`, the tensor itself: every left TT core over its down Tucker core.
- **basis of an edge**: the store whose basis a cut edge is written in: `L` or `R` on a bond, `D` or `U` on a Tucker
  edge. A variable's name spells it only when it is not the usual one (section 4).
- **batch**: `LeastSquaresBatch(kind, order, sample, y=None, *, block_weight, full_weight, minibatch_scale,
  drawn_indices)`, the data of a fit, with `kind` and `order` static (since K1); methods `check`, `take`,
  `data_metric`, the property `n_measurements`. The frontend class of the same name in `t3toolbox.fitting` holds
  `PackedVectors` and adds `pack`, `unpack` (K4).
- **block, block sums**: a block is one mode at one jet slot (probe), one jet slot (apply), or the whole data
  (entries); block shapes `(d,)+F`, `F`, `()`. The block sums `r_block_sumsq = <r, M r>` and `y_block_sumsq = <y, M y>`
  are one number per block, weighted since M3; the display's relative error is the square root of their ratio.
- **`block_weight`, `full_weight`**: the two weights of a fit (K1; their rules Nick's, 2026-11-25). `block_weight`: one
  number per block, exactly the block shape, never packed or masked. `full_weight`: one number per measured number,
  `z`'s shape, size 1 allowed only on the stack axes `W`, `C`. They multiply: `M = gamma * block_weight**2 *
  full_weight**2`; where an older text writes `ω` (`omega`), read `block_weight * full_weight`. They replaced one
  weight in which a size-1 axis carried meaning by broadcasting.
- **box**: `F = (n_1 + 1, ..., n_m + 1)` for the jet shape `order = (n_1, ..., n_m)`. A jet keeps each variable up to
  its own maximum power (box truncation), never to a total degree: only on a box does the corner coefficient pair jets
  with dual jets nondegenerately. Data known to a total degree go in the box with weight zero elsewhere.
- **call type, layout**: manifold (a frame `(D, U, L, R)`, directions as variations) or corewise (a point `(B, G)`);
  ragged or uniform. Both are read off the frame's structure (`frame_form`), never passed.
- **canonical**: of a packed object, having exactly zero padding. Every packer returns a canonical object.
- **carried versus made**: Nick's refinement of G2 on 2026-12-05 (decision 191, his words, firmness not recorded;
  refined by decision 198, firm): what is new in an output gets zero padding; what is carried through, handed back as
  the same thing (a tangent's frame, a caller's batch), is returned untouched. His two tests: the contract (what the
  caller expects back as "the same thing") and the practical question (what would break). Written up as guidance, not
  a rule, in `docs/contributor/padding_zeroing_guidelines.md` (made = transformer, carried = holder).
- **centers** `(Vc, Hc)`: the point's own cores written into the frame's hole, the second result of
  `t3_orthogonal_representations`. Given `Vc`, the engine reads `z` off `eta` with no sweep through `(D, L)`.
- **checker**: a backend function that checks and raises (structural) or returns a residual (numerical), and that no
  other backend function calls ("checkers, not guarantees"); the backend has no safe mode. Not the matcher.
- **`computed_names`**: `computed_names(kind, frame, want, **arguments)`, the public names a call would compute
  anyway; the oracle holds those at no extra cost. Replaced the engine keyword `keep=` (P14b).
- **contragredient**: an element of `Y` converts between Taylor and derivative coordinates the opposite way to data:
  `c_t[k] = k! c_d[k]`.
- **core directions** `(D_dot, L_dot)`: a direction in the raw form, at the base point, shaped like `D` and `L`
  (keyword `core_directions`); at a corewise point the notes write `(B_dot, G_dot)`.
- **corewise**: working on a T3's own cores `(B, G)` as plain coordinates. A corewise call passes `(B, G)` where a
  frame would go; its graph is derived from the manifold graph, so each sweep runs once, and a name carrying a basis is
  unknown there (O-13). First-class since 2026-11-20, with the trio `t3_<kind>_corewise_tangent` (`J ẋ`),
  `_corewise_transpose` (`Jᵀ c`) and `_corewise_hessian` (`∇²<c, z(x)> ẋ`).
- **corner coefficient, readout**: the coefficient of `s_1^n_1 ... s_m^n_m` in the product of a jet and a turned dual
  jet, which equals their slot-by-slot pairing. A `jet_contract` term with no `P` in its output is a readout. Older
  notes say "top coefficient".
- **covector, vector**: in the M-arc typing (Nick, 2026-11-22) the measurements `z`, `y`, `r`, `Jp` are covectors, in
  `Y*`; a transpose's argument `c` is a vector, in `Y`; the data metric maps the one to the other. (`PACKING_PLAN.md`'s
  vocabulary puts `y` in `Y`; the code puts it in `Y*`. `TYPE_CATALOG.md`'s variance by letter is a superseded draft.)
- **data metric** `M`: `M: Y* -> Y`, `gamma * block_weight**2 * full_weight**2` entry by entry; perhaps a loss Hessian
  later. Public per kind (`probe_data_metric`, `apply_data_metric`, `entries_data_metric`) and as
  `LeastSquaresBatch.data_metric(r)`; formed in one private place, `jets._metric`. Nick's principle behind it
  (2026-11-21): "any place where there is a silent conversion of a data space co-vector to vector without the option
  to use weights should be viewed as a kind of type error."
- **data space**: `Y*`, where the measurements live, and its predual `Y`. Data-space objects: `y`, the weights,
  residuals, `c`, `Jp`. "Of the type of `z`" means shaped like `z` (`y` exactly but its `C` axes may be 1; the full
  weight with `W`, `C` axes 1 or full; no `K`, except that the transposes' `c` and the data metrics' `r` may carry
  the tangent stack `K`; for `r` this reverses an answer of Nick's, unconfirmed, `09_DECISIONS.md` B.2).
- **declared graph**: the engine's knowledge as plain data: for each kind and call type, a tuple of rows
  `Rule(name, step, reads, needs, carries_K, start)` (`_GRAPHS`, six graphs). A row's driver is `'site'` (a map over
  the sites), `'left'` or `'right'` (a sweep), or `'whole'`.
- **doors**: the functions that hold the masks and select every input on entry and every output on exit: the engine,
  the oracle's own sums in `LeastSquaresOracle.query`, and `ut3_unscale_coordinates`.
- **dual jet**: a linear functional on jets, stored turned so that its pairing with a jet is a corner coefficient.
  Every tilde variable is one. Converters `probe_jet_to_dual_jet`, `apply_jet_to_dual_jet` and inverses, backend only.
- **edge**: in the network, a bond (between TT cores), a Tucker edge (TT core to Tucker core) or a mode edge (Tucker
  core to its input; older notes also say "mode edge" for the Tucker edge). In packing, the last axis of a per-mode
  object (size `N_i`, padded to `N`), the only axis with padding.
- **engine**: `backend/sampling_variables.sampling_variables(kind, frame, sample, want, order=(), y=None, ...)`, the
  one backend function that computes any named sampling variable of any kind from the declared graph, each once and
  only what is asked for; its steps are in `backend/sampling_steps.py`. It returns a tuple aligned with `want` and has
  no frontend entry. It checks structure only: unknown names, missing arguments, held shapes, and exact agreement of
  `W`, `K`, `C` across the operands that carry them (a size-1 axis would broadcast silently). Exempt from G3 "and
  from nothing else".
- **exception rule**: in the sampling layer a wrong container is a `TypeError`; a wrong count, shape, size or dtype a
  `ValueError` (orchestrator, K2, decision 85(c)); every refusal names its fix.
- **frame form, raw form**: the two forms of a direction: variations `(V, H)` and core directions `(D_dot, L_dot)`.
  Given both, the public `nu_L_dot` and `eta_D_dot` are the raw form (O-12); `Jp` reads the frame form, `Kp` the raw.
- **frame readers**: a frame is read as ragged manifold `(D, U, L, R)`, uniform manifold `(D, U, L, R, shape, masks)`,
  ragged point `(B, G)` or uniform point `(B, G, shape, masks)`. Public readers: `frame_form` (layout, call type),
  `frame_shape` (mode sizes), `frame_stack_shape` (`C`), `frame_padded_width` (`N`).
- **G1, G2, G3**: library-wide principles of the packing investigation (2026-11-24), treated in full in
  `04_DESIGN_data_space_and_packing.md`. **G1, widths**: data whose widths differ from the target's mode sizes is a
  user's bug, never a request to pad; checked on the ragged form, and automatically by the frontend's `PackedVectors`
  (agreed by Nick; author not recorded; purpose: finding F1, a silent wrong answer). **G2**: "liberal in, canonical
  out" (below). **G3, one mathematical operation per function, one return type**: a `kind` argument is split into
  per-kind functions when the computation or its structural check depends on the kind (Nick chose it as a principle,
  2026-11-24; purpose: signatures that state their types; the engine, oracle, batch, `pack_batch` and geometry
  protocol are sanctioned generic machinery).
- **grade**: what has been put into the part of the network a variable contracts: nothing (plain), a direction at one
  site (dot, `_dot`), the seed at one input (tilde, `_tilde`), or both (tilde-dot, `_tilde_dot`). Each site rule is
  multilinear, so a grade's recurrence follows from the product rule.
- **graded messages**: the refactor's name. A message is the contraction of everything on one side of a cut edge of
  the sampled network (a tree); its grade records what has been put into that side. Every sampling operation is a
  derivative of `apply`, so all are messages at some grade. The code says "sampling variable".
- **`held`, `HeldVariables`**: values handed back to the engine (`held=`) so it does not recompute them; a frozen
  record, one slot per public computed variable (`w` and private nodes excepted); shapes checked, values trusted.
  Valid for one frame and one batch.
- **`held:Jp`**: the pseudo-need of `JtJp`'s second route: holding any vector `c` of `Jp`'s shape as `Jp` gives
  `Jᵀ(M c)`. The transposes use it today (see seed route).
- **`Hp`**: the exact Hessian product, assembled by `LocalModel` from `JtJp` and `Kp`; never the Gauss-Newton product.
- **input jet**: the sample given as a jet: `ww[i]` of shape `F_in_i + W + (N_i,)`, with jet sizes of its own. There
  is no separate direction; leaves read the input clipped to the box.
- **jet**: the Taylor coefficients (never derivatives) of a quantity in `m` jet variables `s_1 ... s_m`, on `m` leading
  jet axes; slot `k`, a multi-index, holds the coefficient of `s_1^k_1 ... s_m^k_m`.
- **jet group**: the one letter `P` for all jet axes, in contraction strings and shape families; one group of any
  number of axes (decided 2026-11-17; `GroupLengths.P = m`).
- **jet shape, `order`**: a tuple `(n_1, ..., n_m)` of maximum orders; `()` means no jets. An integer raises (O-36,
  confirmed by Nick 2026-11-20). Never read from shapes, so input jets passed without `order` are read as one more
  sample axis and pass silently (a documented trap).
- **`jet_contract`**: `jet_contract(subscripts, *operands, lens, order, over_orders)`, `contract` with the jet group
  multiplying as truncated polynomials. A term is a ride (one jet operand), a product (several, truncated to the box)
  or a readout. `over_orders` is `'scan'` (a `lax.scan` over a partner's coefficients, only when `m = 1`) or `'loop'`.
- **junk**: whatever sits in padding: finite, or hostile (`inf`, `-inf`, `nan`). Only hostile junk tells masking by
  selection from masking by multiplication.
- **kind**: `'probe'` (one output vector per mode, mode `i` left open), `'apply'` (one number per sample) or
  `'entries'` (one entry per sample at an integer index; no jets). Kinds are closed in the sampling layer; the open
  extension point is the oracle (decision 3.4, 2026-11-16).
- **kind-first names**: per-kind functions `probe_...`, `apply_...`, `entries_...` that replaced helpers taking a
  `kind` string (K1, K6, by G3).
- **layer rule**: each layer takes and returns its own form, ragged a sequence of `d` arrays, uniform one packed array;
  no sampling function converts, mirrors or guesses a form; a wrong form raises, naming the converter. Nick's
  "eagle's-eye view" (2026-11-24), named by Claude, then restated by Nick as a definition and two principles: the
  container is the form; no mixing; no guessing. Purpose: packing hidden inside sampling (a user packing and
  unpacking in a loop) is almost always suboptimal and should be visible; and automatic conversion would be "a whole
  framework built to support something we do not want users to do".
- **leaf, trunk**: `xi` is the leaf below a Tucker edge (the Tucker core on its input); `eta` is the trunk above it
  (everything else). Leaves keep the input's jet sizes, clipped to the box.
- **liberal in, canonical out**: G2 (Claude's phrase; Nick agreed 2026-11-24): input padding is junk and never read;
  the padding of a sampling output is exactly zero. Its scope was narrowed to sampling and what is downstream. Read
  literally ("every output's padding is zero") it over-reached several times; since 2026-12-05 it is guidance,
  refined by carried versus made.
- **lift**: the map from a tangent direction `(V, H)` to raw core directions. Along the undamped lift (no curvature
  damping) the frame-form and raw-form dots are the same arrays.
- **`LocalModel`**: geometry, oracle, batch and regularizer at one frame; holds the frame, centers, `held` and `f`;
  each method is one `oracle.query`. Built by `local_model` (backend `local_model(geom, oracle, batch, x_cores, ...)`,
  frontend `fitting.local_model(geometry, oracle, batch, x, ..., frame=None)`), which replaced the six model
  factories in P16.
- **mask-holder, raw-array primitive, junk-creating operation**: the three kinds of public function of the packing
  investigation's ruling O6. Mask-holders receive the full `.data` with its masks and keep G2 ("the sandwich": mask
  once on entry, run mask-free steps, mask once on exit); raw-array primitives take bare arrays and state "zero
  padding in" as a precondition; junk-creating operations (factorizations) keep a private core behind two typed
  public functions.
- **masking by selection, by multiplication**: `where(mask, x, 0)` against `x * mask`. Selection never computes with
  the discarded slot, so `inf` and `nan` cannot leak (`0 * nan = nan`). The sampling layer selects since K5; most of
  the uniform library multiplies and requires finite core padding. Which should rule is open and Nick's to decide
  (`dev/OPEN_QUESTION_masking_mechanism.md`; `09_DECISIONS.md`).
- **matcher, shape pattern, `match_shapes`**: the planned matcher arc (`dev/validator/PLAN.md`, Nick's rulings in
  `dev/validator/DECISIONS.md`, 2026-12-03). A shape pattern is a shape comment made formal
  (`len=d, elm_shape=C+(ri,ni,r(i+1))`); `match_shapes(...)` checks arguments against patterns by solving for their
  variables and returns the solution (`ShapeMatch`). Not in the library. The first plan called a pattern a
  "contract"; read "checker" or "validator" in Nick's words as "matcher".
- **minibatch scale** `gamma`: `n/b` on a batch of `b` drawn from `n` samples, else 1. It is inside `M`: it multiplies
  `f`, `g`, `JtJp`, `Jp_norm_sq`, `Kp`, `f_resolution` and the block sums, not `r` or `Jp`; the regularizer is not
  scaled (O-21). The oracle owns it; the engine never sees it.
- **mirror**: the old behaviour (2026-07 to K5) in which a uniform function given ragged vectors packed them and
  unpacked its output again. Removed.
- **`mode_sizes`**: the widths `(N_0, ..., N_(d-1))` a `PackedVectors` carries beside its array (ruled 2026-11-25 with
  the packing plan; not `shape`, not `widths`).
- **oracle**: the fitting layer's extension point: a frozen description of an objective with no arrays and one
  operation, `query`. Protocol `backend.optimizers.Oracle`; the built-in `LeastSquaresOracle()` has no fields since K1.
- **packed, ragged**: the two forms of a per-mode object. Ragged: a tuple or list of `d` arrays of their own widths.
  Packed: one array, mode axis first, the edge zero-padded to a common width `N`. The container is the form
  (`packing.form_of`). Converters `pack_vectors(vectors, N=None, len_P=0)`, `unpack_vectors(packed, mode_sizes)`,
  `pack_index`, `unpack_index`. Packing loses the widths and the per-mode jet sizes.
- **`PackedVectors`**: the uniform frontend's per-mode object (K4): `PackedVectors(array, mode_sizes)`, frozen, with
  `pack`, `unpack`, `d`, `N`, `allclose`, `corewise_equal`; no arithmetic; `==` refused. Every per-mode argument and
  probe-type result of the uniform frontend is one.
- **padding**: uniform slots whose mask is false; on a per-mode object, only the edge beyond `N_i`. The zeros that
  bring jet axes to a common size are coefficients, data, not padding (O-45).
- **per-mode, per-site object**: per-mode, one member per tensor mode (the sample, the index, probe `y`, the full
  weight, `r`, `Jp`, `c`, scales); per-site, the directions, centers and held variables, in the frame's own layer.
- **plan (Part 2)**: the deferred performance object: an ordered tuple of scans over sample axes, each with a `hold`,
  plus a top-level `hold` and the `over_orders` setting (rows 7.1, 7.4). Part 1 has no `plan` argument and does no
  chunking. Earlier names: `Plan`, `SamplePlan`.
- **point route, frame route**: the objective at a point read at its raw cores (`point_objective`) or through its
  frame and centers (the model's `f`); equal to rounding. `newton_cg` carries the accepted trial's point-route value
  forward (P16's D9).
- **program-size gate**: a test (K5, `tests/test_dispatch.py::TestTheProgramIsTheSameInD`) that the compiled and the
  traced programs of the uniform engine and of the oracle's query are the same size at `d = 3` and `d = 5`, so nothing
  loops over the modes in Python.
- **query**: `oracle.query(frame, batch, want, Vc=None, variations=None, core_directions=None, held=None) ->
  (values, held)`. Required outputs `f`, `g`, `JtJp`, `Jp_norm_sq`; optional ones in `optional_outputs` (`Kp`, `Jp`,
  `r`, `r_block_sumsq`, `y_block_sumsq`, `f_resolution`).
- **`RaggedOrPacked`**: `typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)` in `backend/common.py`, "the
  form passed is the form returned". An object merely held in either form is annotated with the union written out:
  no alias for a plain union (Nick, decision 92).
- **reference module**: `backend/sampling_definitions.py`, one slow dense function per sampling variable, named as
  the variable and computed from its definition with no sweep; kept independent of the engine (pinned by a test) so
  that their errors cannot coincide. The tests' oracle; "the reference tier" in the matcher plan.
- **registry**: `tests/test_junk_coverage.py` (K7): every public uniform sampling name, and a hand-made list of
  frontend entries, must have a case run with clean and with junk padding; a new public name without one fails.
- **Riesz map**: a map from a space to its dual given by an inner product. The data metric was once named
  `data_riesz_map`; it is not called one because a weight may be zero, so `M` need not be invertible. The flip of a
  dual jet is not a Riesz map.
- **route**: one of several rows of the declared graph making the same name; the first whose `needs` are all present
  is taken, so rows run from the most specific to the least.
- **sampling variable**: an intermediate or output array of a sampling operation: the contraction of the network on
  one side of a cut edge, at some grade. Every one can be wanted and held (decision 6.4, Nick, firm). Section 4.
- **seed**: `w_tilde`, the residual made into a dual jet: multiplied by `block_weight**2 * full_weight**2` (the data
  metric at `gamma = 1`), then turned. It takes the place of one input (probe) or multiplies the ones closing bond
  `d` (apply, entries), and starts the tilde grade. The `Jp`-made seed of `JtJp` is the private `_Jp.w_tilde`.
- **seed route**: a small slice ruled by Nick on 2026-12-03 (placed after K7 and before P17; firmness not recorded):
  a transpose's `c`, of type `Y`, is to enter the engine as the seed. Today 18 wrappers hold it in the `Jp` slot (12)
  or the `r` slot (6), a `Y` in a `Y*` slot, right only because no weight is passed. Not built.
- **short node**: a private node holding only the corner slots of a tilde jet that a block readout needs
  (`_eta_tilde_top` and two others), so that the adjoint keeps the old cost.
- **site, bond**: site `i = 0 .. d-1` holds TT core `i` over Tucker core `i` over input `i`. Bond `i = 0 .. d` is the
  edge left of site `i`; bonds `0` and `d` are closed by vectors of ones, so cores with tails work.
- **size-1 principle**: a size of 1 is allowed only on stack axes (`W`, `C`), never on structural axes (the mode, the
  jet slots, the edge), and data never carry `K` (Nick, 2026-11-25). Purpose: `einsum` broadcasts a size-1 axis
  silently.
- **stores**: the four core families of a frame, `D`, `U`, `L`, `R`, named since 2026.5.0 for the side their cores
  occupy.
- **`sum_over_samples`**: on the transposes and Hessians (default `True`), whether blocks are summed over `W`; `False`
  keeps `W` first. `f`, `r_block_sumsq`, `Jp_norm_sq` are always summed. The ambient transposes default to `False`.
- **sweep**: a recurrence along the chain of bonds, through `xscan` (a real `lax.scan` only with jax on the uniform
  layout): left, bond 0 to `d` (the `mu` family), or right, bond `d` to 0 (the `nu` family), from a start value (ones
  for the plain grade, zeros for the others, the seed for apply's tilde).
- **switch, index**: an argument choosing the operation or the output type is a switch, split by G3; one choosing a
  member of a family of like terms is an index, which is data.
- **the `'w'` echo**: the engine's output `'w'`, the sample as given (for entries, the one-hot vectors). On the uniform
  layout it comes back as a zeroed copy, left so tentatively.
- **TT slack**: a uniform point whose TT rank masks are wider than its real ranks; there the direction masks must be
  the frame's, not the point's.
- **turn, flip**: reversing every jet axis: slot `k` of a turned array holds coefficient `n - k`. How dual jets and
  tilde variables are stored.
- **twins**: (1) the uniform backend sampling functions `ut3_*`, `utv_*` (19 since K5), each mirroring a ragged
  `t3_*` or `tv_*`; (2) the engine's private `_Jp.` rows, copies of the residual's adjoint path seeded by `Jp`, which
  give `JtJp`; (3) the generic twin `tests/_generic_twin.py`, an independent program the tests compare with.
- **two-hole**: the library's name for the curvature term of the exact Hessian; at the sampling level the corewise
  Hessian `t3_*_corewise_hessian`, and `Kp`.
- **two users**: the frontend (object) user and the backend (raw `.data`) user must each be able to do every important
  operation in their own layer; nontrivial logic lives in a backend function the frontend calls.
- **typed face**: a public sampling function that is one engine call with the kind, call type, layer and `want`
  fixed (for example `tv_probe_transpose`).
- **typing laws**: homogeneity tests in `tests/_typing_laws.py`: the jet law (`s_j -> ℓ_j s_j`: a `P` slot `k` scales
  as `ℓ^k`, a turned slot as `ℓ^-(n-k)`) and the input law (`w_i -> Δ_i w_i`). Necessary, not sufficient.
- **variations** `(V, H)`: a tangent direction in the frame's form: `V[i]` `(nU_i, N_i)` under `U[i]` in place of
  `D[i]`, `H[i]` `(rL_i, nD_i, rR_(i+1))` over `D[i]`.
- **`zero_padding=`**: the keyword of the uniform random constructors (default `True`); the guidelines' name for any
  keyword choosing whether a result's padding is zeroed.

---

## 3. Letters

As in the code now (shape comments, contraction strings, `docs/glossary.md` "Symbols"). Uppercase letters in a
contraction string are groups of zero or more axes; lowercase letters are single axes.

| Letter | Means now | Renamed from, or notes |
| --- | --- | --- |
| `W` | the sample stack (the probe stack): on the input jets and everything per sample | |
| `K` | the stack of directions at one frame; only on what is linear in a direction | never the derivative order (now `order`) |
| `C` | the stack of base points (the frame stack), on every core; innermost: `W + K + C` | before the refactor these blocks were written `F`, `V`, `G` |
| `P` | the jet axes, a group; also the ring of jets on the box. `P*` its dual; `P_in_i` the input jets of mode `i` | `J` until M0 (2026-11-22); before 2026-11-17/19 two groups, `T` (a full jet's order axis) and `A` (a two-slot affine axis) |
| `Q` | the dual-jet group in turned form; reserved, in no string yet | |
| `[G]` | in a family of shapes, the group `G` is present only for some variables or settings | |
| `F` | the box sizes, a concrete shape; `F_in_i` the input jet sizes of mode `i`; `F_in` a packed sample's (the largest per axis) | `F_in_i` was `J_in_i`; `len_P` was `len_J`. `F` also names a frame in `P_F`, `T(F)` |
| `J` | the Jacobian only (`J`, `Jp`, `JtJp`); `𝒥` the bare Jacobian, `J = 𝒥∘Π` | why `J` stopped naming the jet group |
| `M` | the data metric `M: Y* -> Y`; also the manifold, a collision accepted | `W` in Nick's first note |
| `X`, `X*` | the parameters (variations, or raw cores) and their dual (the blocks a transpose returns) | |
| `Y*`, `Y` | the measurements (`z`, `y`, `r`, `Jp`) and their predual (`c`, `M r`); `*` is the algebraic dual | `'` in early notes |
| `E`, `E*` | dense tensors; CP factors (the ambient transposes' result) | |
| `V_i`, `V_i*` | the input space `ℝ^{N_i}` of mode `i` and its dual; `index^d` an entries index | |
| `S` | the forward operator `S(x)` | a site group `S`, added without asking and removed 2026-11-17 |
| `a`, `b`, `i`, `o` | in the step strings: the left bond, the right bond, the Tucker edge, the mode edge | e.g. `'PWCa,Caib,PWCi->PWCb'` |
| `d`, `m` | the number of modes (and the leading supercore axis); the number of jet variables, `len(order)` | |
| `N`, `N_i` (`Ni`) | the size of mode `i`; the packed width `N >= max N_i` | |
| `nD`, `nU`, `rL`, `rR` | the widths of the down, up, left and right stores (`nD`: the Tucker factor's rows) | `nU`, `nD` swapped meaning in 2026.5.0 |
| `D`, `U`, `L`, `R`; `B`, `G` | the frame's stores; a T3's own Tucker and TT cores | T4S writes `U`, `O`, `P`, `Q` for `D`, `U`, `L`, `R` |
| `V`, `H`; `Vc`, `Hc` | the variations; the centers | T4S writes `δU`, `δG` for `V`, `H` |
| `D_dot`, `L_dot` | the raw direction at the base point (`B_dot`, `G_dot` at a corewise point) | |
| `s_j`, `k`, `k!` | the jet variables; a slot (multi-index); `k_1! ... k_m!` | |
| `gamma` (`γ`) | the minibatch scale | `gamma` was also a variable name, now `nu_L` |
| `omega` (`ω`) | in older texts, the one residual weight; read `block_weight * full_weight` | |
| `ℓ_j`, `Δ_i` | the scale of jet variable `j` (jet law); the diagonal of the input law | |
| `lead` | in packing comments, the axes between a per-mode object's jet axes and its edge | |

---

## 4. The sampling variables

**The naming rule** (decision 9.6, Nick, 2026-11-15, firm: "I want to lock in this new notation"). A name is
`<letter>[_<basis>][_tilde][_dot]`, index in brackets. The letter is the side of the cut edge that is contracted: `mu`
the left of bond `i` (sites `0 .. i-1`), `nu` the right of bond `i` (sites `i .. d-1`), `xi` the leaf below Tucker edge
`i`, `eta` the trunk above it. The basis is spelled only where it is not the usual one (`L` for `mu`, `R` for `nu`,
`D` for `xi`, `U` for `eta`), so the others are `mu_R`, `nu_L`, `xi_U`, `eta_D`; `L` and `D` are the base point's own.
The grade follows, `_tilde` before `_dot`. Step functions are named by letter and grade only and serve both bases
(Nick, 2026-11-16, firm: "There is no need for extra step functions if they literally do the exact same things with
different arguments"). In formulas: the Greek letter, the tilde, the dot above it, basis and index as subscripts
(whether the index follows the basis is not confirmed; `09_DECISIONS.md`).

**Shapes** are on the ragged layout, at index `i`: `xi`, `eta` and the blocks at a site `0 .. d-1`; `mu`, `nu` at a
bond `0 .. d`; `z`, `r`, `w_tilde`, `Jp` at a mode. A variable of the dot or tilde-dot grade carries `K` after `W`. The
uniform layout adds a leading `(d,)` or `(d+1,)` and pads. **Types** are the code's: `P` a jet on an edge; `P* turned`
a dual jet stored turned; `Y*` the measurements; `Y turned` an element of the predual, turned; `X*` a block of the
parameters' dual, before any projection. Rows follow the engine's table (`backend/sampling_variables.py`), with the
inputs first and the sums and pairs last. "lib" marks names of the 2026.5.0 kernels.

| Name | Definition | Shape | Type | Older names |
| --- | --- | --- | --- | --- |
| `w[i]` | the input of mode `i` as a jet; for entries, the one-hot vectors `e_index` | `F_in_i + W + (N_i,)` | `P_in_i⊗V_i` | |
| `y[i]` | the data (an argument); only its `C` axes may be 1 | `F + W + C + (N_i,)` | `Y*` | |
| `xi[i]` | `D[i]` applied to `w[i]`: the leaf, `D` basis | `min(F_in_i, F) + W + C + (nD_i,)` | `P` | lib `xis` |
| `mu[i]` | the left of bond `i`: `L` cores of sites `0 .. i-1` over their `D` cores and inputs; `mu[0]` the ones | `F + W + C + (rL_i,)` | `P` | lib `mus` |
| `nu[i]` | the right of bond `i`: `R` cores of sites `i .. d-1`, likewise; `nu[d]` the ones | `F + W + C + (rR_i,)` | `P` | lib `nus` |
| `nu_L[i]` | as `nu[i]` through `L` cores: the right side at the base point | `F + W + C + (rL_i,)` | `P` | `gamma` |
| `eta[i]` | the trunk above Tucker edge `i`: `U[i]` between `mu[i]` and `nu[i+1]` | `F + W + C + (nU_i,)` | `P` | lib `etas` |
| `eta_D[i]` | the trunk with `L[i]` for `U[i]` and `L` cores right: the trunk at the base point | `F + W + C + (nD_i,)` | `P` | `zeta` |
| `z[i]` | the value, mode edge `i` open: through `D[i]` from `eta_D[i]`, or through `Vc[i]` from `eta[i]` | `F + W + C + (N_i,)` | `Y*` | `phi` |
| `r[i]` | the residual `z - y` | as `z` | `Y*` | |
| `w_tilde[i]` | the seed: `turn(block_weight**2 * full_weight**2 * r)`, or a seed given | `F + W + C + (N_i,)` | `Y` turned | `w_z`; lib `ztildes` |
| `xi_tilde[i]` | `D[i]` applied to the seed | `F + W + C + (nD_i,)` | `P*` turned | `xi_z`; lib `deta_tilde` |
| `mu_tilde[i]` | `mu[i]` with the seed in place of one of inputs `0 .. i-1`, summed | `F + W + C + (rL_i,)` | `P*` turned | `mu_z`; lib `tau_tilde` |
| `nu_tilde[i]` | `nu[i]` with the seed put in | `F + W + C + (rR_i,)` | `P*` turned | `nu_z`; lib `sigma_tilde`, `sigma_hat` |
| `eta_tilde[i]` | `eta[i]` with the seed in place of one input other than `i` | `F + W + C + (nU_i,)` | `P*` turned | `eta_z`; lib `dxi_tilde`, `dxi_hat` |
| `V_tilde[i]` | Tucker block of `g`: the network with the leaf core under `U[i]` taken out and the seed put in, summed over samples | `C + (nU_i, N_i)` | `X*` | `dB_z` |
| `H_tilde[i]` | TT block of `g`: the TT core of site `i` taken out (`L` left, `R` right), the seed put in | `C + (rL_i, nD_i, rR_(i+1))` | `X*` | `dG_z` |
| `xi_U_dot[i]` | `V[i]` applied to `w[i]` | `min(F_in_i, F) + W + K + C + (nU_i,)` | `P` | the frame's `xi_dot`; `xi_t`; lib `dxis` |
| `mu_R_dot[i]` | the left of bond `i`, `R` basis, with `(V, H)` at one of sites `0 .. i-1`, summed | `F + W + K + C + (rR_i,)` | `P` | the frame's `mu_dot`; `mu_t`; lib `sigmas` |
| `nu_L_dot[i]` | the right of bond `i`, `L` basis, with the direction at one of sites `i .. d-1` (frame or raw form) | `F + W + K + C + (rL_i,)` | `P` | `gamma_dot`, the frame's `nu_dot`; lib `taus`, `nus_dot` |
| `eta_D_dot[i]` | the trunk, `D` basis, with the direction at one site | `F + W + K + C + (nD_i,)` | `P` | `zeta_dot`, the frame's `eta_dot`; lib `detas`, `etas_dot` |
| `Jp[i]` | the direction's output: `z_term(eta_D_dot, D) + z_term(eta, V)` (also a raw route) | `F + W + K + C + (N_i,)` | `Y*` | `z_t`, `phi_t` |
| `xi_dot[i]` | `D_dot[i]` applied to `w[i]` | `min(F_in_i, F) + W + K + C + (nD_i,)` | `P` | `c_xi_dot`; lib `xis_dot` |
| `mu_dot[i]` | the left of bond `i`, `L` basis, with the raw direction at one of sites `0 .. i-1` | `F + W + K + C + (rL_i,)` | `P` | `c_mu_dot`; lib `mus_dot` |
| `nu_L_tilde[i]` | `nu_L[i]` with the seed put in | `F + W + C + (rL_i,)` | `P*` turned | `gamma_tilde` |
| `eta_D_tilde[i]` | `eta_D[i]` with the seed put in; read only by the corewise gradient | `F + W + C + (nD_i,)` | `P*` turned | `zeta_tilde` |
| `xi_tilde_dot[i]` | `D_dot[i]` applied to the seed | `F + W + K + C + (nD_i,)` | `P*` turned | `xi_tz` |
| `mu_tilde_dot[i]` | the left of bond `i` with the raw direction at one site and the seed at one input (six terms) | `F + W + K + C + (rL_i,)` | `P*` turned | `mu_tz`; lib `tau_tildes_dot` |
| `nu_L_tilde_dot[i]` | the right of bond `i`, likewise | `F + W + K + C + (rL_i,)` | `P*` turned | `gamma_tilde_dot`, `nu_tz` |
| `eta_D_tilde_dot[i]` | the trunk, likewise, the seed not at input `i` | `F + W + K + C + (nD_i,)` | `P*` turned | `zeta_tilde_dot` |
| `V_tilde_dot[i]` | Tucker block of `Kp`: `D[i]` taken out, raw direction at one site, seed at one input | `K + C + (nD_i, N_i)` | `X*` | `dB_tz` |
| `H_tilde_dot[i]` | TT block of `Kp`: `L[i]` taken out, likewise (nine readouts) | `K + C + (rL_i, nD_i, rL_(i+1))` | `X*` | `dG_tz` |
| `f` | the misfit `½<r, M r>` (the engine's `M` has no `gamma`; the oracle multiplies by it) | `C` | `ℝ` | |
| `r_block_sumsq` | `<r, M r>` per block, weighted as `f` (since M3) | `(d,) + F`; apply `F`; entries `()` | `ℝ` per block | unweighted until M3 |
| `Jp_norm_sq` | `<Jp, M Jp>` | `K + C` | `ℝ` | `Jp_sumsq` |
| `g` | `(V_tilde, H_tilde)`, seeded by the residual | the pair | `X*` | |
| `JtJp` | the same blocks seeded by the weighted `Jp` (private `_Jp.*` path), or `Jᵀ(M c)` of a held `Jp` | `K + C +` the cores' | `X*` | |
| `Kp` | `(V_tilde_dot, H_tilde_dot)`: the second derivative of `<seed, z>` at the base point along `core_directions`, the seed held fixed | the pair | `X*` | |

**Notes to the table.**

- With `sum_over_samples=False` the blocks of `g`, `JtJp` and `Kp` keep `W` first: `W + [K] + C` and the core's shape.
- For apply, `z`, `r`, `w_tilde` and `Jp` are one array `F + W + [K] + C`, with no index or edge; for entries
  `W + [K] + C` (entries has no jets). The seed of apply and entries sits on the ones that close bond `d`, so
  `xi_tilde`, `mu_tilde`, `xi_tilde_dot` and `mu_tilde_dot` are zero there and are not names of those graphs (asking
  for one raises, saying so).
- On a corewise point `(B, G)` the names carry no basis: `nu`, `eta`, `nu_tilde`, `eta_tilde`, `nu_dot`, `eta_dot`,
  `nu_tilde_dot`, `eta_tilde_dot` stand for the manifold call's `nu_L`, `eta_D`, ...; `mu_R_dot` and `xi_U_dot` do not
  exist there.
- `y_block_sumsq` (`<y, M y>` per block) and `f_resolution` (`eps · (sqrt(<y, M y>) · sqrt(2f) + |f|)`, the rounding
  floor of the objective) are outputs of the oracle, not of the engine.
- Private nodes (a leading underscore; never wanted or held): the short nodes `_eta_tilde_top`, `_eta_D_tilde_top`,
  `_eta_D_tilde_dot_top`; the two forms of the shared dots, `_frame.nu_L_dot`, `_frame.eta_D_dot`, `_raw.nu_L_dot`,
  `_raw.eta_D_dot` (the scripts' `raw_nu_L_dot` was never notation); the `_Jp.*` twins.
- A tilde variable is the multiplier of the dot on the other side of its edge, in the same basis: `nu_tilde` of
  `mu_R_dot` and `eta_tilde` of `xi_U_dot` for every kind; `mu_tilde` of `nu_L_dot` and `xi_tilde` of `eta_D_dot` for
  probe only. The tilde names always mean the residual's adjoint (decision 3.3, 2026-11-16).
- Stale in the old page `SAMPLE_VARIABLES.md`: the letters `J`, `J_in_i` (now `P`, `F_in_i`); the seed as "the
  weighted residual" with one weight; the transposes' `ztildes` (now `c`, with no metric applied); its "library
  today" column (kernels deleted in K0); a public `w_tilde` with `K`; the entries index as one array; the corewise
  spellings called open (settled by O-13). Full list: survey report 08, section 7.1
  (`dev/archive/consolidation_2026-12-05/survey/08_notation_names_types.md`).

---

## 5. Renamed and removed names

Old names a reader of the archived notes is likely to meet, in alphabetical order, with what they are now.

| In the old notes | Now | When |
| --- | --- | --- |
| `_t`, `_z`, `_tz` (grade suffixes) | `_dot`, `_tilde`, `_tilde_dot` | 2026-11-14 |
| `A`, `T` (jet groups) | `P` (through `J`) | P4a, M0 |
| affine variable, affine group | retired: an input jet with two slots | P4a to P4d |
| `assemble_*`, `compute_*` (`compute_mu`, `compute_sigma_hat`, ...) | removed: the engine, with `held=` for reuse | K0 |
| `blocks_to_weight` | removed, no successor: pass a `block_weight` | K1 |
| `check_batch` (an oracle member) | `LeastSquaresBatch.check` | K1 |
| `check_sample`, `check_data` (in `jets`) | `packing.check_vectors`, `check_index`, `check_{probe,apply,entries}_data` | K2, K3 |
| `check_weight` | removed: `check_{probe,apply,entries}_full_weight`; the block weight is checked where read | K1 |
| `chunk_size`, `estimate_chunk_size`, `docs/chunking.md` | removed; chunking is Part 2's plan (`chunk_size` is accepted and dropped by the translation) | P13b, P16, K0 |
| "contract" (matcher plan, first revision) | shape pattern | 2026-12-03 |
| `core_direction` | `core_directions` | the Part 1 plan, N2 |
| `data_block_norms`, `rescale_direction`, `rescale_coordinates` (taking `kind`) | `probe_/apply_/entries_data_block_norms`, `probe_/apply_rescale_direction`, `probe_/apply_rescale_coordinates` | K6 |
| `data_metric(r, weight, minibatch_scale)`, `data_riesz_map` | `probe_/apply_/entries_data_metric`, `LeastSquaresBatch.data_metric(r)` | K1 |
| `dB_z`, `dG_z`, `dB_tz`, `dG_tz` | `V_tilde`, `H_tilde`, `V_tilde_dot`, `H_tilde_dot` | 2026-11-14 |
| `derivative_weight_to_taylor_weight` | `derivative_block_weight_to_taylor` | K1 |
| `derivatives_to_taylor`, `taylor_to_derivatives` (taking `kind`) | `probe_/apply_derivatives_to_taylor`, `probe_/apply_taylor_to_derivatives` | K6 |
| `dxis`, `detas`, `sigmas`, `taus`, `mus_dot`, ... (2026.5.0 kernels) | the "Older names" column of section 4 | K0 |
| `evaluate`, `oracle.evaluate` | `oracle.query` | 2026-11-16 |
| `gamma`, `gamma_dot`, `gamma_tilde`, `gamma_tilde_dot` (variables) | `nu_L`, `nu_L_dot`, `nu_L_tilde`, `nu_L_tilde_dot`; `gamma` is now the minibatch scale | 2026-11-15 (9.6) |
| `GaussNewtonModel` | `LocalModel` | 2026.3.0 |
| `Hp` meaning Gauss-Newton | `JtJp`; `Hp` is `JtJp + Kp` | 2026-11-14 |
| `is_packed`, `pack_if_ragged`, the `Vectors` alias | removed (the layer rule) | K5 |
| `J` (jet group), `J_in_i`, `len_J` | `P`, `F_in_i`, `len_P` | M0 |
| `jet_to_dual_jet`, `dual_jet_to_jet` | `probe_/apply_jet_to_dual_jet`, `probe_/apply_dual_jet_to_jet` (backend only) | K1 |
| `Jp_sumsq` | `Jp_norm_sq` | 2026-11-16 |
| `keep=` (engine keyword) | `computed_names(kind, frame, want, **arguments)` | P14b |
| `least_squares_problem`, `Problem`, `LeastSquaresSetup` | removed: `LeastSquaresOracle`, `LeastSquaresBatch`, `local_model` | P16 |
| `LeastSquaresBatch(sample, y, weight, ...)` | `LeastSquaresBatch(kind, order, sample, y, *, block_weight, full_weight, ...)` | K1 |
| `LeastSquaresOracle(kind, order)` | `LeastSquaresOracle()`; kind and order on the batch | K1 |
| mode edge, meaning the Tucker edge | Tucker edge (a mode edge is now Tucker core to input) | 2026-11-16 |
| `mu_dot`, `xi_dot`, meaning the frame's dots | `mu_R_dot`, `xi_U_dot` (`mu_dot`, `xi_dot` are now the raw dots) | 2026-11-15 (9.6) |
| `nu_dot`, `eta_dot`, meaning the frame's dots | `nu_L_dot`, `eta_D_dot` (on a corewise point `nu_dot`, `eta_dot` are names again) | 2026-11-15 (9.6) |
| `obj_unweighted` | removed | M3 |
| `omega`, `ω`, `weight` | `block_weight` and `full_weight` (`ω = block_weight * full_weight`) | K1 |
| `order=0`, any integer order | `order=()`, `order=(n,)` | P4a |
| `pack_sample`, `pack_data`, `_pack_data_space` | `uniform_fitting.pack_batch(batch, N=None)`, `packing.pack_vectors` | K1, K5 |
| `PerSite`, `DataSpace` (planned) | `common.RaggedOrPacked` | K2 |
| `phi` | `z` | 2026-11-14 |
| `pp` (a direction argument) | input jets; `affine_jet(ww, *directions)` | P4b |
| `probe_model`, `apply_model`, ... (six factories) | `fitting.local_model` | P16 |
| `residual` (a transpose's argument), `ztildes` | `c` | M4 |
| `SamplePlan`, `Plan`, `plan=` | not built: Part 2's plan | |
| `sampling_derivatives.py` | deleted | K0 |
| `SamplingKind`, `PROBE`, `APPLY`, `ENTRIES`, `ProbeKind`, the `*DerivativesKind` and `Uniform*Kind` classes | removed: `LeastSquaresOracle` with `LeastSquaresBatch(kind, ...)` | P16, K0 |
| `sum_over_probes` | `sum_over_samples` | N16 |
| `tau_tilde`, `sigma_tilde`, `sigma_hat`, `deta_tilde`, `dxi_tilde`, `dxi_hat` | `mu_tilde`, `nu_tilde`, `nu_tilde`, `xi_tilde`, `eta_tilde`, `eta_tilde` (the letter under the tilde moved) | 2026-11-14 |
| top coefficient | corner coefficient | 2026-11-19 |
| `tv_precompute_*_frame_sweep`, the sampling `*_from_sweep` functions | removed: the engine with `held=` | K0 |
| `ut3_operations.pack_vectors`, `unpack_vectors` | `packing.pack_vectors`, `unpack_vectors` | K2, K5 |
| `vecs` (apply's sample) | `ww` | N16 |
| `W` (the data metric) | `M` | 2026-11-22 |
| `widths`, `shape` (of a packed object) | `mode_sizes` | 2026-11-25 |
| `zeta`, `zeta_dot`, `zeta_tilde`, `zeta_tilde_dot` | `eta_D`, `eta_D_dot`, `eta_D_tilde`, `eta_D_tilde_dot` | 2026-11-15 (9.6) |
