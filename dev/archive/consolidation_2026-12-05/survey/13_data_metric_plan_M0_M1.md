# Survey 13: the sampling audit, the data-metric plan (2026-11-21 to 22), and slices M0 and M1

Surveyed 2026-12-05. Documents read in full: the audit, the plan, its response file and its seven review rounds, the
M0 and M1 design notes, design reviews and handovers, and `M_REVIEWER_HANDOFF.md`. The M0/M1 review rounds and the M1
response were read by verdict, headings and their deferred or minor points (the coordinator's depth rule). Read
outside the set, briefly, to settle who decided what and what changed later: `implementation/LOG.md:1232-1425`,
`TARGET_DECISIONS.md:829-936`, `implementation/M_ARC_DECISIONS.md` (whole), `git log`, and the current
`t3toolbox/backend/jets.py`. Other surveys cover those files; here they are cited only as pointers.

Paths below are relative to `dev/graded_messages/` unless they start with `t3toolbox/`, `tests/`, `docs/` or `dev/`.

**Vocabulary used throughout** (defined once here):

- **The kinds**: the three sampling operations. `probe` leaves one mode open (output: `d` vectors), `apply`
  contracts every mode with input vectors (a number), `entries` reads one entry.
- **Jets**: Taylor coefficients of a polynomial in `m` jet variables `s_j`. `order = (n_1, …, n_m)`; the **box**
  `F = (n_1+1, …, n_m+1)` is the shape of the jet axes; slot `k` is a multi-index in the box. **Taylor coordinates**
  store `a_k`; **derivative coordinates** store `k! a_k`, with `k! = k_1!…k_m!`.
- **The stacks**: `W` the samples, `K` a stack of tangent directions at one frame, `C` a stack of base points (the
  frame stack). The probe output has a last **edge** axis of size `N_i` (mode `i`'s size).
- **Block**: one jet slot of one mode (probe), one slot (apply), or the whole (entries). The old weights had one
  number per block: shapes `(d,)+F`, `F`, `()` (the **block form**). A **full-form** weight has the shape of the data.
- **The engine**: the graded-messages sampling engine (`sampling_variables`, `sampling_steps`, `jet_contract`) built
  in Part 1. **The oracle**: `LeastSquaresOracle` / `LeastSquaresBatch` in `t3toolbox/backend/fitting.py`, which
  returns `f`, `g`, `JtJp`, `Jp_norm_sq`, `Kp` for a batch.
- **Turned form / dual jet**: the engine's internal storage of a dual element, slot `k` holding `c_{n-k}`, so a
  pairing becomes the corner coefficient of a jet product. `w_tilde` and the "tilde" variables are in this form.
- **O-nn, 2.5, 6.7**: numbered entries of `TARGET_DECISIONS.md` (the refactor's decision ledger).
- **The writer / the reviewer / the coordinator**: agents. The writer revised the plan, the reviewer critiqued it,
  "the coordinator" and "Claude" are the orchestrating session.

---

## 1. Inventory

| path | what it is (≤15 words) | dates | status | disposition |
|---|---|---|---|---|
| `SAMPLING_AUDIT.md` | Audit of sampling functions' typing, weights, placement; findings and options for four decisions | 2026-11-21 | RECORD (its §4.3 and §5 items 3–4 are the only full statement of the still-open decisions 3 and 4) | FOLD (decisions 3, 4; the typing scheme; D4–D9, P1–P4) |
| `DATA_METRIC_PLAN.md` | Plan of the M arc: data metric, weight forms, typed transposes, lightweight typing, slices M0–M5 | 2026-11-21 to 22 | SUPERSEDED in part by the packing rulings (`PACKING_REFACTOR.md`; `TARGET_DECISIONS.md:898-927`): §2–§4's weight forms and `data_metric`'s signature. §1, §5, §9 still REFERENCE | FOLD (§1 maths, §9 typing and laws, §8 record) |
| `DATA_METRIC_PLAN_RESPONSE_r1.md` | The writer's answers to review rounds 1, 3, 5/6, 7 (one file, four parts) | 2026-11-22 | RECORD | ARCHIVE |
| `DATA_METRIC_PLAN_REVIEW_r1.md` | Round 1: NOT YET, 15 findings (3 blocking): reading rule, `W`'s home/scale, silent errors | 2026-11-21 | RECORD | ARCHIVE |
| `DATA_METRIC_PLAN_REVIEW_r2.md` | Round 2: SIGN OFF; reading rule verified by script; four minor points | 2026-11-22 | RECORD | ARCHIVE |
| `DATA_METRIC_PLAN_REVIEW_r3.md` | Round 3 on §9: NOT YET; laws verified; two false claims; input law derived | 2026-11-22 | RECORD (holds the measured law tables) | ARCHIVE |
| `DATA_METRIC_PLAN_REVIEW_r4.md` | Round 4: SIGN OFF on §9; four minor points for M1 | 2026-11-22 | RECORD | ARCHIVE |
| `DATA_METRIC_PLAN_REVIEW_r5.md` | Round 5 on the notation pass: NOT YET; rename scope, M0 split, letter collisions, Q1 | 2026-11-22 | RECORD | ARCHIVE |
| `DATA_METRIC_PLAN_REVIEW_r6.md` | Round 6: SIGN OFF; counts reconciled; `λ` collision; Q12 asked | 2026-11-22 | RECORD | ARCHIVE |
| `DATA_METRIC_PLAN_REVIEW_r7.md` | Round 7: SIGN OFF on the decided plan; writer-settled items flagged for Nick | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M0_DESIGN_NOTE.md` | M0 rename map, script method, bit-for-bit evidence plan, four asks | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M0_DESIGN_REVIEW.md` | Reviewer's critique of M0's design: sound; per-test counts, local baseline | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M0_HANDOVER.md` | What M0 changed, evidence (round trip, battery, tally), gate results | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M0_REVIEW_r1.md` | M0 review: SIGN OFF, independent identity/battery/mutant checks, two minor points | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M1_DESIGN_NOTE.md` | M1 design: `data_metric`, `blocks_to_weight`, law helper, grammar, five asks | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M1_DESIGN_REVIEW.md` | Critique of M1's design: sound; four should-fix points | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M1_HANDOVER.md` | What M1 built, tests, 15 mutants, gate, tally of 37 nodes | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M1_REVIEW_r1.md` | M1 review r1: NOT YET (mixed-precision bridge; deleted comment block) | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M1_RESPONSE_r1.md` | Implementer's fixes for M1 r1 | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M1_REVIEW_r2.md` | M1 review r2: SIGN OFF | 2026-11-22 | RECORD | ARCHIVE |
| `implementation/M_REVIEWER_HANDOFF.md` | Reviewer's handoff for a successor: state at M2 part 2, review method, watch list | 2026-11-22 | SUPERSEDED by the M2–M5 records (the arc finished) | FOLD (the review method, a short paragraph), then ARCHIVE |
| `implementation/m0/` (7 files + `__pycache__`) | `rename.py` (the scripted rename, both directions), `residual.py` (leftover-`J` scan), `battery.py` (bitwise behaviour battery), `tally.py` (per-node test-outcome comparison of two `pytest -v` logs), `edit_log.tsv` (1,579 edits), `baseline_v.log.gz`, `tally_baseline_vs_m0.txt` | 2026-11-22 | TOOL / DATA. **`tally.py` is still used**: M2 parts 1–5, M3, M4, M5 tallies all ran it, and `K_BRIEF.md:112` prescribes its pattern for the K arc | KEEP `tally.py` (move to a tools place); ARCHIVE the rest |
| `implementation/m1/` (2 files) | `mutants.py` (M1's 15 mutants), `tally_m0_vs_m1.txt` | 2026-11-22 | DATA | ARCHIVE |

---

## 2. What was done

**2026-11-21, the pause after P16** (`implementation/LOG.md:1232-1316`). Nick asked why `t3_probe_corewise_hessian`
has no weights, asked for weights to be "first-class in all these functions", stated the type-error principle, and
proposed reorganizing the sampling functions by object and by metric need, refined the same day to "whether it depends
on the objective function" (quotations in §6). Claude corrected its own earlier claim that the transposes apply "half
of the Riesz map": the jet flip is a change of representation, not a metric. Nick asked that the audit be done by an
agent "to preserve Claude's context".

**2026-11-21 23:16, `8411095d`: the sampling audit** (`SAMPLING_AUDIT.md`, against tree `2802b490`). One agent,
read-only, one script (adjoint identities to 1e-16; the engine with a weight equals `J^T(ω² r)`; the corewise Hessian
equals a difference quotient of the transpose to 5e-9). Findings in §3 and §5 below. Four decisions put to Nick.

**2026-11-21 23:48, `aaee0b04`: decisions 1 and 2 taken by Nick** (`TARGET_DECISIONS.md:829-837`); Claude's first
draft of `DATA_METRIC_PLAN.md`.

**The plan's seven review rounds, 2026-11-21 23:48 to 2026-11-22 12:55** (commits `7035eaab` r2 sign-off,
`68705f49` §9 folded in, `c3f37d34` r3, `68f3389f` r4 sign-off, `ccf10b0a` notation decided, `ffa4ad58` r5/round 6,
`7df348c0` r6 addendum, `bfc1f4e2` Nick's first answers, `b52de045` T3Polynomial study, `2844cfa1` Q1/Q12, `b92368c3`
Q7, `b6f27424` Q5/Q7/Q8, `b5a848d5` Q3, `973fb3a3` r7 sign-off, `44af966b` `blocks_to_weight` and `stack_shape`,
`ccc6cb44` defaults and block sums, `f3d1e827` "plan complete"). What each round changed is tabled in §4.

**2026-11-22, M0: the `J -> P` rename.** Started `368ba3b4` 12:57; designed `745231d5` 13:09; committed **`64465d8b`**
15:50 (49 files, +3,395/−868, mostly the gzipped baseline log and the scripts). Fresh implementer and reviewer (Opus
5.5, high effort), the reviewer kept for the arc (`LOG.md:1380`).
- `t3toolbox/backend/contractions.py`: the jet group letter `J` → `P` in the grammar (`_JET_GROUPS`, the parser, its
  messages and doctests). 205 grouped subscript literals renamed.
- `GroupLengths.J` → `.P` (kept as the first field; `GroupLengths(J=…)` now raises `TypeError`).
- Public backend keyword `len_J` → `len_P` on `ut3_operations.pack_vectors` and `pack_if_ragged` (unreleased).
- 20 suffixed locals plus `factors_J`, `lead_J` (377 uses; e.g. `mu_JWCa` → `mu_PWCa`).
- `J_in_i` / `J_in_j` / `J_in` / `J_IN` → `F_in_i` / `F_in_j` / `F_in` / `F_IN` (~180 lines); the packed input shape
  `(d,)+F_in+W+(N,)`, `F_in` defined once in `pack_vectors` as "the largest `F_in_i` on each jet axis".
- Tests: the test-local jet ring `J = Jets(order)` → `ring` (146 uses); new `test_no_literal_names_the_retired_J`
  (static guard; `contract` would otherwise run a stale `J` string as just another group); a floor in
  `test_every_P_literal_is_a_jet_contract_literal`; the retired `J` raising beside the retired `T`.
- Docs: `docs/glossary.md` Symbols (`P` row extended; new rows `Q`, `F`, `M`, `Y`/`Y*`, `γ`, `ℓ`, `[G]`; `m` row) and
  `docs/naming_conventions.md` "Index letters" (`P`, `Q`, `J` the Jacobian only, the shape rule, `[G]`).
- Method: one token-level script (`m0/rename.py`), 1,579 edits in 37 files, logged; inverse round trip empty;
  residual scan; battery of 23,577 outputs bitwise equal and 154,550 `einsum` calls identical (sha256 of call logs);
  reviewer's own battery and 8 mutants; per-node test tally: exactly 2 nodes differ, both expected.
- Gate (`-n 2`): suite 1,898 passed, 5 skipped, 1 xfailed, 90,945 subtests (baseline 1,897 / 90,942); 321 module
  doctests; quickstart; 47 pages; 14 examples; Sphinx `-W` clean. One review round, SIGN OFF.

**2026-11-22, M1: the new functions (additive).** Design note `cb3c0fdc` 15:54; rulings `b5d5a786`; review r1 NOT YET
`a115b301`; committed **`c16aa640`** 17:24 (17 files, +1,670/−274); handoff `0bd6bac9`.
- `t3toolbox/backend/jets.py`: new public `data_metric(r, weight, minibatch_scale)` and `blocks_to_weight(kind, order,
  blocks, y)`; private `_omega_squared` (beside the old `_squared_weights`, kept until M2); the backend converters
  `jet_to_dual_jet` / `dual_jet_to_jet` retyped in their docstrings (code unchanged); module text in five groups.
- `t3toolbox/backend/fitting.py`: `LeastSquaresBatch.data_metric(r)`.
- `t3toolbox/fitting.py`: re-exports `data_metric`, `blocks_to_weight`; `jet_to_dual_jet` and `dual_jet_to_jet`
  removed from the namespace entirely; the frontend `dual_jet_to_jet` and its safe-mode zero check (O-20) deleted.
- `docs/contributor/signature_style.md`: the type-first comment grammar.
- Tests: new `tests/test_data_metric.py` (oracle an explicit `np.ndindex` loop; bitwise bridge to the old block
  weighting in every float32/float64 pairing), `tests/_typing_laws.py` (the law helper; not `_typing.py`, which
  CPython shadows), `tests/test_type_laws.py` (laws plus negative controls); `test_dispatch` new jit test (98
  subtests); `TestFrontendDualJetToJet` deleted. 15 of 15 mutants killed.
- Gate (`-n 2`): suite 1,918 passed, 5 skipped, 1 xfailed, 91,249 subtests; 323 module doctests; 47 pages; 14
  examples; Sphinx clean. Tally: 37 nodes differ, all expected (27 new, 7 deleted, 2 dropping exactly a frontend call,
  1 doctest-coverage count).
- Review: r1 NOT YET (mixed-precision mutant L4 survived; an unrelated comment block, "Layer dispatch for the model…",
  deleted by accident from `t3toolbox/fitting.py`); fixed; r2 SIGN OFF.
- No existing number changed; no caller switched (that was M2).

**2026-11-22, after M1**: Nick: "Go ahead with M2 and continue through the rest of the M slices, unless a major issue
arises. Please track decisions you make…" (`LOG.md:1418-1423`), which created `M_ARC_DECISIONS.md` (M0 and M1 entered
as entries 1–12). `M_REVIEWER_HANDOFF.md` was written later the same day, after `M2_part2_REVIEW_r1.md`.

**CI state** for `64465d8b` and `c16aa640`: not recorded in these documents.

**What later replaced M1's surface** (verified in `t3toolbox/backend/jets.py` at `ae7db51d`): `data_metric` and
`blocks_to_weight` no longer exist. The metric is split by kind, `probe_data_metric(order, r, block_weight,
full_weight, minibatch_scale)`, `apply_data_metric`, `entries_data_metric`, with `M = γ·block_weight²·full_weight²`;
the batch has the metric of its kind as its method `data_metric`; the converters are per kind
(`probe_jet_to_dual_jet`, `apply_jet_to_dual_jet` and inverses; entries has none). This came from the packing arc
(`TARGET_DECISIONS.md:898-927`), not from the documents surveyed here.

---

## 3. The design as it stands

### 3.1 The spaces and maps (plan §1, 9.0; notation decided by Nick 2026-11-22)

| Symbol | Meaning | In the code |
|---|---|---|
| `X` | the model (parameter) space: a frame's variations `(V, H)` on the manifold, or raw cores `(B, G)` at a corewise point | directions `p`, `ẋ` |
| `X*` | its algebraic dual | the blocks the transposes return; the oracle's `g`, `JtJp`, `Kp` before projection |
| `Y*` | the measurement space; `J` lands here | `z`, `y`, `r = z − y`, `Jp` |
| `Y` | its predual (`Y** = Y`) | the transposes' argument `c`; `M r` |
| `J: X -> Y*` | the tangent forwards, `J = dz(x)` | `tv_*`, `*_corewise_tangent` |
| `J^T: Y -> X*` | the metric-free transposes, `<J^T c, ẋ> = <c, J ẋ>` | `tv_*_transpose`, `*_corewise_transpose`, `*_ambient_transpose` |
| `M: Y* -> Y` | the data metric, `γ·diag(ω²)` (a loss Hessian later, perhaps) | `data_metric` (M1); today the per-kind metrics |
| `R_X: X -> X*` | the parameter metric; `R_X^{-1}` is `geometry.project` | unchanged |

- **`*` is the algebraic dual** (Nick, Q10: "these are algebraic duals"; `'` "slips in from topological duals").
  Nick's original note wrote `W: Y' -> Y`; `W` became `M` (W is the sample stack) and `'` became `*`.
- **Which side is the "covector".** In Nick's typing the *measurements* are the covectors: `z`, `y`, `r`, `Jp` live in
  `Y*`. The transposes' argument is in `Y`, the vector side. `M: Y* -> Y` is what Nick called the "co-vector to
  vector" conversion. This is why the argument is not named `covector` (writer, response r1 §3).
- **Concretely**, per sample: apply `Y* = P`, `Y = P*`; probe `Y* = ⊕_i P⊗V_i*`, `Y = ⊕_i P*⊗V_i` (probe is apply with
  mode `i` left open: `Hom_P(P⊗V_i, P) = P⊗V_i*`); entries `ℝ` and `ℝ`. `V_i = ℝ^{N_i}` is mode `i`'s input space;
  `E = ⊗_i V_i*` the tensor, `E* = ⊗_i V_i` CP factors. In the arrays, an element of `Y` and one of `Y*` have the same
  shape (probe: `d` arrays `F+W+C+(N_i,)`; apply `F+W+C`; entries `W+C`); they differ in how they transform (§3.6).
- **The pairing** of `Y` with `Y*` is slot by slot on Taylor coefficients, `<c, a> = Σ c·a` over modes, slots, samples
  and the edge, one pairing per element of `K` and `C`. It holds no metric. The flip in the dual-jet converter only
  represents this pairing as a corner coefficient (audit 3.0, verified to 1e-16).
- **The objective and the oracle's outputs**: `f = ½<M r, r>`, `g = J^T M r`, `JtJp = J^T M J p`,
  `Jp_norm_sq = <M Jp, Jp>`, `Kp = d(J^T c)[p]` at `c = M r`. The **minibatch scale `γ`** is inside `M` (O-21): 1 on
  a full batch, `|W|/b` on a draw of `b` samples. Every `M`-bearing output carries `γ` (`f`, `g`, `JtJp`, `Jp_norm_sq`,
  `Kp`, `f_resolution`, and from M3 the block sums); `r` and `Jp` do not. So `J^T(M r)` equals the oracle's `g` on any
  batch. `f_resolution = eps·(√<y, M y>·√(2f) + |f|)`.
- **Objective-free maps contain no `M`**: the forwards, tangents, transposes and second-order transposes (42 public
  functions renamed in M4). `M` belongs to the objective (`data_metric`, the oracle, the optimizers). The engine's
  `weight` argument is the oracle's channel into the engine; no objective-free public function passes it.
- **The one silent metric left on the parameter side**: the ambient transposes return CP factors in `E*`; read as a
  tensor (`from_canonical`) they are identified with `E` by Hilbert-Schmidt (audit G; plan 9.1).

### 3.2 Why the silent conversion was "a type error" (Nick's principle)

Nick, 2026-11-21 (`LOG.md:1250`): "any place where there is a silent conversion of a data space co-vector to vector
without the option to use weights should be viewed as a kind of type error." The audit's reading (`SAMPLING_AUDIT.md`
§1, D1, D4):
- Before the arc the transposes and corewise Hessians took an argument named `residual`, documented "of the type of
  `z`" (`Y*`), and their frontend docstrings called the output "the usual Gauss-Newton `J^T r`". To produce an element
  of `X*` from `r ∈ Y*` one needs a map `Y* -> Y`, which was silently the identity: the functions computed `J^T W r`
  with `W = I` and no way to pass `W`.
- The numbers were right if the argument is read as `c ∈ Y`; the declared type was wrong. The harm: a user with
  weights who follows the docstrings computes the unweighted gradient, with no error.
- A second trap shows the types matter (D4): a `Y` element converts between Taylor and derivative coordinates the
  *opposite* way to data. With `r_d[k] = k! r_t[k]`, the pairing forces `c_t[k] = k! c_d[k]`, so a `Y` element
  converts by `taylor_to_derivatives`. Both natural calls (`transpose(derivatives_to_taylor(r_d))`, `transpose(r_d)`)
  are wrong. The repository's two hand-built examples
  (`examples/fit_hilbert_from_apply_derivatives.py:142-144`, `…_flat.py:137-139`) do it correctly.
- Nick's clarification (`TARGET_DECISIONS.md:891-893`, 2026-11-22): the principle concerns "the *absence of the
  option* of weights; a default of ones in the natural coordinates is not silent in that sense."

**The resolution chosen (decision 1, the audit's option T-a)**: the transposes take `c ∈ Y` and contain no weight; the
conversion `Y* -> Y` is a separate, visible, first-class call that takes the weight. The weighted gradient is
`J^T(data_metric(r, ω, γ))`. Note that Nick's first request was weights "first-class in all these functions"; the
adopted design places the weight beside the functions, not in them (the audit argued this follows from his own
"objective dependence" refinement, `SAMPLING_AUDIT.md` §5 item 1).

### 3.3 `data_metric` and `blocks_to_weight` as decided and built in M1 (later replaced; see 3.5)

- `data_metric(r, weight, minibatch_scale) -> γ·ω²·r`, elementwise, `Y* -> Y`. No `kind` or `order` (the full-form
  weight broadcasts positionally; the flip is the engine's). Both factors required, `None` written out means ones or
  scale 1. Defined in `t3toolbox/backend/jets.py` (which imports only `contractions` and `common`, so the engine and
  the oracle both reach it with no import cycle), re-exported by `t3toolbox.fitting`, not re-exported from
  `backend/fitting.py`. As built: a tuple `r` pairs with a tuple weight of exactly `len(r)` or an array with
  `shape[0] == len(r)` (a mode axis of 1 raises); equal rank per pair, each weight axis 1 or `r`'s size (a weight never
  grows `r`); `weight=None` gives `γ r` for any `r`, `K` included; a `K`-stacked `r` with a weight raises by rank; a
  packed `r` with a tuple weight raises naming `pack_batch`; `γ` must be 0-d and is cast to the result dtype; the
  dtype is the lower precision of `r` and `ω`. Private core `_omega_squared` casts then squares, "the one place `ω²`
  is formed".
- `LeastSquaresBatch.data_metric(r) = data_metric(r, self.weight, self.minibatch_scale)`: the common call, which
  cannot forget the scale.
- `blocks_to_weight(kind, order, blocks, y)`: places per-block values (`(d,)+F` probe, `F` apply, `()` entries) on the
  leading jet axes (after the mode axis for probe), size 1 on `W`, `C` and the edge, reading only `y`'s rank. It was
  how every block-shaped quantity (equalizing weights, per-mode noise levels, old pinned weights) became a weight.
  `data_block_norms` and `equalizing_weight` stayed block-shaped.
- **The rule for data-space objects (Q5, Q8)**: every data-space object (`y`, `ω`, residuals) has the type of `z`: the
  same rank, each axis 1 or `z`'s size, never `K`, probe mode count exactly `d`, no block form. Per-element data on a
  stack (`y` with full `C`) followed, lifting P16's narrowing (one `y` shared across a stacked model).

### 3.4 Other settled points from the plan, still current unless 3.5 says otherwise

- **`c`**: the transposes' and second-order transposes' argument is `c` (Q2), in 42 functions (backend 21: `tv_`,
  `utv_`, `t3_`/`ut3_` corewise transposes and Hessians, `t3_*_ambient_transpose`; frontend 21). Confirmed in today's
  code (`t3toolbox/backend/probing.py:131, 301`). No `weight` parameter added.
- **Taylor coordinates everywhere (Q7)**, one conversion at the boundary (data and weight together); every stored copy
  stays in Taylor coordinates; a data-relative weight is computed *after* converting the data. Documented in
  `prepare_derivative_data`, `data_metric` and the pages. Nick's reason: how T3Polynomial uses jetted probe fitting
  (`T3POLYNOMIAL_JET_USE.md`, outside this set).
- **Defaults principle** (Nick, 2026-11-22): "'unweighted' or 'default' means weights of 1.0 in the natural coordinates
  of the object in question." So `prepare_derivative_data(weight=None)` returns the factorials `k!` (ones on
  derivatives).
- **The input is `ω`**, squared inside (Q6); `ω` may be zero (drops entries; `M` is then not invertible, so "Riesz
  map" overclaims, which is why the name is "data metric").
- **Weighted block sums** (Nick, 2026-11-22): `r_block_sumsq`, `y_block_sumsq` keep their names and become
  `<., M .>` per block, `γ` inside. "A plain sum of squares of a data-space element does not type without a metric."
  O-21's plain sums superseded. The display shows `‖ω⊙r_b‖/‖ω⊙y_b‖` (Q4); its `(unwt …)` figure is dropped; an
  all-zero-weight block shows `—`. (Built in M3; the released `obj_unweighted` parameter of `format_newton_iter` was
  removed with no shim, `M_ARC_DECISIONS.md` entry 20, accepted by Nick.)
- **One frontend representation of `Y` (Q9, 9.2)**: slot coordinates only. The dual-jet converters are frontend-private
  and backend-public ("the backend user needs this to work with held edge variables"), retyped as converters between
  slot coordinates and the engine's turned form, "for `w_tilde` and the held tilde variables, never for a transpose".
  This supersedes O-20 (the frontend safe-mode zero check); the backend's division by zero is the only behaviour.
- **`J -> P` (M0) and what `P` means**: `P` is the space of jets on the box `F` (Taylor coefficients with the product
  truncated to `F`): both the ring and its group of axes, the letter of the jet axes in contraction strings. `P_in,i`
  is the input jets of mode `i`, on their own box `F_in,i` (read clipped to `min(F_in,i, F)`). `J` now means only the
  Jacobian (`J`, `Jp`, `JtJp`, `held_Jp`) — the reason for the rename. `Q` is reserved for the dual-jet group in the
  turned form, from Part 2's typed grammar on; not used in code. `F` stays the box sizes; it also names a frame in
  older glossary symbols (`P_F`, `T(F)`). **Spelling**: `F_in_i` in code, comments and docstrings; `F_in,i` only in
  glossary prose. **Shape rule** (M0, `naming_conventions.md`): a concrete shape spells the sizes (`F`, `F_in_i`,
  `min(F_in_i, F)`); a family of shapes spells the group (`P + W + [K] + C + (size,)`). **`[G]`** in a family of
  shapes marks a group present only for some variables or settings; any group may be empty.
- **Other letters** (9.0): `γ` the minibatch scale (not `s`, which names jet variables); `ℓ_j` the jet-law scale per
  jet variable (not `λ`, the regularizer's); `Δ_i` the input law's diagonal; `ℝ` the reals (`R` is the right store);
  `e ∈ {1, N_i}` a probe data array's edge size; `k!` has no letter. Accepted collisions: `M` with the manifold `M`
  (Nick declined `Ω`, "physical domains in applications"); `P`/`Q` with T4S's left/right TT cores.

### 3.5 What the packing arc revised (pointers; `TARGET_DECISIONS.md:898-927`, the maintainer's rulings of 2026-11-24/25)

The documents surveyed here do not themselves record these revisions; the ledger and the code do:
- **Weights**: "`block_weight` (one number per block) and `full_weight` (of `z`'s shape), multiplied; a size of 1 is
  allowed exactly on stack axes (`W`, `C`), never on structural ones; `y` is exact on `W`. This supersedes Q5 and Q8
  … and row 2.5." So the block form is back as a first-class factor; `blocks_to_weight` is gone; a size-1 edge or jet
  axis is no longer legal in a full weight (current `probe_data_metric` docstring: "the mode, the jet axes and the edge
  exact").
- **The public metric is split by kind** (`probe_data_metric`, `apply_data_metric`, `entries_data_metric`),
  "superseding Q1 and Q3's kind-free `data_metric`". The current signature takes `order` and both weights.
- **The batch knows its kind**: `kind`, `order` move into the batch, with `check`, `take`, `n_measurements`,
  `data_metric` as methods.
- **The container is the form** (tuple = ragged, one array = packed; no guessing), and the checkers moved to
  `backend/packing.py`.
- In the current code `probe_data_metric`'s `r` is typed `F+W+[K]+C+(Ni,)`, i.e. a `K` stack is now accepted, where
  Q3 said "no `K`; raises by rank". Whether this was a ruling or follows from the split is not in my documents.
- M1-era rulings 7, 10, 13(d), 13(e) and the one-array-for-ragged-probe form of `blocks_to_weight` /
  `prepare_derivative_data` were "overtaken by the packing rulings" (`M_ARC_DECISIONS.md:87-90`).

Not revised as far as these sources show: decision 1 (`c ∈ Y`, no weight in the transposes), `*`, the notation,
`P`/`F_in_i`, Taylor coordinates, the defaults principle, the weighted block sums, frontend-private converters (now
per kind), §9's typing and laws.

### 3.6 Lightweight typing (plan §9, folded in by Nick 2026-11-22)

Nick folded in Claude's typing ideas 1, 2 and 6; ideas 3 and 4 went to Part 2 (§5).
- **9.1 Types in signature comments** (Q11, backend and frontend: "arguably more important in the backend, since we
  have less guardrails there"). Grammar, changed in `docs/contributor/signature_style.md` in M1: `# <role>: <type>,
  len=<n>, elm_shape=<…>`, type first (it was "`len` first"); the type names the element when `len=` follows; a
  placement or dtype tag (`HOST bool, static`) after the shape; algebraic types in Unicode (`⊗`, `⊕`, `ℝ`, `*`),
  identifiers in ASCII (`omega`, `gamma`). Function types: `*_apply: ∏_j P_in,j⊗V_j -> P`; `*_probe: ∏_j P_in,j⊗V_j ->
  ⊕_i P⊗V_i*`; `*_entries: index^d -> ℝ` (an index is a basis vector, not an element of `V_i`); `dense_*: E × inputs
  -> Y*`; tangents `X × inputs -> Y*`; transposes `inputs × Y -> X*`; **second-order transposes** (the corewise
  "Hessians") `inputs × Y × X -> X*`, bilinear; ambient transposes `inputs × Y -> E*`; `M: Y* -> Y`; the oracle's `r`,
  `Jp ∈ Y*`, `g`, `JtJp`, `Kp ∈ X*`, scalars `ℝ`. The engine's types go in a type column of `sampling_variables.py`'s
  variable table (a user page), not in `dev/SAMPLE_VARIABLES.md`; `w_tilde` is "`Y`, turned"; other tilde variables
  "carry `Y`'s jet axes, turned" (they sit on edges).
- **9.2** One frontend representation of `Y` (§3.4).
- **9.3 Transformation-law tests** (`tests/_typing_laws.py`): homogeneity tests, "necessary, not sufficient"; dense
  oracles stay primary.
  - **Jet law** `s_j -> ℓ_j s_j`: a `P` slot `k` scales `ℓ^k` (`z`, `y`, `r`, `Jp`, input jets); a `P*` slot `ℓ^-k`
    (`c`, `M r`, and `ω`, so `f` is invariant); a turned slot `ℓ^-(n-k)`; `X`, `X*` unchanged. Catches a missing,
    double or one-axis flip and a jet/dual-jet swap. Needs `ℓ_j ≠ 1`, distinct, some `n_j ≥ 1`. Does **not** catch a
    Taylor/derivative mix.
  - **Input law** `w_i -> Δ_i w_i`: Tucker cores and down-store/variations `· Δ_i^-1`; their duals `· Δ_i`; TT parts
    unchanged; probe `Y*` arrays `Δ_i^-1 ·`, probe `Y` arrays `Δ_i ·`; apply unchanged; entries `/ ∏ Δ_i[n_i]` (dual:
    `·`); ambient CP factors `Δ_i ·` (entries: as a tensor only). Catches `c` treated as `V_i*`, and wrong
    co-/contravariance. Holds for metric-free maps only (not `MANIFOLD.project`, `retract`, `inner`, `frame(x)`,
    `t3svd`); on a shared geometry `Δ_i` equal within groups; on the uniform layout `Δ` arbitrary on padding.
  - **Neither law catches** the probe transpose called with `c` and the sample swapped (an exact symmetry of both);
    the right/wrong adjoint doctests remain the only guard.
  - Library instances: `rescale_coordinates` / `t3_unscale_coordinates` are the input law; `rescale_direction` is the
    jet law (O-40). Audit D8 (rescaling the direction changes the loss) is the jet law applied to a fixed `ω`.

---

## 4. Decisions

### 4.1 What each plan review round changed

| Round | Verdict | What changed in substance |
|---|---|---|
| r1 (`…REVIEW_r1.md`) | NOT YET, 15 findings, 3 blocking | Demanded one stated reading rule for an elementwise weight (block form vs `y`-shaped, by rank; stacks inserted before the probe edge); the public `W` must handle stacks, include the minibatch scale (O-21), and live at `jets` level to avoid an import cycle; one helper under all `ω²` sites. Found three silent wrong answers (factorials right-aligned on the wrong axes; `pack_batch` zero-padding a size-1 edge; `take` not reshaping the weight); "D4 cannot arise" too strong; counts 21+21 not 18+15; named the reversed decisions 2.5 and 6.7 ("exact shape only"); the display's meaning changes (new question); reference module and dense oracle must be extended independently; resliced M1–M4 |
| response r1 | — | All accepted. Refinement: probe mode count stays exact (keeps the one 6.7 point Nick had confirmed). Scale passed as an explicit array argument, both factors required (not the batch form, which `jets` cannot import). `covector` rejected as a name (measurements are the covectors). Display: recommend new weighted sums, keep O-21's plain sums |
| r2 | SIGN OFF | Reading rule verified by brute force (exact). Minor: an eighth `ω²` site; keeping M1 green; uniform engine never takes a ragged weight; rejection test needs `W` distinct from `F` |
| §9 drafted (Nick folds in typing ideas 1, 2, 6) | — | Lightweight typing added |
| r3 | NOT YET, 7 findings, 2 blocking (both false claims in Claude's draft) | "One public representation of `P*`" false: the turned form stays public in the backend (`w_tilde`, `HeldVariables`) → converters frontend-private, backend-public, O-20 superseded. The input law does not catch the residual/sample swap; neither does the jet law. Derived and verified the parameter-side input law. Asked for one dual symbol, completed function-type table, M5 comments-only slice, Q9–Q11 |
| r4 | SIGN OFF | Minor: entries' ambient law holds for the tensor, not per factor; converters' two readings; tilde variables are not elements of `Y`; add "In brief" |
| Nick's notation (2026-11-22) and writer's round 5 | — | `W`→`M` for the metric, `J`→`P` for the jet group; writer recommended `apply_data_metric` |
| r5 | NOT YET, 4 findings | The rename missed most of its scope (suffix locals, the public `len_J`, test literals); split it into its own slice **M0**; letter collisions `s`, `R`, `D`; `apply_data_metric` parses as "the apply kind's data metric" |
| response round 6 | — | `γ` for the scale, `ℝ`, `k!` slot by slot; recommendation moved to `data_metric`; M0 created |
| r6 | SIGN OFF | Minor: `λ_j` collides with the regularizer → `ℓ_j`; `data_metric` as a noun returning `M r` breaks a pattern; M0's evidence should be mechanical (round trip); `J_in_i` is Nick's call → Q12 added |
| Nick's answers, round 7 | — | Rule rewritten to "type of `z`, full form only" (Q5/Q8), no block form; `blocks_to_weight` proposed; slices recut (M2 as one atomic switch; M3 the display) |
| r7 | SIGN OFF | Flagged writer-settled items for Nick: `blocks_to_weight` name and form; converters' `K` behaviour (corrected to "raise only with a weight"); `stack_shape=()`, `prepare_derivative_data(None)`, M3 names; strengthened M2's gate (old weighted tests reproduce pre-M2 numbers; reference pinned to brute force first) |
| last decisions | — | `blocks_to_weight`, `stack_shape=()` decided; defaults principle; weighted block sums supersede plain; `unwt` dropped. "No question open" |

### 4.2 Decision table

| source | decision | who | how firm | purpose and limit | still in force? |
|---|---|---|---|---|---|
| `LOG.md:1250` | The type-error principle (quoted §3.2) | Nick, his own words (2026-11-21) | not recorded; clarified 2026-11-22 (absence of the option, not defaults) | purpose: no hidden Riesz map between data covector and vector | yes |
| `LOG.md:1301` | The dividing line for placement is objective dependence, not metric need | Nick, his own words (2026-11-21) | tentative ("a proposal, not a decision", `LOG.md:1283`) | the ambient space is implicitly Hilbert-Schmidt almost everywhere | as a principle; placement (decision 3) unresolved |
| `TARGET_DECISIONS.md:829`, audit decision 1 | Transposes take `c ∈ Y`, paired slot by slot, no weight inside; a first-class public function applies `W` in the fitting layer | Nick, agreeing to a recommendation (audit T-a) | not recorded | objective-free maps hold no objective metric | yes. Note: reverses the letter of his first request ("weighting first-class in all these functions") |
| `TARGET_DECISIONS.md:833`, audit decision 2 | `W` an elementwise diagonal weight broadcastable to `y`; block forms are broadcast cases; covariance out of scope | Nick, agreeing to a recommendation | not recorded | per-sample and per-entry weighting | **REVISIT**: revised twice (Q5/Q8 removed block forms; packing restored them as `block_weight`) |
| response r1 §1; r2 | Reading rule: block form or full form told apart by rank | agent (reviewer, writer) | — | keep old forms valid | no, superseded by Q5/Q8 |
| `TARGET_DECISIONS.md:839` | Notation: `P`/`Q` jet groups, `F` box, `M` data metric (collision accepted, `Ω` declined), `[G]` | Nick, his own words (2026-11-22) | not recorded | retire letter collisions (`J` Jacobian, `W` samples) | yes |
| plan Q10 | `*` is the algebraic dual | Nick, his own words ("these are algebraic duals") | not recorded | — | yes |
| plan Q11 | Types in backend and frontend signatures | Nick, his own words ("arguably more important in the backend") | not recorded | — | yes (M5 built) |
| plan Q12 | `J_in_i` → `F_in,i`; `J` means only the Jacobian | Nick, agreeing to a recommendation (raised by reviewer r6 so that it would not be a Claude ruling) | not recorded | — | yes |
| plan Q1 | Public `M` named `data_metric` | Nick ("equally good"), after first picking `data_riesz_map` from an earlier draft; Claude asked him to reconfirm | tentative in tone ("equally good") | — | **REVISIT**: overruled by the packing arc (split per kind) |
| plan Q2 | Argument `residual` → `c` | Nick, agreeing to a recommendation | not recorded | `residual` names a `Y*` role | yes |
| plan Q3 | `data_metric(r, weight, minibatch_scale)`, elementwise, no `kind`/`order`, both factors required, no `K`; batch method; home `jets`, re-exported by `t3toolbox.fitting` | Nick, his own words (2026-11-22), on Claude's recommendation | not recorded | forgetting the scale is a visible `None` | **REVISIT**: superseded (per-kind, `order` back, two weights, `[K]` accepted in today's `r`) |
| plan Q4 + "Defaults, and the block sums" | Display ratio weighted; block sums become `<., M .>` per block; O-21's plain sums superseded; `(unwt …)` dropped | Nick, his own words | not recorded | "a plain sum of squares … does not type without a metric" | yes (M3); cost: a released parameter removed with no shim |
| plan Q5, Q8 | Every data-space object has the type of `z`, each axis 1 or `z`'s size, never `K`, full form only, constructor from blocks; per-element stacked data | Nick, his own words (he "leans to the full form only"), Claude recommending | not recorded | one rule, no reading trap | **REVISIT**: superseded by packing (block × full; size 1 only on `W`, `C`; `y` exact on `W`); it had itself reversed 2.5/6.7 ("exact shape only") |
| plan Q6 | The weight input is `ω`, squared inside | Nick, agreeing to a recommendation | not recorded | matches `1/σ`, equalizing weights, the display | yes |
| plan Q7 | Taylor coordinates everywhere, one conversion at the boundary; weight computed after converting data | Nick, agreeing to a recommendation (option (i) of the T3Polynomial study) | not recorded | the real risk is mixing stored derivative copies | yes |
| plan Q9 | Dual-jet converters frontend-private, backend-public; supersedes O-20 | Nick, his own words | not recorded | razor: backend users hold tilde variables | yes (now per kind) |
| "the last names" | `blocks_to_weight(kind, order, blocks, y)`; checkers' `stack_shape=()` | Nick, agreeing to a writer proposal (reviewer r7 insisted it go to him) | not recorded | — | **REVISIT**: `blocks_to_weight` gone after packing |
| "Defaults, and the block sums" | "'unweighted' or 'default' means weights of 1.0 in the natural coordinates"; so `prepare_derivative_data(weight=None)` returns `k!` | Nick, his own words | stated as "a general principle" | — | principle yes; the function's form overtaken by packing |
| plan §9 preamble; `TARGET_DECISIONS.md:931` | Typing ideas 1, 2, 6 folded into the plan; 3, 4 carried to Part 2 | Nick | not recorded | — | yes |
| response r3 #6 | Types land in a comments-only slice M5; M1 writes the grammar | agent (writer, "Decided") | — | review the notation once | done |
| r5 #2 | The rename is its own slice M0, before M1 | agent (reviewer), accepted | — | keep M1's diff readable | done |
| plan §7; r7 | M2 is one atomic switch, built in parts on a side branch | agent (writer), endorsed by reviewer | — | a half-switched representation is a silent wrong answer | done |
| r3 #5 | The grammar change lands in `signature_style.md` in M1, not P19 | agent (reviewer) | — | a durable contributor rule | yes |
| plan §7 | Glossary and naming entries written in M0, not P19 (routing rule: a decision's durable record) | orchestrator (Claude) recommendation (`TARGET_DECISIONS.md:847`), agents | — | — | yes |
| `M_ARC_DECISIONS.md` 1–5 | M0: `F_in_i` spelling; shape rule; `ring`; static guard + floor; local baseline | orchestrator (Claude) | Nick "raised no objection" 2026-11-24 | — | yes |
| `M_ARC_DECISIONS.md` 6 | `_with_K` moved from M1 to M2 | orchestrator | no objection | no dead code | done |
| `M_ARC_DECISIONS.md` 7, 10 | Packed `r` with tuple weight raises; exact mode count, axis check, 0-d scale | orchestrator (10 from reviewer findings) | — | — | overtaken by packing rulings |
| `M_ARC_DECISIONS.md` 8 | Batch method raises by rank on block weights until M2 (not converting) | orchestrator | — | do not revive the reading rule | moot after M2/packing |
| `M_ARC_DECISIONS.md` 9 | Frontend converters out of `t3toolbox.fitting`'s namespace entirely | orchestrator | no objection | "private" = unreachable | yes |
| `M_ARC_DECISIONS.md` 11 | Algebraic types in Unicode, identifiers ASCII | orchestrator; Nick "agreed" 2026-11-24 | firm (explicit) | uniform M5 | yes |
| `M_ARC_DECISIONS.md` 12 | Law helper named `tests/_typing_laws.py` | orchestrator | no objection | CPython shadows `_typing` | yes |
| `M_ARC_DECISIONS.md` 25 (later, M5) | The `T3Tangent` transposes return `X*` in a `T3Tangent` container | orchestrator; Nick: "left as it is for now; a known pun" | tentative ("for now") | — | yes, with **REVISIT** (audit P1, a type pun Nick tolerates for now) |
| plan out-of-scope; audit §5 items 3, 4 | Audit decisions 3 and 4 not decided | Nick, "kept pending" (`M_ARC_DECISIONS.md:113`) | — | — | open (§5) |

Routine entries not given rows: the counts and blast radii corrected across rounds r1, r5, r6, r7; the M0/M1 test
mechanics (mutants, tallies); the M1 r1 fixes (mixed-precision bridge test; restored comment block).

---

## 5. Open items

**A. The audit's decisions 3 and 4 (open; kept pending by Nick, `M_ARC_DECISIONS.md:113`; scheduling: unscheduled, but
the `t3_corewise_frame` check-in that depends on 3 "stays after P19", `TARGET_DECISIONS.md:922-923`).**

1. **Decision 3: where the corewise sampling operations live, and how they are represented.**
   (`SAMPLING_AUDIT.md` §2 rows D, E, F; N2; §4.3; §5 item 3; `LOG.md:1283-1302`.)
   - *The question.* The corewise forwards (`t3_/ut3_*_corewise_tangent`, TT/UTT `.*_corewise_tangent`), transposes
     (`*_corewise_transpose`) and second-order transposes (`*_corewise_hessian`) act on the tangent space of the flat
     "corewise" manifold at a point `x = (B, G)`. Since P16 the corewise geometry's frame *is* the point, so that
     tangent space is the point's core space. The library holds these operations twice: (i) as methods of
     `TuckerTensorTrain` / `UniformTuckerTensorTrain` taking raw core pairs (O-49: "a frontend corewise direction is
     the pair of core tuples only"); (ii) as `T3Tangent` operations at `COREWISE.frame(x) = (B, G, G, G)`
     (`t3_corewise_frame`), which compute the same `J ẋ` through the four-store frame with duplicated sweeps through
     `G`. Route (ii) is what `fitting.LocalModel` uses on `COREWISE`.
   - *Nick's proposal* (2026-11-21, "a proposal, not a decision"): separate functions by the object they act on (a
     manifold point with the base modules, a tangent in the tangent layer; corewise as a flat manifold) and by
     objective dependence. "This refactor is the easiest time to reorganize sampling functions."
   - *Options.* **L1-p**: stay on TT/UTT with raw pairs (today, O-49). **L1-t**: make them tangent operations of
     `COREWISE`, taking a `T3Tangent` at the corewise frame; reverses O-49, keeps `t3_corewise_frame`, moves 12
     frontend methods, backend unchanged, the P19/P20 check-in redone. **L2** (by objective dependence): all corewise
     operations are objective-free, so nothing moves. **L3-maintainer**: forwards and transposes stay methods; the
     Hessians become functions in `t3toolbox.fitting` (`fitting.probe_corewise_hessian(x, ww, c, x_dot, …)`), 6
     frontend methods move, and consistency would move `inner_product_corewise_hessian` too. **L3-Claude**: Hessians
     stay methods (renamed, see 4); objective-dependent operations stay in `fitting`/`optimizers`.
   - *The audit's assessment.* "Act on a point or on a tangent" cannot decide corewise (N2): it gives no
     recommendation between L1-p and L1-t. Its "minimal and principled" combination (§4.4: T-a + R-0 + L2(ii) +
     L3-Claude) keeps the Hessians as methods. Claude's view (`LOG.md:1271-1275`): the corewise Hessian needs only a
     data covector, like the transpose, so it belongs with the methods; the objective-dependent Hessian of a fit is
     already in the fitting layer.
   - *Coupled item (audit P4).* The geometry's curvature members (`curvature_precompute(frame, misfit_gradient, …)`,
     `tangential_curvature`, which applies `t3_inner_product_corewise_hessian` at a covector) are the same case: if
     the corewise Hessians count as objective-free, so do these; if they move to fitting, these do too.

2. **Decision 4: the names** (`SAMPLING_AUDIT.md` N1, N3, §5 item 4; `LOG.md:1275`).
   - *Settled parts*: the argument (`residual` → `c`, Q2, built in M4); the frontend status of the dual-jet converters
     (Q9). The backend converter names were "left with decision 4" by the plan; they have since been renamed per kind
     by the packing arc (`probe_jet_to_dual_jet`, …), so that part may be moot (see §7).
   - *Open: the name "Hessian".* `*_corewise_hessian(x, ww, c, ẋ) = d(J(x)^T c)[ẋ]`, the second derivative of
     `φ_c(x) = <c, z(x)>`. It does not depend on any objective (verified against a difference quotient of the
     transpose, 5e-9). The plan's prose already calls them "second-order transposes". The same naming covers the
     released `t3_inner_product_corewise_hessian` / `ut3_…` (Hessian of `θ -> <z, Φ(θ)>`, `t3_linalg.py:857`, released
     2026.3.0, plus `_from_sweep` variants). Candidates: `*_corewise_transpose_tangent` (fits the `_tangent` stem of
     O-48, keeps "transpose" where the covector enters); `*_corewise_second_adjoint` (the AD term); keep
     `*_corewise_hessian` with a docstring that leads with `φ_c`; Claude's earlier `*_corewise_transpose_derivative`.
     Scope: 12 sampling names (unreleased) plus 4 `inner_product` names (released: a rename needs deprecation). The
     audit: "a rename should cover both families, or neither" (N3); it lists candidates without choosing. Nick's lean
     (from L3) was that "Hessian-related" operations are objective-dependent; Claude's view is that the problem may be
     the name only.

**B. Carried to Part 2.**

3. Types in `jet_contract`'s grammar: a group letter for dual jets in turned (Frobenius) form, `Q`, beside the jet
   group; products of jets give jets, a `Q` operand makes the product `Q`, a readout needs exactly one `Q`, two are an
   error; checked once per cached string (`TARGET_DECISIONS.md:931-936`; plan §9 preamble). Note the ledger text
   still writes the jet group as `J` (pre-M0).
4. Types on the declared graph: each engine variable and step signature typed (`P⊗…`, `Q⊗…`, `X*`), checked at import
   (same source).
5. An operator data metric (within-mode mass matrices or quadrature weights for probe, correlated slots, a nonlinear
   loss's Hessian): audit R-2, "Part 2 at the earliest"; the plan scopes out a non-diagonal `M` (covariance) and
   nonlinear losses. Only an argument typed `Y` (decision 1) leaves room for it. A typed `DataMetric` class was
   mentioned as a possible later form (response round 6, §4; audit T-c). Unscheduled beyond "Part 2 at the
   earliest".

**C. For P19 (the documentation slice).**

6. P19 gains: §1's typing, the data metric, the data-space rule, Q7's recipe (plan §6 "Docs"); the 9.1 function-type
   table goes to a page (`M_ARC_DECISIONS.md` entry 25). Note the rule of §2 is superseded (§3.5): document the
   current rule, not the plan's.
7. `docs/entries_apply_probe.md:157,166` gives the Riemannian gradient as `MANIFOLD.project(op_transpose(r, …))` with
   `W = I` (audit D1); `transposes.md`, `entries_apply_probe.md`, `naming_conventions.md` to be rewritten (audit
   §4.1).
8. One sentence that `rescale_direction` is a weight change (audit D8): it leaves `ω` fixed, so it changes the loss,
   equivalent to weight `ω_k ℓ^k`; the two routes are not redundant in floating point (conditioning).
9. Per-sample weighting via input scaling (audit D5) — moot now that full weights exist; listed only in case P19
   wanted it.
10. `equalizing_weight`'s relative floor depends on the coordinates (Taylor widens the spread by up to `n!`); advice
    "rescale the direction first, then equalize" stated beside the recipe (plan §4). Check it reached the docs.
11. `docs/naming_conventions.md`'s lowercase-`t` / `trs` jet-axis paragraph still describes the old
    `sampling_derivatives.py` kernels; M0 added a pointer only; rewrite in P19/P20 (`M0_HANDOVER.md` §5).
12. Optional (M0 review minor 2): the glossary's `[G]` example writes the concrete shape `F + W + [K] + C`; as a family
    it would read `P + W + [K] + C`, matching the naming page.
13. The CHANGELOG/upgrade notes owed from this arc: `residual=` → `c=`, positional calls unaffected, no shim
    (`M_ARC_DECISIONS.md` 24); `format_newton_iter`'s fourth argument removed (entry 20); the frontend
    `jet_to_dual_jet` / `dual_jet_to_jet` gone (not in 2026.5.0, so no break note, per `M1_DESIGN_REVIEW.md`
    decision 4); P16's stacked-`y` narrowing, lifted by M2 (`LOG.md:1240`).

**D. Caveats a later slice must respect.**

14. No scaling law catches the probe transpose called with `c` and the sample swapped; keep the right/wrong adjoint
    doctests (plan 9.3).
15. The laws hold for metric-free maps only (not `MANIFOLD.project`, `retract`, `inner`, `frame(x)`, `t3svd`); on a
    shared geometry `Δ_i` equal within groups; the jet law misses Taylor/derivative mixes (plan 9.3).
16. The checkers cannot see weight axes given in another order when their sizes coincide (`check_weight`'s
    documented limit, plan §2); tests must use distinct and equal sizes.
17. The engine's stack check excludes `y` and `ω` (plan §2) — but M2 found the plan's "any other mismatch fails in
    broadcasting" false for rank and added a structural check (`M_ARC_DECISIONS.md` 13(a)).
18. `pack_if_ragged` must never zero-pad a size-1 edge (it would put the value on entry 0 only; plan §4, r1 finding
    6). Possibly moot now that the full weight's edge is exact (§3.5); unknown.

**E. Not scheduled, from the audit.**

19. **P1**: `T3Tangent` holds both `X` and `X*` (the tangent transposes return an ungauged cotangent typed as a
    `T3Tangent`). Nick: "left as it is for now; a known pun" (`M_ARC_DECISIONS.md:107`). Unscheduled.
20. **P2**: `R_X` is fixed per geometry; `T3FrameWeights` (the Grasedyck–Kramer frame metric) cannot be plugged into
    a `Geometry`, so a preconditioned manifold needs a hand-written geometry. Unscheduled.
21. **D6**: no input-space weighting exists anywhere; for probe an input metric `M_i` would act as a data metric
    `M_i^{-1}` on that mode; the only route is scaling the inputs. Unscheduled, not asked for.
22. **N4**: `backend/jets.py` mixes objective-free input jets and checkers with objective-side weights; audit L2(ii)
    proposed splitting it or documenting its weight half as fitting-side. The packing arc moved the checkers to
    `backend/packing.py`; whether the split question is closed is unknown.
23. Audit D9: `obj_unweighted` added slots of different units — resolved by dropping `(unwt …)` (M3). Listed only for
    completeness.
24. Per-sample `sample_weight` factor: to the backlog after Part 2 (`TARGET_DECISIONS.md:925`, packing rulings). It
    descends from audit D5/R-1.

**F. Items from `M_REVIEWER_HANDOFF.md` (M2/M3 watch list, 2026-11-22); probably resolved in M2 parts 3–5 and M3,
which other surveys cover. Listed so they can be checked off:**

25. M2 part 2: the join across the modes in `_pack_data_space` untested; rerun the packing mutant.
26. M2 part 3: re-pin M1's bitwise bridge test against the written-out old formula; M1's L4 mutant must still fail;
    factorials on the leading jet axes with distinct and equal sizes.
27. M2 part 4: `take` with a partly broadcast weight against index loops; `f_resolution` over `z`'s shape; `pack_batch`
    never zero-pads an edge of 1; oracle-test batches feed the engine too.
28. M2 part 5: battery `--compare` (bitwise by default; `f`, `Jp_norm_sq`, `f_resolution` to 1e-13; jit 1e-12;
    optimizer runs with exact counts, stop reasons, 1e-10 iterates); the translation's 19 pins; diff audit.
29. M3: stacked models with shared `y` had a display ratio off by `√|C|` (`r_block_sumsq` sums over `C`,
    `y_block_sumsq` counts `y` once). `M_ARC_DECISIONS.md` 13(c) says M3 fixes it.

**G. Small leftovers from M0/M1.**

30. `dev/graded_messages/scripts/review/term_stacks_check.py` no longer runs after M0 (uses `len_J`, `GroupLengths(J=…)`).
    A record; archive or fix.
31. `InputLaw.ambient` (the ambient transposes' law, comparing entries' output as a tensor) was deferred from M1 to M4
    (`M1_HANDOVER.md` §4). Whether M4 built it: not in my documents.

---

## 6. Story material

- **The trigger** (2026-11-21, `LOG.md:1235-1238`): Nick asked why `t3_probe_corewise_hessian` has no weights. "almost
  all fits will involve data-space weights of some kind, so weighting should be first-class in all these functions.
  Let's work in a pause after P16 to discuss this more."
- **His typing** (`LOG.md:1271-1274`): "the transpose should take a vector. J: X -> Y', J^T: Y'' -> X' or Y -> X'. The
  (Gauss-Newton) Hessian: Hgn = J^T W J, where W: Y' -> Y is the Riesz map. We need to get this all settled and typed
  consistently. I think we may be mixing and matching Banach space transposes with Hilbert space transposes."
- **His motive for reorganizing now**: "This refactor is the easiest time to reorganize sampling functions. Let's get
  it right now instead of having to break things again if we do it later." (`LOG.md:1292-1293`)
- **A turning point**: the request was "first-class in all these functions"; the outcome is the opposite placement
  (no weight in any objective-free function; a separate first-class metric), reached through his own refinement that
  the line is objective dependence. Claude also corrected itself: the jet flip is representation, not half a metric.
- **Speed**: audit to "plan complete" in about 13 hours (2026-11-21 23:16 to 2026-11-22 12:55), seven review rounds,
  twelve questions all answered by Nick that morning in about an hour (12:04 to 12:55). M0 and M1 were then designed,
  built, reviewed and committed the same afternoon (M1 committed 17:24).
- **Agents**: one auditor; a writer/reviewer pair for the plan; a T3Polynomial study agent (Q7); for M0/M1 a fresh
  implementer and a reviewer kept for the whole arc (Opus 5.5, high).
- **Mistakes caught**: two false claims in Claude's §9 draft (round 3); the plan's undercounts (18 vs 42 functions;
  rename scope missing 377 locals and a public keyword); M1 accidentally deleted two unrelated blocks while deleting a
  class/function (restored); the plan's helper name `_typing.py` collides with a CPython module.
- **Name churn** of the public metric: `weigh` → `data_riesz_map` (Nick picked it from an earlier draft) →
  `apply_data_metric` → `data_metric` ("equally good") → split per kind, `probe_/apply_/entries_data_metric`. The
  kind-prefixed name rejected in round 5 because it "parses as the apply kind's data metric" came back when that
  reading became true.
- **Weight-form churn**: "exact shape only" (2.5, 6.7) → block or full form by rank (r1) → full form only, size 1 on
  any axis (Q5/Q8) → block weight × full weight, size 1 only on stack axes (packing, 2026-11-24/25).
- **M0's evidence standard**: a pure rename of 1,579 tokens proven by an inverse round trip, 23,577 bitwise-equal
  outputs, identical hashes of 154,550 `einsum` calls, and a per-test node tally, because "every number unchanged"
  through tolerance tests "cannot show bit-for-bit equality" (r6).

---

## 7. Doubts

- **Plan status line vs reality.** `DATA_METRIC_PLAN.md:1-7` says "The plan is complete: no question is open." That is
  true of its own §8 but the audit's decisions 3 and 4 stay open (the plan scopes them out at `:12-14`); and §2–§4 were
  later superseded by the packing rulings without any status note in the plan. A reader of the plan alone would take
  `data_metric` and `blocks_to_weight` as current.
- **The plan is stale on two M2 findings**: §2's "any other mismatch fails in broadcasting" (false for rank,
  `M_ARC_DECISIONS.md` 13(a)) and §4's literal `f_resolution` sum (undercounts by `|W|`, 13(c)).
- **`K` in `r`**: Q3 decided "`r` has no `K`; raises by rank"; today's `probe_data_metric` types `r` as
  `F+W+[K]+C+(Ni,)`. I could not find, in my documents, the ruling that changed this.
- **Backend converter names and decision 4**: the plan left them to decision 4; the packing arc renamed them per kind.
  Whether Nick considers that part of decision 4 settled is not recorded.
- **`TARGET_DECISIONS.md:931-936`** (Part 2 typing) still writes the jet group as `J` and the parameter dual as `X'`,
  pre-M0 and pre-Q10 notation.
- **Counts that differ between documents** (all reconciled in the reviews, harmless): module doctests with `residual=`
  17 vs 18 (a `docs/_build` hit); suffixed locals 253 vs 377 vs "22 names against 21"; rejection table "4 legal / 15
  raise" (block rule) vs "2 legal / 17 raise" (type-of-`z` rule); the audit's "15 frontend methods" is 21.
- **`M_REVIEWER_HANDOFF.md`** is a snapshot at M2 part 2 and is stale as a status; its method section is still
  accurate.
- **Who decided `blocks_to_weight`'s output form** (one `d`-leading array for a ragged probe `y`): `M_ARC_DECISIONS.md:89`
  calls it "unlogged"; the plan presents it as part of a decided signature. Overtaken in any case.
- **Firmness**: none of Nick's 2026-11-22 answers carries firmness words beyond "a general principle" (defaults) and
  "equally good" (Q1); the table marks them "not recorded".
