# Survey H: what the graded-messages refactor already plans, on four questions of the validator's design

Written by Claude (a survey agent of the validator-planning session) on 2026-12-03, 16:25 CT. Read-only on the
library and on `dev/archive/graded_messages_2026-12-05/`. Tree: `graded-messages` at `b7f54141` (K4 squashed as `614676f9`; the next
slice is K5). One new script, `dev/validator/tools/h_kind_alts.py` (the grouping of section 1); one light script of the
refactor's was run (`scripts/review/arrow_type_check.py`, section 3.4). The `file:line` of `survey/F_comment_lint.jsonl`
and `survey/signature_corpus.jsonl` were taken on `k4-wip` with K4 part R uncommitted; spot checks (`data_preparation.py:133`,
`:200`, `:283`, `:395`, `jets.py:1103`, `sampling_variables.py:1899`, `fitting.py:221`, `:480`, `packing.py:873`,
`sampling_definitions.py:3093`, `sampling_steps.py:1094`, `backend/fitting.py:146`) match `b7f54141` line for line.

Abbreviations (all under `dev/archive/graded_messages_2026-12-05/` unless a path is given):
**PR** `PACKING_REFACTOR.md`; **PP** `PACKING_PLAN.md`; **PPN** `PACKING_PLAN_NOTES.md`; **TD** `TARGET_DECISIONS.md`;
**DMP** `DATA_METRIC_PLAN.md`; **SA** `SAMPLING_AUDIT.md`; **TC** `TYPE_CATALOG.md`; **SV** `SAMPLE_VARIABLES.md`;
**P1P** `PART1_PLAN.md`; **KAD n** entry n of `implementation/K_ARC_DECISIONS.md`; **MAD n** entry n of
`implementation/M_ARC_DECISIONS.md`; **KOH** `implementation/K_ORCHESTRATOR_HANDOFF.md`; **LOG** `implementation/LOG.md`;
**HO** `dev/HANDOFF.md`.

---

## 1. Unbundling by kind

**Answer.** The unbundling is not one slice: K1 already split the weight-carrying helpers (the metric, the dual-jet
converters, the derivative-data preparation), K2/K3 replaced the kind-switched checkers, K5 deletes `pack_sample(kind,
...)`, and **K6 splits the last five public helpers** (`derivatives_to_taylor`, `taylor_to_derivatives`,
`data_block_norms`, `rescale_direction`, `rescale_coordinates`, the last in both tiers). By design the engine
(`sampling_variables`, `computed_names` and its private steps), the dense reference `sampling_definitions`, the batch
(both tiers), the oracle, `pack_batch`, the geometry protocol, the optimizers, and a few kind-free functions stay
generic. **Of the 124 kind-alternative comments, 7 dissolve (all in K6) and 117 remain** (87 in the exempt dense
reference, 18 in the engine, 4 on the two batch classes, 6 on private cores or readers, 2 on functions ruled
kind-free); of the 107 under the lint rule `kind_alts`, 7 dissolve and 100 remain.

### 1.1 The principle and its exemptions, as ruled

- G3 (PR §1, l. 26-38): "functions that do different mathematics have different names; split **along the types**,
  not the kind labels (probe and apply share the sample's type; the data-space objects differ by kind)"; "a
  **switch** ... is split; an **index** ... is data"; "sanctioned exceptions, generic machinery: the engine, the
  oracle, the batch, `pack_batch`, the geometry protocol; the reference definitions of `sampling_definitions` are
  exempt."
- The criterion for a `kind` argument (PP §1.4, l. 132-135): "a function is split when its computation, or the
  structural check of its arguments, depends on the kind". The second half was added in review (§13.3) because a
  kind-free function "turns a wrong argument into a silent misread on a coincidence of sizes".
- The shape of a split (PP §1.4, l. 139-142): "one private array-level core taking the offset of the leading axes; the
  apply function calls it at offset 0; the probe function maps it over a tuple. Where the mathematics differs by kind
  (`rescale_coordinates` ...), the two functions are simply two functions."
- The engine (PP §1.5, l. 146-158): "`sampling_variables` is exempt from G3 and from nothing else (ruled);
  `computed_names`, the query that shares its signature, with it." "The exemption does not leak: every other public
  sampling function is a **typed face**, one engine call with `kind`, the call type, **the layer** and a literal
  `want` fixed." Inside it (PPN §3e, l. 159): "G3 inside the engine: nothing to do (exempt; its steps are private and
  may take `kind` as a static)."
- The fitting layer (PP §4.3, l. 512-516, 552-554): "The batch knows its kind" (`kind`, `order` static fields; `check`,
  `take`, `n_measurements`, `data_metric` its methods; `LeastSquaresOracle()` "keeps the objective's rule, `query`,
  and has no fields"); "One kind and one order per fit ... In the backend the display refuses (§2.4); the optimizers do
  not look."

### 1.2 Which slice splits what (PP §5, "The split of the `kind`-switched helpers", l. 601-638; "Named kind first (ruled)")

| Today | After | Slice | State |
|---|---|---|---|
| `data_metric(r, weight, minibatch_scale)` | `probe_data_metric`, `apply_data_metric`, `entries_data_metric`; the batch's `data_metric(r)` calls its kind's | K1 | built (`backend/jets.py:917`, `:1010`, `:1069`) |
| `LeastSquaresOracle(kind, order)` with `check_batch`, `take`, `n_measurements` | `LeastSquaresOracle()`; `LeastSquaresBatch(kind, order, ...)` with `check`, `take`, `n_measurements` | K1 | built |
| `jet_to_dual_jet(kind, ...)`, `dual_jet_to_jet(kind, ...)` | `probe_`/`apply_jet_to_dual_jet`, `probe_`/`apply_dual_jet_to_jet` | K1 | built (`jets.py:549`, `:656`, `:740`, `:812`) |
| `derivative_weight_to_taylor_weight(kind, order, weight)` | `derivative_block_weight_to_taylor(order, block_weight)`: **one** function | K1 | built (`jets.py:1247`) |
| `prepare_derivative_data(kind, ...)` | `prepare_probe_derivative_data`, `prepare_apply_derivative_data` | K1 | built |
| `blocks_to_weight`, `check_weight` | removed | K1 | done |
| `check_sample`, `check_data` | `check_vectors`, `check_index`, `check_{probe,apply,entries}_data` (+ `_full_weight`, KAD 85 a) | K2, K3 | built (`backend/packing.py`) |
| `pack_sample`, `pack_data` | `pack_vectors`, `pack_index` | K1 (`pack_data`), **K5** (`pack_sample`) | `pack_sample(kind, order, sample, N)` still at `backend/uniform_fitting.py:40` |
| `derivatives_to_taylor(kind, order, jets)` | `probe_derivatives_to_taylor(order, jets)`, `apply_derivatives_to_taylor` | **K6** | `jets.py:1100` |
| `taylor_to_derivatives(kind, order, jets)` | `probe_taylor_to_derivatives`, `apply_taylor_to_derivatives` | **K6** | `jets.py:1190` |
| `data_block_norms(kind, order, y)` | `probe_data_block_norms(order, y)`, `apply_data_block_norms(order, y)`, `entries_data_block_norms(y)` | **K6** | `data_preparation.py:130` |
| `rescale_direction(kind, order, sample, y, length)` | `probe_rescale_direction`, `apply_rescale_direction` | **K6** | `data_preparation.py:279` |
| `rescale_coordinates(kind, ...)`, backend and the frontend's `fitting.rescale_coordinates` | `probe_rescale_coordinates`, `apply_rescale_coordinates`, "in both tiers" | **K6** | `data_preparation.py:391`, `t3toolbox/fitting.py:476` |
| `equalizing_weight(block_norms, floor)`, `affine_jet` | "one function each, as today" | | "their computation and their checks do not depend on the kind" |
| `index_to_one_hot(index, shape)` | same name, index a tuple; ragged only | K3 | built |

- K6 as specified (PP §7, l. 834-839): "The rows of §5 marked K6, each ragged only; the frontend's
  `fitting.rescale_coordinates`; `aligned_padded_frame`. Tests: each new function against the function it replaces
  on the same ragged inputs (bitwise: the computation moves, it does not change); a single array refused, naming
  `unpack_vectors`." (`aligned_padded_frame` always returning four elements is a G3 return-type fix, PR §2.7 C5, not a
  kind split.) Also left to "K6 or the backlog": the dead nested copy in `sampling_steps.py:795-829` (KAD 95 b); to "K5
  or K6": `check_coordinate_scales`' exception type and the raw-backend refusals that do not name `.unpack()` (LOG
  "K4 complete"; `K4_partR_HANDOVER.md` §6).
- "The jet functions have no entries version (the entries kind has no jets). Where the entries kind has data
  (`entries_data_metric`, `entries_data_block_norms`), it has a face without an `order`" (PP §5, l. 630-632; §12.10).
- The count (PP §5, l. 635-638): "Sixteen `kind`-dependent public helpers today ... become twenty-eight functions".
- The per-kind typed faces (`t3_probe`, `tv_apply_transpose`, `t3_entries_corewise_hessian`, ... and their `ut3_`/`utv_`
  twins) were per kind before the K arc (TD 6.3; P1P §2.4).

### 1.3 What remains bundled after Part 1, by design

Public signatures that still take `kind` after K5 and K6 (an `ast` scan of `t3toolbox/` for a parameter or field
named `kind`, minus what K5, K6 and P17 delete): `sampling_variables.sampling_variables`, `sampling_variables.computed_names`,
and the two `LeastSquaresBatch` classes (`backend/fitting.py:145`, `t3toolbox/fitting.py:220`). Everything else that
takes `kind` is private: the engine's steps (`sampling_steps.py`, 12 functions) and readers (`sampling_variables.py`),
the dense reference (38 functions of `sampling_definitions.py`), `jets` cores and readers (`_scale_slots`,
`_read_block_weight`, `_apply_pair`, `_prepare_derivative_data`, `_arrays`, `_of_type_of_z`, ...), `packing`'s
`_check_against_z`, `_check_data`, `_require_ragged_sample`, the frontend batch's `_member_form`, and the translation's
`_old_*` (deleted in P17). No record says that a private core must lose its `kind` (K1's private cores kept it:
`_prepare_derivative_data(kind, ...)`, KAD 79).

Generic over the kind without taking it: the batch's methods; `uniform_fitting.pack_batch(batch, N=None)`; the oracle's
`query`; `LocalModel`; the optimizers ("do not look"); the display (reads kind and order off the batch, refuses a
validation batch of another kind, PP §2.4); `equalizing_weight` and `affine_jet` (PP §5); `derivative_block_weight_to_taylor`
("one kind-free function", PP §12.2); `probe_data_metric` and `affine_jet` are additionally parametric over the forms
(PP §3.3).

### 1.4 The 124 comments, by function, and their fate

**The set.** `A_language_census.md` §c item 7 gives 124 without its regex; the regex
`\b(probe|apply|entries)\s+(len=|shape|elm_shape|\(|[A-Z]\w*\+|\[|\(\))` over the commented rows of
`signature_corpus.jsonl` (self/cls excluded) reproduces 124 exactly and contains all 107 rows that
`F_comment_lint.jsonl` tags `kind_alts`; the other 17 are lint-`HARD` or tagged otherwise (e.g. `y: probe len=d (or a
mode-leading array); else one array`). Reproduce with `python3 -I dev/validator/tools/h_kind_alts.py`.

| fate | file :: function (comments; of them `kind_alts`) | count of 124 | of 107 |
|---|---|---|---|
| **dissolves: K6 split** | `data_preparation` :: `data_block_norms` (2: `y`, return; 2), `rescale_coordinates` (1; 1), `rescale_direction` (1; 1); `jets` :: `derivatives_to_taylor` (1; 1), `taylor_to_derivatives` (1; 1); `t3toolbox/fitting.py` :: `rescale_coordinates` (1; 1) | **7** | **7** |
| remains: dense reference, exempt (PR §1) | `sampling_definitions.py`: the 37 variable functions (`w`, `w_tilde`, `xi`, `mu`, `nu`, `eta`, `nu_L`, `eta_D`, every dot, tilde and tilde-dot, `z`, `r`, `Jp`, `g`, `JtJp`, `Kp`, `V_tilde`, `H_tilde`, `V_tilde_dot`, `H_tilde_dot`, `f`, `r_block_sumsq`, `Jp_norm_sq`): `y` and `block_weight` each, plus returns of `z`, `r`, `Jp`, `w_tilde`, `r_block_sumsq`; private `_at_nodes` (2), `_seeded`, `_dense_sample`, `_pair`, `_dual_jet`, `_weight_squared`, `_check_block_weight` (1 each) | 87 | 83 |
| remains: engine, exempt (PP §1.5; PPN §3e) | `sampling_steps.py`: `Jp_norm_sq_step` 2, `_modes` 2, `_with_K` 1, `f_step` 2, `r_block_sumsq_step` 2, `r_step` 1, `w_tilde_step` 2; `sampling_variables.py`: `sampling_variables` 2 (`y`, `block_weight`), `_check_y`, `_check_full_weight`, `_check_block_weight`, `_data_space_arrays` 1 each | 18 | 10 |
| remains: the batch, sanctioned generic | `backend/fitting.py` and `t3toolbox/fitting.py` :: `LeastSquaresBatch` (`order`: "entries (); static"; `block_weight`: "probe (d,)+F, apply F, entries ()"), 2 each | 4 | 2 |
| remains: private core or reader | `jets` :: `_apply_pair` (apply and entries), `_metric` (the three metrics' one formula), `_prepare_derivative_data` (K1's core), `_read_block_weight`, `_scale_slots`; `packing` :: `_check_against_z` (the one rule core, KAD 85 b) | 6 | 3 |
| remains: kind-free by ruling | `data_preparation` :: `equalizing_weight` (`block_norms`); `jets` :: `derivative_block_weight_to_taylor` (`block_weight`: "probe (d,)+F; apply F") | 2 | 2 |
| **total remaining** | | **117** | **100** |

Notes on the remaining ones, all from the records:

- **K5 rewrites several of the engine's 18** (PP §6: `_modes` in `_weighted_sum`, `w_tilde_step` and the block sums
  become "one application of the metric, one flip, one reduction on the packed array"), and the duplicate statements of
  the `y`/full-weight rule (`_check_y`, `_check_full_weight`) and of the block weight (`_check_block_weight` against
  `jets._read_block_weight`) "should end in one place" (KAD 64, 78, 85 b; LOG "K1 complete": "K5, ... the shape rules
  stated twice (three pairs)"). Their texts will change ("(or packed)", "(or a mode-leading array)") and some private
  functions may be merged or deleted; the kind alternatives then live in whatever reads them, since the engine stays
  kind-generic. Which function survives is not recorded.
- `_scale_slots(kind, jets, order, divide, xnp)` is the private helper of the two converters K6 splits. PP §1.4's
  split shape (an array-level core taking the offset) would make such a core kind-free, but no record names
  `_scale_slots`; I count it as remaining.
- The 87 of the dense reference are 30% of that file's 290 contract-bearing comments (`F_comment_lint.jsonl`); its
  exemption covers G3 (PR §1) and the `typ.Any` audit (KAD, maintainer's instructions, 2026-11-25), not comments in
  general.
- Where the remaining 117 live: `sampling_definitions.py` 87, `sampling_steps.py` 12, `sampling_variables.py` 6,
  `jets.py` 6 (five private helpers and `derivative_block_weight_to_taylor`), `data_preparation.py` 1 (`equalizing_weight`),
  `packing.py` 1, `backend/fitting.py` 2, `t3toolbox/fitting.py` 2.

---

## 2. Broadcasting

**Answer.** The refactor moved away from broadcasting in three steps for the weights: row 2.5 / 6.7 (2026-11-15)
made the weight's shape exact; the M arc (Q5, Q8, 2026-11-22) briefly allowed each axis of every data-space object
(`y`, the weight, residuals) to be 1, the probe mode axis excepted and `K` never; the packing rulings (2026-11-24/25) reversed that, because size-1 axes "met every seam differently", and left a
size of 1 **only on stack axes**. After Part 1 the sampling/fitting layer accepts exactly this: `y` of `z`'s shape
with each `C` axis 1 or full; a full weight of `z`'s shape with each `W` and `C` axis 1 or full (the public metrics
also `K`, which they cannot tell apart); a block weight of exactly `(d,)+F`, `F` or `()`; nothing else (stacks `W`, `K`,
`C` across operands exact; the mode axis, the jet axes and the edge exact; index members of one shape `W`). The
2026.5.0 `omega` broadcasting survives only in the old-call-form translation, which P17 deletes; no later slice or
Part 2 plans any further change, and a `sample_weight` is backlog.

### 2.1 The decisions, in order

| when | decision | source |
|---|---|---|
| 2026-11-15, 17:00 | **2.5: the weight's shape exact.** "`(d,) + T` for probe ... `T` for apply and entries; a bare vector has no special meaning, and the user broadcasts a per-order or per-mode weight themselves ... the simpler reading, the exact shape only, is taken" | TD 1424-1429 |
| 2026-11-15, 17:04 | **6.7:** "Yes, agree with broadcasting decision (exact shape only)"; "The weight's shape is exact: a mode dimension of 1 is not broadcast (confirmed)." | TD 2404-2414 |
| 2026-11-16, 01:26 | The maintainer: "in the formula z-y, the data y is broadcast over C" (data shared by a stacked point) | TD 1693-1697 |
| P7, P10, P11; kept at the second pause (2026-11-20) | **The engine's structural stack checks**: `K` (P7), `W` and `C` (P10), the index rows (P11): "Yes, keep the checks. Strongly agree." O-18 "read to include: when the engine reads a group's size from one operand, it checks that every other operand carrying the group agrees, since a size-1 axis would otherwise broadcast into a silent wrong answer." | TD 757-761; LOG 672-680, 924-930 |
| P11 review | an entries index of shape `(1,)+W` "broadcast to every mode and returned `T[i, i, i]`": one structural check of `d` on both layouts | LOG 898-905 |
| P12, P12a | "a ragged `ww[i]` with a mode axis of size 1 against `N_i > 1` raises (the structural rule the maintainer endorsed for the stack checks; else a new silent broadcast)"; a size-1 rank axis on `V`, `H`, `D_dot`, `L_dot`: "the engine checks their trailing shapes against the stores" | LOG 965-978 |
| 2026-11-22 (M arc, Q5/Q8) | **Reversed 2.5:** "every data-space object (`y`, the weight `omega`, residuals) has the type of `z`, axis by axis either 1 or `z`'s size ... never `K`. The full form only, no block form"; a probe mode axis of 1 still not broadcast ("6.7's explicit point, kept") | TD 866-873; DMP §2, l. 81-120 |
| 2026-11-24 | **The weights redesigned.** The maintainer: the weights are "a constant sticking point; it keeps coming up as an edge case in open decisions ... This suggests that perhaps the design of the weights is not right." Diagnosis: the per-axis-1 rule "met every seam differently" (packing an edge of 1, masking only at edge `N`, `take` without `W`, the placement of `K`, the mode axis), "and everywhere else in the library a size-1 axis that broadcasts is a silent error". Design: "Two named weights, each with exactly one legal shape ... No size-1 axes: the field's name says which weight it is (no guessing)", `y` and `full_weight` "exactly `z`'s shape, except that a stack axis `C` may be 1". Removed: `blocks_to_weight`, the data-packing rule, the mixed-edge refusal, "the 'mode axis of 1 broadcasts unchecked' limit" | PPN §3d, l. 113-155; PP §2.1, l. 175-190 |
| 2026-11-24 | The entries index: "No broadcasting between the `d` index arrays: one shape `W` exactly, as the stack checks require everywhere." | PPN §4, l. 232 |
| 2026-11-25 (§13.7) | **A full weight's `W` axes may be 1; `y` stays exact on `W`.** "a size of 1 is allowed exactly on stack axes (`W`, `C`: collections of independent instances, where it means 'the same for every instance'), never on structural axes (the mode, the jet slots, the edge: the parts of one measurement, where every troublesome seam was). `y` is the stated exception on `W`: a `y` that is the same for every sample is not a dataset, and refusing it catches one sample's data passed against many." The maintainer: "In the typical scenario, the weighting is independent of the W and C stacks. ... The C-stack is not currently supported within the optimizers ... I don't see C-dependent weighting happening any time soon, if ever." | PPN §7, l. 308-319; PP §2.2, l. 215-223; PP §13.7 |
| 2026-11-25 | The modes of a probe `y` / full weight "agree in everything but the edge: one pattern of size-1 stack axes for all `d` arrays"; the refusal names `np.broadcast_to` | PP §2.2, l. 224-228 |
| 2026-11-25 (§13.3) | **The public metric split by kind**, so the block weight is checked exactly: a kind-free metric "can only test that the block weight's shape is a prefix of `r`'s, and a per-slot vector `(n+1,)` against a probe `r` with `d = n+1` then passes and is applied per mode". The full weight in the metric: "the structural axes exact, the axes between them 1 or `r`'s size" (it is "not told which" of `W`, `K`, `C`), which "also admits the size-1 `K` axes the engine inserts with `_with_K`" | PP §2.3, l. 248-276 |
| K1 (built) | the rule "a size of 1 only on a stack axis" gives one verdict in the five places that enforce it (1,308 cases) | KAD 78; LOG 1677-1693 |
| K3 (built) | index members read by one reader; members of two shapes "would broadcast silently in the gathers" (the design's blocking finding) | KAD 96; `sampling_variables.py:300-316` |

Restricted, not broadcasting but adjacent: a `y` that varies along `W` with an edge of 1 is no longer expressible
("Not covered: a weight per sample and slot that is constant along the edge ... a full weight at `y`'s memory", PPN
§7, l. 318-319).

### 2.2 Still to come

- **K5:** the duplicate statements of the rule end in one place (KAD 64: "the rule 'a size of 1 only on a stack
  axis' should end in one place ... K5 rewrites the engine's reading of the forms"; KAD 85 b). On the uniform layer `y`
  and the full weight are always masked (they always have the edge `N`, PP §2.4); no change to what is accepted.
- **K6, K7, `from_t3`, P18, P19:** nothing on broadcasting. P19 documents the two weights (PP §9: `fitting_and_optimization.md`
  §4.6).
- **P17:** the translation of the 2026.5.0 call form is deleted (P1P §5.3 P17, l. 2171-2173; §5.4 l. 2244), with
  `_canonical_weight` (`t3toolbox/fitting.py:610`; the old `omega`: "one row broadcasts", `t3toolbox/optimizers.py:277`,
  broadcast to the block shape at `:286`, `:298-299`) and `_shared_by_the_stack` (old data, one dataset for a stacked
  point, given size-1 `C` axes, `:183-195`).
- **Part 2:** nothing recorded about broadcasting. Its chunking is "array shapes of the batch; the engine already
  accepts any number of sample axes `W`" (P1P §1, l. 113).
- **After Part 2 (backlog):** "Not yet: `sample_weight` (shape `W`). The way to extend is a named factor with one fixed
  shape when a structured case earns it; the full weight is the catch-all" (PP §2.2, l. 235-238; TD 924-926: "To the
  backlog after Part 2 ... a `sample_weight` factor").

### 2.3 What the sampling/fitting layer accepts after Part 1

| object | a size of 1 allowed on | everything else | enforced by |
|---|---|---|---|
| the stacks `W`, `K`, `C` across the engine's operands (cores of every store, `Vc`, directions, input jets, held variables) | nowhere | "tuple equality, not broadcast compatibility" | `_check_stacks`, `_read_K` (`sampling_variables.py:1128-1147`, `:296-301`) |
| mode sizes `N_i` (ragged), `N` (packed), direction core sizes | nowhere | exact against the stores | the same |
| the mode axis of any per-mode object | nowhere | exactly `d`, "never broadcast over the modes" (PR §1) | the readers |
| entries index | nowhere | `d` members of one shape `W` | `packing._require_index_members` |
| `y` | each `C` axis (one pattern for all modes) | `F`, `W`, the edge exact; never `K` | `_check_y` (`:1232-1258`), the probe/apply/entries data checkers, the batch's `check` |
| full weight (engine, batch, checkers) | each `W` and `C` axis (one pattern for all modes) | jet axes and edge exact; never `K` ("the engine places it", `_with_K`) | `_check_full_weight` (`:1261-1288`), `check_*_full_weight`, the batch |
| full weight in `probe_`/`apply_`/`entries_data_metric` | each axis between the structural ones (`W`, `K`, `C`) | the mode, `F` and the edge exact | `jets.py:917-1099` |
| block weight | nowhere | exactly `(d,)+F`, `F`, `()` | engine, metrics, the batch's `check` (no public checker, PP §12.3) |
| minibatch scale | (a number or a 0-d array) | | metrics, the batch |
| held variables | nowhere | their shape-table shapes (row 6.5) | `_check_held` |

Two caveats from the records. `contract`/`jet_contract`, public backend primitives, keep einsum's semantics: "a size-1
axis broadcasts (standard einsum semantics on both backends)" (`contractions.py:385-387`); the engine's checks are what
refuse it. And `_check_stacks`' docstring still ends "(A removable check, pending O-18: delete this function, its one
call and its test class.)" (`sampling_variables.py:1146-1147`), although TD 757-761 records the maintainer keeping the
checks; the stale label is a text discrepancy, not a plan. Outside the refactor's scope ("not, for example, `t3svd`",
PR l. 9-10), the algebra backend's `'...'` einsums keep accepting broadcast stacks (e.g. `tv_to_dense`; `PLAN.md` §6.7).

---

## 3. The metric rule for vector/covector conversions

**Answer.** It is the data-metric arc (M0 to M5, decided 2026-11-21/22), refined by K1: the principle is the
maintainer's "any place where there is a silent conversion of a data space co-vector to vector without the option to
use weights should be viewed as a kind of type error" (LOG 1250-1251), and the design chosen puts the weights on **one
explicit public `M: Y* -> Y`** whose weight arguments are all required (`None` written out is the unit metric, which
returns `r` itself), while the transposes and Hessians take an element `c` of `Y` and apply no metric. That is the
audit's option T-a, not T-b (a required weight on every transpose), so the functions that "convert" are the metrics and
the dual-jet converters, not the sampling functions. Inside the library `Y` is still identified with `Y*` by the unit
metric on purpose (the transposes hold `c` in the engine's `Jp` slot, the Hessians in its `r` slot); on the parameter
side no rule is planned beyond `geometry.project` (`R_X^{-1}`), and "hard typing inside the engine" is carried to Part
2. The arrow convention is decided for the frame (9.5) and, as a default "gauge convention", for the base point; no
record says that plain T3 cores have no convention, and `docs/` states orientation only for the frame's stores.

### 3.1 Where the rule comes from, and what was chosen

- The principle (2026-11-21, LOG 1250-1253): quoted above. "And (the maintainer): the jet reversal and the weighting
  are two parts of one Riesz map." HO 104-105: "his principle: a silent conversion of a data-space covector to a vector
  without the option of weights is a type error".
- The audit (SA §4.1, l. 322-385) laid out T-a ("Typed `Y`, no weight ... Add one public, explicit data Riesz map ...
  the conversion `Y' -> Y` is a visible call, and the weight is its argument"), **T-b** ("Typed `Y'` with a required
  weight ... `None` must be written ... The principle holds by signature: no silent identity, because `None` is
  explicit"), T-b' (a `None` default: "the default *is* the silent identity the principle names") and T-c (a
  `DataMetric` object). The maintainer's recollection matches T-b's wording.
- **Decided (TD 829-837, 2026-11-21): T-a.** "The transposes' (and the second-order transposes') data argument is an
  element of `Y` ..., paired with `z` slot by slot, with no weight inside the objective-free maps; ... a first-class
  public function applies `W` (`Y' -> Y`) in the fitting layer, the weight being the objective's."
- **Q3 (TD 875-881):** "`c = data_metric(r, weight, minibatch_scale)` ... Both factors required, no defaults (`None`
  written out means ones or scale 1)." "Defaults" (TD 889-893): "'unweighted' or 'default' means weights of 1.0 in the
  natural coordinates of the object in question ... (The type-error principle concerns the *absence of the option* of
  weights; a default of ones in the natural coordinates is not silent in that sense. `data_metric` keeps both factors
  required.)"
- **One formula** (DMP "In brief", l. 19-20): "Every place that applies `ω²` goes through it." K1 kept that as the
  private core `_metric`, "the one place where the weights are squared and multiplied", "with the dense reference
  named as the deliberate exception" (KAD 47).
- **K1 split it by kind and by weight** (PP §2.3; TD 908-911, "superseding Q1 and Q3's kind-free `data_metric`"):
  "Every argument is required (`None` written out is ones, or a scale of 1), as in the M arc." PP §2.4 l. 317-319
  keeps "the typing `J: X -> Y*`, `J^T: Y -> X*`, `M: Y* -> Y`; the transposes taking `c` with no weight inside".

### 3.2 What is built today (`b7f54141`)

| function | file:line | signature (arguments; every one without a default is required) |
|---|---|---|
| `probe_data_metric` | `backend/jets.py:917` | `(order, r: RaggedOrPacked, block_weight: Optional[NDArray], full_weight: Optional[RaggedOrPacked], minibatch_scale: Optional[Union[float, NDArray]]) -> RaggedOrPacked  # M r: Y, in r's form` |
| `apply_data_metric` | `jets.py:1010` | `(order, r: NDArray, block_weight, full_weight, minibatch_scale) -> NDArray  # M r: Y, r's shape` |
| `entries_data_metric` | `jets.py:1069` | `(r, block_weight: Optional[Union[NDArray, float]], full_weight, minibatch_scale) -> NDArray` |
| `_metric` (private, "the data metric's one formula") | `jets.py:877` | `(r_X, block_X, full_X, gamma, xnp) -> NDArray  # gamma * (block_X**2 * full_X**2) * r_X` |
| `probe_jet_to_dual_jet` / `apply_jet_to_dual_jet` | `jets.py:549`, `:656` | `(order, jet, block_weight, full_weight)  # -> Y, turned: the metric at gamma = 1, every jet axis flipped` (backend-public, frontend-private: Q9, DMP §9.2) |
| `probe_dual_jet_to_jet` / `apply_dual_jet_to_jet` | `jets.py:740`, `:812` | `(order, dual_jet, block_weight, full_weight)  # -> Y*` (divides by the weights; O-20: the backend divides by zero) |
| `LeastSquaresBatch.data_metric(r)` | `backend/fitting.py:196`; frontend `t3toolbox/fitting.py:426` | the batch's kind, order, weights and scale: "The call that cannot forget the scale of a drawn batch" |
| `sampling_steps.w_tilde_step` (engine) | `backend/sampling_steps.py:1033` | `(r, block_weight, full_weight, *, lens, order, form, kind)`: "the data metric at `gamma = 1` ... then the turn", through `jets._metric` |
| the 42 transposes and second-order transposes | e.g. `tv_probe_transpose(frame, ww, c, order=(), sum_over_samples=True)` `backend/probing.py:128`; `t3_probe_corewise_hessian(x, ww, c, core_directions, ...)` `:365` | take `c ∈ Y` (renamed from `residual` in M4); no weight argument |

The transposes' docstring (M4's text, `M4_DESIGN_NOTE.md` §2; `probing.py:139-145`): "`c` is an element of `Y` ...
It carries no metric, and none is applied here: for the gradient of a weighted least-squares fit pass
`batch.data_metric(r)` (or `probe_data_metric`), which is `r` itself with no weight and no scale."

The transformation-law tests of DMP §9.3 are built (`tests/_typing_laws.py`; `tests/test_type_laws.py`,
`test_transposes_typed.py`, `test_sampling_typed.py`, `test_engine_data_space.py`): the jet law moves `c` and `M r` by
`ell^-k`, `z`/`y`/`r`/`Jp` by `ell^k`; the input law moves probe `c` by `Delta_i` and probe `z` by `Delta_i^-1`. They
are the library's run-time check of `Y` against `Y*` ("necessary, not sufficient"; they cannot see a swapped
sample and `c`, DMP §9.3 l. 576-579).

### 3.3 Where `Y` and `Y*` (or `X` and `X*`) are still identified, per the records

- **The transposes hold `c` in the `Jp` slot.** `probing.py:171`: `held = sampling_variables.HeldVariables(Jp=c)`; the
  engine then seeds `w_tilde` by `_metric` with no weights, the identity (P12's ruling, LOG 963-966: "a transpose's
  residual with a stack `K` goes through a `JtJp` route from a held `Jp` ... the contract 'holding a vector as `Jp`
  gives `J^T` of it'"). Documented, not flagged as a fault: "which is `r` itself with no weight and no
  scale".
- **The corewise Hessians hold `c` as `r`** (`probing.py:410`, `HeldVariables(r=c)`); SA D2 (l. 149-155) described the
  pre-M4 state, "`W` silently `I`".
- **Doctests pass a `Y*` value as `c`**: `tv_probe_transpose`'s example passes `Jp` (`probing.py:166`), the Hessian's
  `c = probing.t3_probe(x, ww)` (`:405`).
- **The ambient transposes** identify `E*` with `E`: "Read as a tensor (`from_canonical`), `E*` is identified with
  `E` by Hilbert-Schmidt: the one silent metric on the parameter side (audit G)" (DMP §9.1 table); the probe ambient
  transpose "places `residual_i` as a vector of `V_i` in a CP factor, which identifies `V_i'` with `V_i` through the
  identity" (SA D6, l. 209-210).
- **Parameter side.** "`R_X: X -> X*` the parameter metric; `R_X^{-1}` is `geometry.project`" — "unchanged here"
  (DMP §1 table, l. 42; §9.0). SA P1 (l. 241-250): "`T3Tangent` stands for both `X` and `X'` ... Nothing is silent
  here except the type name"; `COREWISE.project` is the identity, "correct for that geometry". MAD 25: "the tangent
  transposes' return ('`X*` in a `T3Tangent` container'): left as it is for now; a known pun of the class holding both a
  tangent and a cotangent." SA P2: "`T3FrameWeights` is not pluggable ... This is not a type error."
- **Not discussed in the records:** `data_block_norms` (and K6's successors) take no weight; their norms are the
  Euclidean ones of `Y*`. DMP §4 keeps them "block-shaped: they are per-block quantities, not weights"; nothing
  weighs them against the statement "a plain sum of squares of a data-space element does not type without a metric"
  (DMP §4 l. 260, made for the block sums `r_block_sumsq`/`y_block_sumsq`, which M3 weighted).

**Is there a planned rule that every Y*->Y or X*->X conversion goes through an explicit function?** For `Y* -> Y`,
yes in substance: "Every place that applies `ω²` goes through it" (DMP), one private formula `_metric` (KAD 47), and
the dense reference's own `_weight_squared` the one stated exception (it must not share code with the engine, KAD 99).
It is a design statement, not a checked rule (no test or lint enforces it). For `X* -> X`, no: the records name
`geometry.project` as `R_X^{-1}` and leave the parameter side "unchanged". **Carried to Part 2** (TD 931-936, "Hard
typing inside the engine"; DMP §9 l. 411-412): "(3) Types in `jet_contract`'s grammar: a group letter for dual jets
in Frobenius form (e.g. `Q`) ... a readout needs exactly one `Q`, two `Q`s are an error; checked once per cached string.
(4) Types on the declared graph: each variable and each step's signature typed (`P⊗...`, `Q⊗...`, `X'`), the graph
checked at import."

### 3.4 Arrows on the edges

- **The check** (TC §9, l. 194-270; REVIEW_DECISIONS 27): "Every edge has one arrow. Every leg of every array, core
  or variable, is labelled with its edge and a sign: `+` where the arrow enters the array, `-` where it leaves. A
  contraction is well typed when the two legs are the two ends of one arrow: the same edge, opposite signs. A sum is
  well typed when the legs agree." Result: "The whole program type checks: 424 contractions over network indices and
  176 sums, in the 22 step functions, at order 2 with `d = 4`." Script: `dev/archive/graded_messages_2026-12-05/scripts/review/arrow_type_check.py`.
  **It checks the explicit prototype program of `scripts/review/jet_steps_check.py`, not the library's engine**
  ("The seven term functions were replaced by typed ones; the step functions were not touched"); probe kind, ragged,
  numpy, one sample axis. **It still runs:** it imports only `jet_steps_check` and `type_catalog_check` (neither
  imports `t3toolbox` at module level); run today (`python3 -I arrow_type_check.py`), exit 0, the same 424/176 and the
  seven rejections. `jet_steps_check.py`'s own `main` imports `backend.fitting.ProbeDerivativesKind`, deleted in K0, so
  that script and the library-dependent entries of `run_review_checks.sh` no longer run against the tree (not run).
  The checker is not in CI and not in `tests/`.
- **The convention (target decision 9.5, decided 2026-11-15, 05:39 to 05:47; TD 2991, 3118-3140; TC §10):** "An
  arrow shows the way a vector travels: where it leaves an array the index is plain, where it enters the index is dual.
  A contraction joins the two ends of one arrow. Every arrow of a frame points away from its store, towards the hole.
  Arrows are described by the way they point in the diagram: left-to-right, right-to-left, bottom-to-top, top-to-bottom."
  "The arrows are the gauge conditions": the entering legs are those summed in the orthogonality condition (TC §9,
  l. 220-223; `gauge_arrow_check.py`, `M M^T = I` along the arrows, 4e-16 to 9e-16).
- **The frame cores' legs** (TC §9 table, l. 208-215; the maintainer gave `L` and `R`, Claude continued the rule):

  | core | legs |
  |---|---|
  | `D` | `o` (mode): enters; `i` (Tucker edge): leaves. bottom-to-top |
  | `L` | `a`: enters; `i`: enters (bottom-to-top); `b`: leaves. left-to-right |
  | `R` | `b`: enters; `i`: enters (bottom-to-top); `a`: leaves. right-to-left |
  | `U` | `a`: enters (left-to-right); `b`: enters (right-to-left); `i`: leaves, top-to-bottom |
  | `H`, `V` (holes) | every arrow enters |

  `docs/frame_variations.md:96-98` says the same in user terms: "Name a store by its side, never by where its edge
  points: as a directed edge, a core's edge points away from its side (a left core's edge points right, an up core's
  edge points down to the leaf)"; `docs/contributor/padded_frame_internals.md:8-18` tabulates each store's directed edge
  and "output slot" (the leaving leg). No other page and no library code mentions arrows (grep of `docs/`,
  `t3toolbox/`).
- **SV §2 naming grammar** (l. 70-101): a variable is identified by the side contracted (letter), the basis of the cut
  edge (a store), the grade; "The usual basis of a letter is the store it travels away from"; the name
  `<letter>[_<basis>][_tilde][_dot]`. SV §7 (l. 294-302): "The letter gives the variance. `mu` and `xi` are vectors.
  `nu` and `eta` are covectors. (`w` is a vector; `z` and `Jp` are covectors.)"; "A variable whose name has no basis
  travels with the arrows of the frame ... A variable whose name carries a basis travels against them, and so do the
  outputs `z` and `Jp`."
- **Plain T3 cores.** No record says they have no arrow convention. The records say the opposite for the base point:
  the maintainer, "For the basepoint cores, we can either have all arrows pointing inward and imagining that there is a
  hidden identity matrix dual pseudo-inner product on each edge, or we can choose a gauge convention which is used
  unless otherwise stated. I think the gauge can be bottom to top and left to right, so that all edges are pointing
  towards the last TT core" (TC §11, l. 360-365); decided as "a gauge convention used unless otherwise stated", "the
  `D` and `L` rows of the frame", with the last `L` and first `R` core "typed like the others" and failing only `M M^T
  = I` (TD 3134-3140, "I think so"). The alternative (hidden forms on every edge, "the plain T3 is interpreted as having
  secret identity matrices along each internal edge") is parked with weighted orthogonalization, outside the refactor
  (TC §10, l. 310-323). The corewise frame `(B, G, G, G)` "has one basis on each edge" (SV §9); no record assigns
  arrows to `B`, `G` explicitly, and `docs/` says only that "A T3's own cores, outside a frame, are `Bᵢ` (Tucker) and
  `Gᵢ` (TT)" (`docs/frame_variations.md:104-105`). P1P §8 (l. 2470, 2472) plans the arrows into P19's note
  `docs/sampling_variables.tex` and "Every diagram shows its arrows (9.5)".

---

## 4. Parts and timing

**Answer.** Part 1 is "what is computed" (names, conventions, interfaces; the whole sampling layer and everything
downstream), Part 2 is "how it is carried out" (the plan object and every performance option; "It changes no
number" and "adds to Part 1's interface and does not change it"), and a possible Part 3 is the backlog considered
before the release (upstream G3/G2 cleanups, `sample_weight`, the `vmap` repair). Between the K arc and the end of Part
1 come K5, K6, K7, then (all "after K7") the discussion of the K decision log, the maintainer's `typ.Any` audit of the
sampling layer and downstream (`sampling_definitions` exempt), the `from_t3` slice, P17, P18, P19 and the
`t3_corewise_frame` check-in; the relative order of the audit and `from_t3`/P17 is not recorded. By the records Part
2 would rewrite little of what a validator annotates (it promises to add optional arguments, not change Part 1's
interface, and works inside `jet_contract` and the engine's steps), while Part 1's remaining slices rewrite sampling
signatures and P19 the two convention pages, and a possible Part 3 rewrites 47 contract comments of upstream functions.
Read together, the records leave the least to redo after placement (b); the strongest point for (a) is that P19
rewrites the two convention pages anyway.

### 4.1 The parts (TD "The two parts", l. 97-153, decided 2026-11-16)

- "**Part 1: what is computed.** The variables and their names, the conventions, and how the layers talk."
  "**Part 2: how it is carried out.** The plan and every performance option. It changes no number." "The test for
  any item: does it change a result, a name or an interface (Part 1), or only time and memory (Part 2)?"
- "**Part 2 adds to Part 1's interface and does not change it:** the plan arrives as optional arguments and fields"
  (TD l. 134). P1P §1 l. 105: "Part 2 adds; it does not change Part 1's interface."
- "Part 1 is not released on its own. All work stays on `graded-messages` until Part 2 is done" (P1P §1 l. 121); "No
  release until Part 1 and Part 2 are both done" (HO l. 158, 174).
- **Part 3**, possible: "Before the release, after Parts 1 and 2: consider this backlog (Nick, 2026-11-20: 'let's make
  sure we take a moment to consider the backlog. We may make another Part 3 from the backlog before release')" (HO
  l. 391-392).

**Part 1's scope** (P1P §1, l. 59-68): the engine, the variables, `jet_contract`, the jet inputs, weights and data as
arguments, frames with centers, both layouts; the oracle and batch, `LocalModel`, the optimizers' seam, the display,
data preparation; the reference module, the checkers, the tests, the documentation, a dry port of T3Polynomial; with
the M arc (M0-M5) and the K arc (K0-K7) inserted. Scope of the K arc: "every sampling function and everything directly
downstream of them ...; not, for example, `t3svd`" (PR l. 9-10).

### 4.2 Part 2's rows and items

The rows are those of TD's numbered table (§5 "Functions and layouts", §7 "Memory and execution"):

| row / item | content | source; code marker |
|---|---|---|
| 5.3 | sites scanned or vectorized; Part 1 maps one site at a time through `xmap` (O-19: "must be revisited in Part 2"); all sites at once would be "uniform code of its own with the `d` axis" | TD 1843, 128, 980-982; P1P §1 l. 111 |
| 5.5 | the contraction order inside a term, in the plan; Part 1 uses `contract`'s default (numpy: the expensive contraction on every slot) | TD 1845, 950-979; `contractions.py:490`, `:906-915`; the xfail `tests/test_jet_contract.py:1040` |
| 5.4 / 2.9 | a scan over several jet axes, fast algorithms for `m >= 2`, "behind its signature" | TD 985-990; `contractions.py:485-488`, `:899` ("PART 2 (row 5.4, jets in several variables)") |
| 7.2 | the defaults: the default plan, what a model holds | TD 2471 |
| 7.3 | where the plan lives: model, or solver parameter (the note: the model was chosen because "threading it through about 25 optimizer functions" was "too much") | TD 2472, 2487-2489 |
| 7.5, 7.6, 7.7 | inert padded samples for entries; automatic sizing and the names of the sizing and pad-and-reshape helpers; sharding and device placement | TD 2474-2476 |
| decided rows whose options wait | 2.9 (the form over the orders), 4.3 (trial policies b and c), 7.1 and 7.4 (the plan, chunk sizes as array shapes), 8.3 (compiled phases, several MC-SGD steps in one program) | TD 118-122; P1P §1 l. 86-89 |
| carried items 1-7 | (1) row 5.5's order; (2) row 5.3; (3) the benchmark against 2026.5.0, CPU and GPU; (4) rows 5.4/2.9; (5) a sparse form of affine inputs in several variables; (6) data measured to a total degree (row 2.5); (7) the order of a many-operand einsum (`sampling_definitions._einsum`'s docstring) | TD 950-1004 |
| hard typing inside the engine | types in `jet_contract`'s grammar (a `Q` letter for dual jets); types on the declared graph checked at import | TD 931-936; DMP §9 l. 411-412 |
| the masking option | "One keyword to skip the input masking ... Name open"; "it may become part of the Plan object" | PR §2.3; PP §3.2 l. 407-408, §10 l. 895 |
| sizing page | "`docs/chunking.md`, in P13 (Part 2 writes the sizing page)" | P1P §8 l. 2516 |

No Part 2 plan document exists yet (only `PART1_PLAN.md` in the folder).

**Files and signatures Part 2 would touch, per the seams table** (P1P §1, l. 107-119): `sampling_variables` gains an
optional `plan=None` "and wherever 7.3 puts it (the oracle, the model or the solver). No Part 1 signature has to
change" (`computed_names` shares the engine's signature, PP §1.5); the masking keyword on the engine; `jet_contract`
and `contract` internals ("No call site changes when Part 2 replaces it"); the oracle's fixed hold list "becomes a
field of the plan"; an optimizer option for trial policies; sizing helpers; if hard typing is adopted, the grouped
strings at the call sites (in `sampling_steps.py`) and the engine's declared graph.

### 4.3 What remains between the end of the K arc and the end of Part 1

| step | content | files | source |
|---|---|---|---|
| K5 | the uniform backend takes packed only; selection masking; data-space steps and shape reads as single operations; the program-size gate; `pack_sample`, `is_packed`, `pack_if_ragged` deleted; a backend function for a uniform frame's padded width | `sampling_variables.py`, `ut3_sampling.py`, `utv_sampling.py`, `sampling_steps.py`, `ut3_operations.py`, `uniform_fitting.py`, `data_preparation.py` (`ut3_unscale_coordinates`), `backend/fitting.py`, maybe `packing.py` | PP §7 K5; KOH §0; survey D §1a |
| K6 | section 1.2's splits, ragged only; `aligned_padded_frame` always four elements | `jets.py`, `data_preparation.py`, `t3toolbox/fitting.py`, `backend/geometry.py`, `backend/optimizers.py` (`_aligned_padded_frame`'s signature inspection, PR §2.9) | PP §7 K6 |
| K7 | hostile fixtures by default; the junk-in coverage meta-test | `tests/` | PP §7 K7 |
| the K decision log | "After the arc: the discussion of the decision log" | `K_ARC_DECISIONS.md` | KOH §0 l. 45-46; KOH §3 |
| **the `typ.Any` audit** | see 4.4 | signatures of the sampling layer and downstream | KAD maintainer's instructions; KOH §0, §1 |
| `from_t3` | `UniformTuckerTensorTrain.from_t3` raises a `ValueError` for `n` or `r` below a rank, "At the backend conversion too, so raw-`.data` users get it; `from_t3weights` checked for the same gap", a CHANGELOG line | `uniform_tucker_tensor_train.py:566` (`from_t3`) and `:1753` (`from_t3weights`); `backend/ut3_conversions.py:31` (`t3_to_ut3`) | TD 813-821; PPN §5 l. 244; PP §9 l. 889 |
| P17 | examples and page doctests to the new call form; the translation and `_canonical_weight` deleted; `point_value_and_gradient` (backend, beside `point_objective` in `backend/optimizers.py:578`, and frontend `fitting.point_value_and_gradient`) | `examples/*`, `docs/*.md`, `docs/getting_started.rst`, `README.md`, `t3toolbox/optimizers.py`, `t3toolbox/fitting.py`, `backend/optimizers.py` | P1P §5.3 P17 l. 2171-2218; PP §9 |
| P18 | the dry port of T3Polynomial, a script under `dev/` | none in the library | P1P §9 |
| P19 | documentation: new page, example, note `docs/sampling_variables.tex`, diagrams; rewrites of most pages, **including `docs/reading_signatures.md` and `docs/contributor/signature_style.md` ("their exemplar is `compute_mu`; ... a new exemplar is chosen among the engine's public functions")**; `naming_conventions.md`, glossary, `CLAUDE.md` (brought in line only here); upgrade notes | `docs/`, `CLAUDE.md`, `CHANGELOG.md` | P1P §8 l. 2461-2533; P1P l. 1889; PP §9 |
| the check-in | `t3_corewise_frame`/`ut3_corewise_frame` kept or deleted, after P19, with the maintainer | | P1P §10 l. 2618-2621; PP §7 K0 l. 722 |
| unscheduled | the audit's decisions 3 (corewise as point methods or `COREWISE` tangent operations) and 4 (the name "Hessian"; whether `jet_to_dual_jet` and `dual_jet_to_jet` stay public) | possibly public names of 12 Hessian functions and methods | MAD "Still pending"; KOH §1 l. 58; PP §5 l. 633-634 |

(P20, "the deletion", became K0, PP §9 l. 873.) Verified: `compute_mu`, deleted in K0, is still the exemplar at
`docs/reading_signatures.md:11` and `docs/contributor/signature_style.md:55`.

### 4.4 The `typ.Any` audit

- **Recorded:** KAD, "The maintainer's instructions during the arc", 2026-11-25 (l. 152-165), with counts (l. 159-163,
  227-242); KOH §0 l. 45-46 and §1 l. 60-63; `K_BRIEF.md` §5 (l. 118-128); each handover's `typ.Any` table (e.g.
  `K4_partR_HANDOVER.md` §5).
- **Scope, in his words:** "at the end of the arc (once all planned K slices are done) I would like to do an audit of
  typ.Any's in the sampling layer and downstream operations, and assess why they are there and see if we can make
  them strict on a case-by-case basis. Sometimes typ.Any may be unavoidable, but often it signals a sub-optimal
  design." "sampling_definitions is exempt from the typ.Any audit." Also deferred to it: the union sites not rewritten
  by a slice ("what is left goes to the audit after K7", KAD 92), `typ.Union[LeastSquaresBatch, object]` (K4 part R
  §6). `K_BRIEF` §5: "Do not go hunting for the ones a slice does not touch: that is the audit's."
- **Who:** the maintainer, with Claude ("After K7, with the maintainer (his request, 2026-11-25)", KOH §1); the
  audit "starts from a reasoned list and not from a grep" (KAD l. 157-159).
- **When:** "after K7"; KOH §0 lists it "After the arc" beside the decision-log discussion; KOH §1 lists "After K7:
  the small `from_t3` slice, then P17, P18, P19" separately. The order of the audit against `from_t3` and P17 is not
  stated.
- **Size:** 492 lines with `typ.Any` at K0 (185 in `sampling_definitions`); 532 at `c0172056`, 305 without the
  reference, 242 of them new in the refactor (KAD l. 227-242). Today (`b7f54141`, `grep` of lines in
  `t3toolbox/**/*.py`): 495, of which 268 outside `sampling_definitions` (`backend/optimizers.py` 108,
  `sampling_variables.py` 28, `t3toolbox/optimizers.py` 22, `sampling_steps.py` 22, `data_preparation.py` 17,
  `backend/fitting.py` 13, `jets.py` 12, `t3toolbox/fitting.py` 11, `packing.py` 8, the rest 27).
- It is not about shapes: its subject is the Python annotation, the column a validator leaves to Python; but it reads
  the same signature lines whose comments the validator would rewrite.

### 4.5 Placing the validator: what the documents say for and against

How much each part would rewrite of what the validator annotates (validator `PLAN.md` §12: stage 2 the comments
everywhere, stage 3 the 13 frontend `validate()`, stage 4 about 70 algebra-backend public functions; counts of
contract-bearing comments from `F_comment_lint.jsonl`, by file):

| | stage 2 (comments) | stage 3 (`validate()`) | stage 4 (algebra backend) |
|---|---|---|---|
| Part 1's remaining slices (K5, K6, from_t3, P17) | the files they name hold 541 contract comments (`sampling_steps` 121, `uniform_tucker_tensor_train` 91, `sampling_variables` 64, `ut3_sampling` 49, `jets` 44, `geometry` 32, `data_preparation` 25, `packing` 24, `utv_sampling` 18, `t3toolbox/fitting` 17, `backend/optimizers` 17, `ut3_operations` 16, `ut3_conversions` 11, ...); they rewrite the signatures they touch, not all of these | `from_t3` adds a conversion refusal to `UniformTuckerTensorTrain` | none (out of scope, PR l. 9-10) |
| P19 | rewrites the two convention pages and `CLAUDE.md`'s style text | | |
| Part 2 (records) | adds optional parameters to the engine and wherever 7.3 puts the plan; works inside `contractions.py` (10 contract comments) and possibly the engine steps (`sampling_steps.py` 121) and their grouped strings | nothing recorded | nothing recorded |
| possible Part 3 | the upstream G3 cleanups rewrite signatures: 47 contract comments on the functions PP §10 names (the four rank functions 27, of them 12 on `oversampled_ranks` in `ranks.py` and its two frontend methods; the two supercore orthogonalizations 10; `tt_reverse`, `tt_squash_tails` 3; `t3_absorb_tucker_into_tt` 2; `ut3svd_supercores` 2; `fv_to_t3` 2, the frontend's; `ut3_to_t3` 1; the corpus by function name) | `vmap` repair of about a dozen pytree classes' unflatten (HO l. 393-416) | yes, partly: `t3_operations`, `fv_conversions`, `ut3_conversions` are in stage 4's list |

**(a) Inside Part 1, before P19.**
- For: P19 rewrites `docs/reading_signatures.md` and `docs/contributor/signature_style.md` anyway (their exemplar
  `compute_mu` is deleted) and brings `CLAUDE.md` in line "in its documentation slice (P19), not before" (CLAUDE.md,
  Current state): a grammar settled first is documented once. The refactor has done this kind of change inside itself
  twice: M1 changed `signature_style.md`'s micro-grammar "in M1, the first slice that writes types, not in P19" (DMP
  §9.1, l. 469-471), and M5 was a comments-only slice typing ~100 public signatures, so that "the notation is reviewed
  once, as a whole" (DMP §7, l. 374-380). The `typ.Any` audit is already placed after K7, i.e. inside Part 1, on the same
  lines.
- Against: the K arc's rule "No slice edits a signature only to change its annotation" (KAD 92) and its process: a new
  stage is "a change of the scope" to pause for (KOH §3 l. 127-130), and "additions to the library go through the full
  review process" (CLAUDE.md). K5, K6, `from_t3` and P17 still rewrite sampling signatures and pinned refusal words
  (KAD 97: "The exact wording of every refusal is part of the design"; survey D C4), so annotations made before them
  are partly redone. Option B of the validator plan revises the two-tier ruling (TD 318-327) and O-18 (TD 331-340), a
  ruling to reopen mid-arc. Decisions 3 and 4 of the audit may still rename or move the corewise Hessians.

**(b) Between Part 1 and Part 2 ("Part 1b").**
- For: Part 1's surface is final after P19, and Part 2 "adds to Part 1's interface and does not change it" (TD l. 134;
  P1P §1 l. 105-118), so annotations survive it except where it adds optional parameters; Part 2 is then written
  against checked comments, under a lint ratchet (validator `PLAN.md` §12). Part 2's own "hard typing inside the
  engine" (a `Q` letter in `jet_contract`'s grammar; types on the declared graph checked at import, TD 931-936) is a
  typed notation of the same family; one language settled first gives it something to extend. No release waits on
  Part 1 alone ("No release until Part 1 and Part 2 are both done").
- Against: P19 would document the current grammar on the two convention pages and Part 1b would rewrite them again
  (unless P19 leaves their grammar sections to it). The `typ.Any` audit was promised "at the end of the arc (once all
  planned K slices are done)"; moving it into 1b puts it after P17 and P19, whose texts it may change. Part 2 is what the
  release and the measured slowdown wait on ("at scale its forwards are 2-6x slower" until row 5.5 is fixed, TD
  938-945).

**(c) After Part 2.**
- For: every signature final, Part 2's added keywords and any typed `jet_contract` grammar included. The possible Part
  3 rewrites stage-4 modules (the upstream G3 cleanups of PP §10, l. 897-903) and the pytree classes' unflatten (HO
  l. 393-416), so a validator could share that pass rather than precede it.
- Against: P19 documents a grammar the validator then changes; the `typ.Any` audit's promised timing; Part 2 written
  against unchecked comments, and its typed grammar designed before the validator's language, so the two notations
  may have to be reconciled.

**What the documents do not settle:** whether option B (contracts at the algebra backend's entries) is wanted at all;
the order of the `typ.Any` audit against `from_t3` and P17; and whether P19's rewrite of the convention pages may leave
the grammar to a later stage. The records contain no statement about a validator.
