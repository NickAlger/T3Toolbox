# 06 · What was built: the packing arc, the pieces after it, and the two side arcs

## Purpose

This is the record of what was built on the branch `graded-messages` from 2026-11-23 to 2026-12-05, one piece at a
time: what each piece was for, what it left in the library, how it went, and where its full record now lives. It
replaces several hundred per-slice files (design notes, handovers, review rounds and responses, carry-over notes) as
the thing one reads. Those files move to the archive unchanged; their review cycles are summarized here by their main
points, as the maintainer asked.

Why the work was done at all, in one paragraph. The graded-messages refactor (Part 1) gave every sampling operation
(`probe`, `apply`, `entries`, their derivatives and transposes) one engine. It left a loose seam: how per-mode data
crosses between the ragged layer (tuples of arrays of different widths) and the uniform layer (padded arrays with
masks). The uniform functions accepted both forms, packed ragged input themselves and unpacked their outputs to match,
and one of those silent conversions gave wrong answers. The packing arc (slices K0 to K7) replaced that behaviour with
one predictable rule, redesigned the data weights on the way, and finished with guards against code that quietly
relies on zero padding. The pieces after K7 cleaned up the padding behaviour of the rest of the uniform layer.

## What this covers

In order of time:

- the packing investigation (2026-11-23/24) and the packing plan (2026-11-24/25), briefly;
- the packing arc, slices K0 to K7 (2026-11-25 to 2026-12-05);
- the small pieces of 2026-12-05 after K7, plus the adam investigation of 2026-12-02, which stood apart from the slices;
- the two side arcs: the "How do I ...?" pages (2026-12-04/05) and the matcher plan (2026-12-03);
- the git cleanup of 2026-12-05.

It does not cover the design as it stands (that is `04_DESIGN_data_space_and_packing.md`), the slices before (P0 to
P16 and M0 to M5, in `05_BUILT_part1.md`), or open work (see the last section).

## Connected documents

- Read `01_OVERVIEW.md` first for where these arcs sit in the whole refactor.
- `04_DESIGN_data_space_and_packing.md` states the design these slices built (forms, weights, padding, masking); read
  it with this one when a block below says "the rule".
- `05_BUILT_part1.md` is the record of the slices before; this document continues it.
- `07_REMAINING_PART1.md`, `08_ROADMAP.md` and `09_DECISIONS.md` hold everything these pieces left open.
- `10_PROCESS.md` tells how the slices were run and what went wrong with the process; here the process appears only
  where it shaped a piece.
- `02_GLOSSARY.md` for any term; the ones this document leans on are defined just below.

**Status:** 2026-12-05. Facts checked against commit `8530f679` on the branch `graded-messages`. Times are US Central
(the commits' `-0600`). Where a survey report and git disagreed, git was followed.

## Words used throughout

- **Ragged layer / uniform layer.** The ragged layer stores a Tucker tensor train as tuples of cores of their own
  shapes (`TuckerTensorTrain`, `T3Tangent`, backend `t3_*`, `tv_*`). The uniform layer pads them into stacked
  "supercores" with host-numpy boolean masks marking the real slots, so that jax can vectorize
  (`UniformTuckerTensorTrain`, `UT3Tangent`, backend `ut3_*`, `utv_*`).
- **Per-mode object.** Anything with one array per tensor mode: the probe vectors `ww`, a probe output, the data `y`
  of a probe fit, a weight, a residual. **Ragged form**: a tuple or list of `d` arrays of widths `N_i`. **Packed
  form**: one array with the mode axis first, each mode zero-padded on its last axis (the **edge**) to a common width
  `N`.
- **Padding, junk.** The slots of a uniform array outside the real data. **Junk** is whatever sits there; **hostile
  junk** is `inf`, `-inf` or `nan`.
- **Masking by product** (`x * mask`) and **masking by selection** (`where(mask, x, 0)`). They agree on finite junk;
  only selection keeps `nan` and `inf` out, since `0 * nan = nan`.
- **The engine.** `backend/sampling_variables.sampling_variables`, the one function that computes every sampling
  quantity. **The twins**: the 19 public uniform sampling functions in `backend/ut3_sampling.py` and
  `backend/utv_sampling.py`, each mirroring a ragged function.
- **Oracle and batch.** The fitting layer's data access since P16: `backend.fitting.LeastSquaresOracle` answers an
  optimizer's queries about a `LeastSquaresBatch` (the kind, the jet shape `order`, the sample, the data, the weights).
- **The translation.** Code in `t3toolbox/optimizers.py` that keeps the 2026.5.0 optimizer call form working (for
  example `newton_cg(geometry, 'apply', ww, b, x0)`); it is to be deleted in P17.
- **Slice, part, round.** A slice is one reviewed unit of work: a design note reviewed in rounds (verdict NOT YET or
  SIGN OFF), then a build reviewed in rounds, then one commit. Large slices were built in **parts** on a local
  **side branch** (`k1-wip`, ...) and **squashed** into one commit on `graded-messages`. A **handover** is the
  builder's report. The **orchestrator** is the Claude session that ran the slices; **agents** were the implementers
  and reviewers it launched.
- **The gate.** The full check before a commit (`implementation/run_gate.sh`): the test suite, module doctests, the
  quickstart and docs pages, the 14 examples, Sphinx with `-W`, and on request the **slow tier**. The **floor** is the
  oldest supported environment (Python 3.9, jax 0.4.30), which CI runs as its second leg.
- **Released.** In 2026.5.0, the last release. A released behaviour that changed needs a line in the CHANGELOG,
  written in P19.
- **The principles of the investigation.** *The layer rule*: each layer takes and returns its own form, and no
  sampling function converts between them. *G1*: data whose widths differ from the target's shape is a user's bug,
  never a request to pad; widths are checked on the ragged form. *G2*, "liberal in, canonical out": a function that
  holds the masks reads none of its inputs' padding and returns zero padding. *G3*: one mathematical operation per
  function, one return type (no `kind` switch). The current statements are in `04_DESIGN_data_space_and_packing.md`.

**Where the records are.** In the "Records" lines below, a path that does not start with `dev/` or `docs/` is relative
to `dev/archive/graded_messages_2026-12-05/` (the old `dev/graded_messages/`, moved unchanged). Two files serve every
slice: the orchestrator's slice log `implementation/LOG.md` (lines 1501 to 2066 cover this stretch) and the decision
log of the packing arc `implementation/K_ARC_DECISIONS.md` (entries 1 to 222; "decision n" below means entry n). The
agents' brief for the arc is `implementation/K_BRIEF.md`; the orchestrator's resume file, with the closing state in its
§0, is `implementation/K_ORCHESTRATOR_HANDOFF.md`.

---

## The pieces at a glance

"Tests" is the number of passing tests after the piece (the suite also had 5 skipped and 1 expected failure up to K4,
7 skipped from K5). Before K0 the suite stood at 1,979. Cost: parts built; review rounds (design + build); agents
besides the orchestrator; working hours; tokens where recorded.

| Piece | Date | Commit | What it did | Tests | Cost |
|---|---|---|---|---|---|
| Packing investigation | 11-23/24 | `3375d213` | Asked whether the uniform layer's silent packing was right; set the layer rule, G1, G2, G3 | 1,979 | Nick and Claude, no agents |
| Packing plan | 11-24/25 | `1eda7fc8` | Specified K0 to K7; four critic rounds; signed off by Nick | 1,979 | 1 critic, 1 measuring agent |
| K0 | 11-25 | `282b46a9` | Deleted the old sampling kernels and kinds (Part 1's P20, moved first) | 1,882 | 1 part; 3 + 2 rounds; 3 agents; ~4 h; ~2.0M |
| K1 | 12-01 | `6229d101` | Two weights; kind and order move into the batch; the metric split by kind | 1,898 | 6 parts; 2 design + 7 prose + 10 build rounds; ~18 agents; ~19 h over 6 days; ~12M |
| K2 | 12-01 | `8771fe33` | New `backend/packing.py`: forms, packers, checkers | 1,939 | 1 part; 3 + 1 rounds; 4 agents; ~4 h; not recorded |
| K3 | 12-02 | `13439805` | The ragged layer takes sequences only; the entries index is numpy's multi-index | 1,946 | 2 parts; 6 rounds; 15 agents; ~14 h; not recorded |
| K4 | 12-03 | `614676f9` | The frontend takes one form per layer; `PackedVectors`; the frontend batch | 1,991 | 3 parts; 7 rounds; 21 agents; ~19 h active (32 h wall); not recorded |
| K5 | 12-04 | `9bf45937` | The uniform backend takes packed only and masks by selection | 2,034 | 3 parts; 6 rounds; ~13 agents; ~18 h; not recorded |
| K6 | 12-04 | `e2dbba9b` | Kind-switched helpers split by kind, ragged only; `aligned_padded_frame` returns four | 2,047 | 3 parts; 5 rounds; ~8 agents; ~12 h; not recorded |
| K7 | 12-05 | `37415450` | Junk guards (a coverage registry, hostile test helpers); the same-frame guard fixed | 2,073 | 2 parts; 3 + 2 rounds after a redesign; ~8 agents; ~12 h; not recorded |
| Corewise `mask=` | 12-05 | `8cea63d9` | Optional mask on the corewise comparisons and reductions; uniform equality reads real slots | 2,083 | |
| Junk-rule survey | 12-05 | (notes only) | Looked for places where "junk in, clean out" had been read too literally | 2,083 | |
| Doubled `allclose` | 12-05 | `ba58cc4a` | Deleted three stale `allclose` definitions that had shadowed the documented ones since 2026.2.0 | 2,088 | |
| `local_model(frame=F)` | 12-05 | `99f0d17a` | The local model keeps the caller's frame object | 2,092 | |
| Padding gaps | 12-05 | `d8bc281f` | Uniform corewise `retract`, `project` and `to_ut3` return zero padding in what they make | 2,092 | |
| `randn` zero padding | 12-05 | `402ee628` | `UNIFORM_COREWISE.randn` zeroes its variations' padding | 2,093 | |
| `zero_padding` keyword and guidelines page | 12-05 | `6ade2284` | Keyword on the uniform `randn`s; `docs/contributor/padding_zeroing_guidelines.md`, validated once | 2,095 | |
| Library survey, fixes A and B | 12-05 | `b58752e3` | `sum_stack` masks before it sums; tensor `+`, `-` and others return zero Tucker padding | 2,097 | |
| Adam investigation | 12-02 | (notes only) | Explained why adam on a manifold no longer reproduces 2026.5.0; not a bug | (no library change) | |
| "How do I ...?" pages | 12-04/05 | merged `8530f679` | Twenty task pages, 145 generated programs, a drift guard; no library change | (no library change) | |
| Matcher plan | 12-03 | merged `2200e159` | A plan for a shape-pattern matcher; nothing built | (no library change) | |
| Git cleanup | 12-05 | (tags) | Merged the two side arcs; tagged and deleted fifteen finished side branches | | |

The last day's pieces were run lightly (one implementer, a reviewer only where useful, from about 40 minutes to three
hours each; the times are in the blocks below, and the way of working in `10_PROCESS.md`). At the end, 2,097 passed, 7 skipped, 1 expected failure, 96,330 subtests, CI green on both legs.

---

## The packing investigation (2026-11-23/24)

**Purpose.** At the start, the uniform sampling functions accepted per-mode data packed *or* ragged; given ragged data
they packed it inside and unpacked the outputs back (the "mirror", introduced in July 2026 and recorded then as agreed
with Nick). The maintainer asked: is it correct, is it the right design, and if automatic packing stays, what
principle makes it predictable? He framed the session as "works out **what** to do, not how".

**What it produced.** No library change except one doctest (below). Its findings and rulings:

- An audit of the suite (a pytest plugin wrapping every public sampling function: 794 tests, 218 functions) showed the
  paths consistent, but found one released wrong answer: a ragged vector of the wrong width was silently zero-padded by
  the uniform backend and the engine (finding F1).
- The history showed the decision had flipped before: "packing-strict" in June (never implemented), the mirror in July,
  and the docs holding both for five months.
- Claude recommended absorbing the conversion at the lowest level. Nick chose instead to have no automatic packing at
  all, the **layer rule** (his "eagle's-eye view", 2026-11-24; Claude named it). His reasons: a user packing and
  unpacking in a loop is "almost certainly suboptimal", and an explicit call brings it to their attention; "the
  absorbing rule is a whole framework built to support something we do not want users to do." Firmness not recorded.
- **G1** (widths checked on the ragged form; author not recorded), **G2** (Claude's formulation, Nick agreed; widened
  the same day to "every public function", narrowed the next day by the plan notes), **G3** (Nick chose "a principle
  for every helper" over a one-off split, after Claude laid out the options).
- Rulings on the open points O1 to O6 and on cases taken one at a time, among them Nick's "The index is data, not a
  switch between operations", and his two concerns raised at O6: erosion ("new code may start taking for granted that
  the padded regions are zero", which became K7) and masks having to be threaded through functions.
- One doctest added to `jets.data_metric` outside the review process, allowed once by Nick for him to verify. K1 later
  deleted the function; nothing of that edit remains.

The decisions themselves are in `04_DESIGN_data_space_and_packing.md`; several of the session's rulings were reversed
within a day during planning, so the investigation's own documents are not a reliable statement of them.

**Records.** `PACKING_INVESTIGATION.md` (the working record, 1,944 lines; the only place the purposes of the layer
rule and G1 to G3 are argued in full), `PACKING_REFACTOR.md` (its decisions, superseded by the plan), `packing_audit/`
(the audit plugins; `junk_in_plugin.py` was the prototype of the K7 guard). Survey:
`dev/archive/consolidation_2026-12-05/survey/15_packing_investigation.md`.

## The packing plan (2026-11-24/25)

**Purpose.** Turn the investigation's decisions into slices that could be built and reviewed.

**What it produced.** `PACKING_PLAN.md`, revision 5: slices K0 to K7 with their order, gates and decision lists.
The process agreed in the planning session: Claude wrote the plan, one critic agent reviewed it, then Nick and Claude
reviewed it together. Four critic rounds over five revisions in about two days. What the critic's experiments caught that reading would not:

- the first slice order would have turned the whole uniform frontend red for a slice, because the frontend never
  packed (the twins did); hence the frontend slice K4 before the backend slice K5;
- a wrapper class with a `.shape` field gave a silently wrong sample count (5 for 10), because numpy reads `.shape`;
  hence the name `mode_sizes`;
- `1/abs(y)`, the commonest thing a user writes on packed data, puts `inf` in the padding and makes the objective
  `nan` under product masking; hence masking by selection in the engine;
- a per-slot weight table and a per-mode one have the same shape when `d = n + 1` (a case T3Polynomial meets), so a
  kind-free data metric would misread silently; hence the metric split by kind.

The planning also redesigned the weights. Nick saw that the weights were "a constant sticking point; it keeps coming up
as an edge case in open decisions ... This suggests that perhaps the design of the weights is not right." The
redesign (a block weight on the jet axes and a full weight of the residual's type) removed a class of special cases:
"this design is better. Let's do it." He signed off on 2026-11-25: "The decisions in 14 look fine, including the
naming collision with LeastSquaresBatch. I sign off on the design." The old Part 1 slice P20 (deleting the old kernels)
became K0.

**Records.** `PACKING_PLAN.md` (its "Nothing here is built" header is stale; §9 and §10, the remaining work, feed
`07_REMAINING_PART1.md` and `08_ROADMAP.md`), `PACKING_PLAN_NOTES.md` (the planning rulings, with Nick's words in §7
to §9), `reviews/packing_plan/` (four reviews, three responses), `packing_audit/K_MEASUREMENTS.md` (the counts the
plan used), `implementation/K_BRIEF.md` (the agents' brief, written at the arc's start, `5848e687`). Survey:
`dev/archive/consolidation_2026-12-05/survey/16_packing_plan.md`.

---

## K0: the old sampling kernels deleted (2026-11-25, `282b46a9`)

**Purpose.** Remove the pre-engine sampling code before any new rule was written, so that no rule needed an exemption
list for code about to disappear. This was Part 1's planned last slice, P20, moved to the front.

**What it left in the library.**
- Deleted `backend/sampling_derivatives.py` whole (3,534 lines, 57 public names) and 161 names in seven other modules:
  the `compute_*` / `assemble_*` helper chain of `probing`, the frame sweeps and `*_from_sweep` functions of `probing`,
  `apply`, `entries`, `ut3_sampling` and `utv_sampling`, and the old `SamplingKind` classes of `backend/fitting.py` and
  `backend/uniform_fitting.py`. About 11,400 lines in all, library and tests.
- After K0 every remaining sampling function is one call of the engine, except the ambient transposes and the `dense_*`
  references. Fitting reads data only through the oracle and the batch (K1 then reshaped both).
- 98 tests deleted with their subjects (five files whole, including the bridge tests that compared the engine with the
  old kernels); ten re-based onto the dense reference, jax autodiff or a dense einsum; one added,
  `tests/test_import_graph.py::test_the_old_sampling_kernels_are_gone`. `docs/api_reference.rst` lost the names gone
  since P16.

**How it went.** Design in three rounds. They caught a mutation in the evidence that could not fail (the tested
identity holds for any weight), library prose left to the build (written and reviewed in advance instead), a proposed
test pinning export lists that later slices would change, and a false sentence in `probing`'s new docstring. Build
reviewed twice by a second reviewer with its own tools; both sign off. Three scan floors (sanity thresholds that catch
a scan finding nothing) were lowered. The first implementer and first reviewer both filled their contexts. CI green.

**Records.** `implementation/K0_DESIGN_NOTE.md`, `implementation/K0_HANDOVER.md` (its §5 lists page prose left for
P19), the reviews `implementation/K0_*REVIEW*`, scripts and logs in `implementation/k0/`. Survey 17.

## K1: the two weights (2026-12-01, `6229d101`)

**Purpose.** Replace the one data weight, which kept producing edge cases, by the design the plan settled: the data
metric `M = γ · block_weight² · full_weight²`, where the **block weight** acts on the jet axes and the **full weight**
has the type of the residual `z`. Also make `y` exact (shaped like `z`), split the data metric by kind, and move
`kind` and `order` from the oracle into the batch. It had to be one slice: a tree with the engine on two weights and
the oracle on one would run and be wrong.

**What it left in the library.**
- `backend.fitting.LeastSquaresBatch(kind, order, sample, y=None, *, block_weight=, full_weight=, minibatch_scale=,
  drawn_indices=)` with `check`, `take`, `n_measurements`, `data_metric`; `kind` and `order` are static pytree data.
  `LeastSquaresOracle()` has no fields. `pack_batch(batch, N=None)`; `flat_draw(batch, batch_size)` (the one changed
  signature that was released, besides the old call form).
- In `backend/jets.py`: `probe_data_metric`, `apply_data_metric`, `entries_data_metric`; `probe_jet_to_dual_jet`,
  `apply_jet_to_dual_jet`, `probe_dual_jet_to_jet`, `apply_dual_jet_to_jet`; `derivative_block_weight_to_taylor`;
  `prepare_probe_derivative_data`, `prepare_apply_derivative_data`; the private `_metric`, the one place weights are
  squared. Deleted: `data_metric`, `blocks_to_weight`, `derivative_weight_to_taylor_weight`,
  `prepare_derivative_data`, `jet_to_dual_jet`, `dual_jet_to_jet`, `check_weight`, `uniform_fitting.pack_data`.
- The engine and the dense reference `backend/sampling_definitions.py` take `block_weight=` and `full_weight=`.
- Later changes: K2 moved the shape rule to `packing`; K5 deleted the engine's own copies of it; K6 made the K1
  functions refuse a `PackedVectors`.

**How it went.** Six parts on `k1-wip`: 0, kind and order into the batch (`78a34d77`); 1, the dense reference
(`31e3d100`); 2, the engine (`a6167bdb`); 3, the public `jets` surface (`914ee32d`); 4, the fitting layer and the
translation (`ff31188e`); 5, names and deletions (`96e64bb2`). Between parts 2 and 4, 172 test nodes were red by
design, each classified: the new rule refused the old weight form rather than misread it. The session stopped at a
part boundary on 2026-11-26 at 01:36, ahead of the maintainer's 03:00 limit, and resumed on 2026-11-30 at 23:48.
K1 added a prose review before each part's code: the public docstrings were written and reviewed first. It caught a
dtype rule that would have cast float64 data to float32, a weight caution that was wrong as written, and an oracle
path that skipped the engine and would have accepted a wrong-shaped block table silently. Reviews also caught a
returned block weight aliasing the caller's array at `order = ()`, and three mutants surviving part 3's tests.
A released behaviour the branch had lost since P16 came back: 2026.5.0 ran packed old-form probe data on a uniform
start, and the branch had refused it. Every single-weight number of the tree before K1 was reproduced bitwise,
optimizer paths included.
Nick on the full weight's public checkers: "I'm ambivalent ... You can use your judgement." CI green.

**Records.** `implementation/K1_DESIGN_NOTE.md` (its §9 carry list is stale), `implementation/K1_part5_PLAN.md` (§4:
the final list of what K1 left; §5: `typ.Any` classes), `implementation/K1_part5_HANDOVER.md` (§7, K1 as a whole), the
part handovers and reviews `implementation/K1_*`, `implementation/k1/` (174 files; `tally.py`, `any_table.py` and
`kept_text_check.py` were reused by later slices). Survey 18.

## K2: `backend/packing.py` (2026-12-01, `8771fe33`)

**Purpose.** Give the two forms one home before anything was refused: a module that says which form an object is in,
converts between them, and checks the ragged form against plain arguments. Additive.

**What it left in the library.**
- New `t3toolbox/backend/packing.py`: `form_of` (`'ragged'` for a tuple or list, `'packed'` for one array, else a
  `TypeError`: "the container is the form"); `pack_vectors(vectors, N=None, len_P=0)` and `unpack_vectors(packed,
  mode_sizes)`, moved here from `ut3_operations`; `pack_index`, `unpack_index`; the checkers `check_vectors`,
  `check_index`, `check_{probe,apply,entries}_data`, `check_{probe,apply,entries}_full_weight`. The checkers are
  checkers, not guarantees: no backend function calls them except the batch's `check`.
- `common.RaggedOrPacked`, a constrained `TypeVar` meaning "the form passed is the form returned". Nick chose the name
  ("Changed my mind. Go with RaggedOrPacked.") and ruled out an alias for a plain union: "I lean towards option C. For
  the union, we can spell out the exact type in the function signature." Firmness not recorded.
- `sampling_variables.frame_stack_shape` made public.
- The exception rule for the sampling layer: a wrong container is a `TypeError`; a wrong count, shape, size or dtype a
  `ValueError` (set by the orchestrator; listed for review in `09_DECISIONS.md`).
- Later changes: K3 deleted the old `jets` checkers in favour of these; K5 removed the re-export from
  `ut3_operations` and added `frame_padded_width`.

**How it went.** Design in three rounds: round 1 found non-array members with a `.shape` attribute passing the
checkers; the fix refused numbers, so the library's own output at one sample (a `numpy.float64`) failed its checker,
caught in round 2. A fresh builder read the design first (its notes found an internal message leaking out of eight
callers and `d = 0` giving an `IndexError`); a second reviewer prepared in advance (a `:py:` link that would have
stopped resolving silently after the move). Build: one round, sign off. CI green.

**Records.** `implementation/K2_DESIGN_NOTE.md` (the rationale of `packing`), `implementation/K2_HANDOVER.md`,
`implementation/K2_*REVIEW*`, `implementation/k2/`. Survey 17.

## K3: the ragged layer takes sequences only (2026-12-02, `13439805`)

**Purpose.** Apply the layer rule to the ragged side: a per-mode object there is a tuple or list of `d` arrays, and
nothing else. The entries index becomes a tuple of `d` integer arrays, numpy's own multi-index.

**What it left in the library.**
- 18 ragged sampling functions refuse a uniform object with a `TypeError` naming the uniform twin (private
  `sampling_variables._require_layout`); `probing._require_per_mode`; `_require_ragged_engine_sample`.
- `jets.check_sample`, `check_data` and two private checkers deleted; callers moved to `packing`'s checkers. The index
  readers go through one member reader, so members of different shapes no longer broadcast silently.
- `index_to_one_hot`, `dense_entries`, `t3_entries_ambient_transpose` and the dense reference take the tuple; the
  frontend entries methods stop converting the index.
- A released behaviour change: `x.entries(one (d,)+W array)` is now a `TypeError`. New page passage "The ways of
  asking for entries" in `docs/entries_apply_probe.md` (Nick: "Long is fine. Let's make sure we have examples that
  illustrate all the main ways of asking for entries."). New `tests/test_ragged_sequences.py` (a 376-row refusal
  table).

**How it went.** Two parts on `k3-wip`: T, the tests converted on the unchanged library (`c63e7886`), so the same tests
could be shown green before the library moved; then A, the library (`b72ca84e`). The design reviewer and the first
builder found the same blocking flaw independently (the tuple index broadcast members of shapes `(3,)` and `(1,)`
silently). Part A's texts review found a design choice that would have read a bool index as 0/1 in a uniform fit.
Released bugs closed: `x.entries((True, 0, 1))` read the bool as 1; `t3_entries_ambient_transpose` silently dropped an
extra index member; the old call form with a nested-list index crashed. 15 agents by the log's count; three builders
ran out of context before building anything, until the build was made as step scripts on a scratch copy. One
CI run was cancelled by the orchestrator's own push. CI green.

**Records.** `implementation/K3_DESIGN_NOTE.md`, `implementation/K3_partA_HANDOVER.md` (§5 to §7: what it left for K4,
K5 and P19), `implementation/K3_*`, `implementation/k3/` (`released_rows_*.txt` are evidence for P19's upgrade notes).
Survey 19.

## K4: the frontend takes one form per layer; `PackedVectors` (2026-12-03, `614676f9`)

**Purpose.** Give the uniform frontend its own packed type, so that the mode sizes travel with the data (G1 becomes
automatic for frontend users), and make the frontend take one form per layer. Built before the backend slice so that
the frontend stayed green.

**What it left in the library.**
- `PackedVectors` (in `uniform_tucker_tensor_train.py`, exported at the top level): `pack`, `unpack`, `array`,
  `mode_sizes`, `d`, `N`, `allclose`, `corewise_equal`; a jax pytree. Nick approved `d`, `N`, `allclose` and
  `corewise_equal` ("Yes").
- A frontend `t3toolbox.fitting.LeastSquaresBatch` with `pack()` and `unpack()` (Nick: "I lean towards adding a public
  unpack. But I could be convinced otherwise", then "Ok sounds good. Agree to add it."); `prepare_batch`; structural
  `__repr__` on both batches; `LocalModel.batch`, `.residual`, `.jacobian`.
- The uniform frontend's sampling methods take and return `PackedVectors` only; the private `_is_packed`,
  `_check_sample`, `_accept_packed` and `tucker_tensor_train._as_index` deleted. The uniform `entries` refusal names
  the backend's `packing.pack_index` (Nick: "Backend packing function").
- `backend.common._rebuilt`, so that the new pytree classes survive `jax.vmap` on jax 0.4.30. Nick on the older
  classes: "Vmap is nice-to-have if it works, but not worth bending over backwards to support"; their repair went to
  the Part 3 list.
- The adam warning reworded to "ill-advised and unsupported" (see the adam investigation below).
- Later change: the corewise mask piece made `PackedVectors.corewise_equal` compare real slots only.

**How it went.** Three parts on `k4-wip`: A, additive (`b5be7453`, the new forms accepted beside the old); T, the tests
(`6af185e5`); R, the refusals and removals (`8b067b2e`). Design in three rounds; round 1 was blocking: the translation
would have dropped released call forms with an already packed sample. Paused 09:45 to 22:43 on 2026-12-02 at the
maintainer's request. The floor caught `vmap` failing on jax 0.4.30 before CI did. Released bugs closed: a packed array
built for other mode sizes at the same `N` was accepted silently by every uniform probe, apply, transpose and tangent
map (now refused by comparing mode sizes); `ux.entries((True, 0, 1))` read the bool as 1; a raw "not subscriptable"
error now names `.unpack()`. 21 agents; three reviewers ran out of context before their long runs, until briefs had
them start the run before reading. CI green.

**Records.** `implementation/K4_DESIGN_NOTE.md`, `implementation/K4_partA_HANDOVER.md`,
`implementation/K4_partR_HANDOVER.md` (§5 to §7: what it left), `implementation/K4_*`, `implementation/k4/`
(`released_fits_records*.txt` are the 2026.5.0 pins for P19). Survey 19.

## K5: the uniform backend takes packed only, and masks by selection (2026-12-04, `9bf45937`)

**Purpose.** Apply the layer rule to the uniform backend: it takes packed objects only, never converts, and keeps junk
out of every result, including `inf` and `nan`.

**What it left in the library.**
- The engine selects (`where(mask, x, 0)`) every floating input on entry, before the dtype is read and before any cast,
  and every output on exit (`_mask_variable`), the echoed sample `'w'` included. The oracle's sums and
  `data_preparation.ut3_unscale_coordinates` select too. These three are the places that hold the masks for data; the
  rest of the uniform library still masks by product (this mix is now an open question, `09_DECISIONS.md`).
- The data-space steps act on the packed array in one operation, and shape reads use whole supercores, so the compiled
  program does not grow with `d` (pinned by `tests/test_dispatch.py::TestTheProgramIsTheSameInD`).
- New public `sampling_variables.frame_padded_width(frame)` (Nick: "yes to the name frame_padded_width"). The engine's
  own copies of the data rule were replaced by one `_check_data_space` over `packing._check_against_z`.
- Deleted: `ut3_operations.is_packed`, `pack_if_ragged` (45 call sites), the re-exported `pack_vectors` and
  `unpack_vectors`, `uniform_fitting.pack_sample`. Refusals name the fix (`packing._packed_refusal_end`).
- Released silent wrong answer closed: 2026.5.0's uniform backend packed a ragged sample without reading its widths, so
  `ut3_apply(data, ww)` with widths (7, 7, 7) on a tensor of shape (4, 5, 6) padded to 7 ran and silently dropped
  coordinates. Ragged input is now refused.
- Tests: `TestJunkIsNeverRead`, `TestAgainstTheDenseReference`, `TestTheGradientThroughTheSelection`, a covering design
  with hostile junk; `tests/test_sampling_uniform.py` joined `run_gate.sh`'s slow tier.
- Later changes: K7 refused a frame's stores given in the wrong container; on 2026-12-05 the masking mechanism became
  an open question.

**How it went.** Three parts on `k5-wip`: T, tests converted on the unchanged library (`31bd509d`); S, selection and
single operations (`8f420e40`); R, refusals, deletions, texts (`b2de5de3`). Design in two rounds: the reviewer wrote
its own first look and a junk matrix before the design existed (today's tree failed about two thirds of the `inf` and
`nan` rows); round 1 narrowed the allowed rounding to a list of measured keys, not a tolerance, and extended zero
padding out to the unscaling's TT supercore. Values: of 1,384 engine arrays, 1,320 bitwise, 48 differing only by the
sign of a zero, 16 by rounding (probe `f` and `Jp_norm_sq`); a junk matrix of 5,056 runs with `0`, `1e3`, `inf`, `nan`
in every padded slot gave every output finite and bitwise the clean run (before K5, 2,544 failed). An orchestrator
ruling on reachable code (decision 154) was wrong and withdrawn a minute later on the builder's trace. Three builders
per part was the rule; part R's handover was written from the records by a fresh agent. CI green.

**Records.** `implementation/K5_DESIGN_NOTE.md` (its §3 and §8 state the design as built),
`implementation/K5_partS_HANDOVER.md`, `implementation/K5_partR_HANDOVER.md` (§6 to §8: what it left; the `typ.Any`
table), `implementation/K5_*`, `implementation/k5/`. Survey 20.

## K6: the remaining helpers, kind-first and ragged only (2026-12-04, `e2dbba9b`)

**Purpose.** Apply G3 to the last helpers that took the kind as a string and branched on it, and to the geometry
member whose `timing` switch changed its return type.

**What it left in the library.**
- `backend/jets.py`: `probe_derivatives_to_taylor`, `apply_derivatives_to_taylor`, `probe_taylor_to_derivatives`,
  `apply_taylor_to_derivatives` replace `derivatives_to_taylor` and `taylor_to_derivatives`.
- `backend/data_preparation.py`: `{probe,apply,entries}_data_block_norms`, `{probe,apply}_rescale_direction`,
  `{probe,apply}_rescale_coordinates` replace `data_block_norms`, `rescale_direction`, `rescale_coordinates`;
  `check_coordinate_scales` raises a `TypeError` for a wrong container; `t3_unscale_coordinates` checks its scales and
  refuses a uniform point. `t3toolbox/fitting.py` has its own `probe_rescale_coordinates` and
  `apply_rescale_coordinates`; the frontend `rescale_coordinates` is gone. These helpers are ragged only.
- Every geometry's `aligned_padded_frame` takes `timing` and returns four elements, `(frame, centers, movements,
  seconds)`; `backend/optimizers._aligned_padded_frame` is the one checked call. This changes a released extension
  protocol (2026.5.0 returned two or three elements); a 2026.5.0 custom member was already broken on the branch by
  P16. The orchestrator told Nick and went ahead "unless he says otherwise"; no reply is recorded (`09_DECISIONS.md`).
- K1's functions refuse a `PackedVectors` naming `.unpack()`; three dead nested copies in `sampling_steps.py` deleted.
- Nothing moved numerically.

**How it went.** Three parts on `k6-wip`: A, the new functions beside the old (`25b8ef96`); T, tests, six examples and
two pages converted (`b066ec96`); R, deletions and refusals (`816e8199`). Design in two rounds; round 1 found a
geometry member of the wrong arity passing silently through `padded_start`, a `y` missing a mode divided by another
mode's scales (branch only), and a page sentence made false. Every part signed off in its first round. About twelve
hours against K5's eighteen; the log's reasons: the reviewer's first look came before the design, and the library
change was the designer's reviewed prototype copied mechanically. Still heavy for unreleased helpers: a 151-row
refusal table, a 5,620-case battery, a value-witness plugin. CI green.

**Records.** `implementation/K6_DESIGN_NOTE.md`, `implementation/K6_partR_HANDOVER.md` (§5 to §7: P19 lists),
`implementation/K6_*`, `implementation/k6/`. Survey 21.

## K7: the guards against junk in the padding (2026-12-05, `37415450`)

**Purpose.** Answer Nick's erosion concern from the investigation: "Over time, new code may start taking for granted
that the padded regions are zero, because in all of their examples the arrays are fed in from library functions which
make this guarantee."

**What it left in the library.**
- `tests/test_junk_coverage.py`, the **registry**: it enumerates `ut3_sampling.__all__`, `utv_sampling.__all__` and
  the three places that hold masks, plus a hand-written list of frontend entry points that take padded objects. Each
  row runs once on clean inputs and once with junk in every padded slot (non-finite where a mask is held); real slots
  must agree bitwise. A new public sampling name without a row fails. 66 rows at K7, 4 of them "known gaps"; at
  `8530f679`, 74 rows and none known (later pieces fixed the gaps and added rows).
- `tests/_hostile.py`; the shared test helpers (`_fits.uniform`, `_fits.frontend_batch`, `_derivative_data._packed`)
  put junk in the padding by default, with `junk=` to opt out.
- The rule for new code in `docs/contributor/testing_strategy.md`, section "Junk in the padding: where it is checked,
  and the rule for new code". It still states the plain "every output's padding is exactly zero", which the later
  guidelines page qualifies (an item for P19, in `07_REMAINING_PART1.md`).
- **A released bug fixed (since 2026.2.0).** `fitting._require_at_frame`, the local model's same-frame guard, compared
  uniform frames unmasked: it wrongly refused a tangent whose frame differed only in its padding (safe mode) and
  silently accepted a tangent at a frame with other rank masks (unsafe mode and under `jit`). It now refuses different
  shapes, mode sizes or rank masks in every mode, and compares masked values in safe mode. Making the rank-mask check
  structural changes a documented safety contract; it was the reviewer's judgement accepted by the orchestrator, and
  is listed in `09_DECISIONS.md`.
- Structural refusals: a frame's stores in the wrong container (a generator, which ran in four readers, is refused);
  sample members that are not arrays (a list member had crashed the ragged engine with an `AttributeError`). Several
  messages reworded so that the fix they name is true.

**How it went.** The first design was out of proportion to its goal. Revision 0 measured that tests build uniform
objects mostly by the library's own constructors (836 of 1,090 build sites inline), so hostile test helpers alone
would leave most tests clean. It proposed a test-only plugin, installed from `conftest.py`, that wrapped the library in
every test run: it junked whatever test code built (by inspecting the call stack) and wrote `inf`/`nan` into every
input at the three mask-holding places. Its evidence: only 7% of the suite's 41,600 uniform engine calls saw any junk,
and "6 of 8" mutants that drop a selection survived. The reviewer found a blocking flaw (the wrapper switched itself off
silently when its own code failed) but, like the designer and the orchestrator, recommended the plugin, and it went to
Nick (decision 176). He rejected it at 03:55: "This feels like an overly complicated solution which arises when trying
too hard to satisfy mis-specified constraints ... Automatically preventing drift in the uniform layer padding is a
small goal in the grand scheme of the library, but the proposed solution involves a complete restructuring of the way
testing is done." The orchestrator's own diagnosis: it had let a proxy (the share of calls that see junk) become the
goal, and passed on the "6 of 8" figure, which was measured with K5's dedicated junk tests switched off. Re-measured
with them on, the suite killed all 18 dropped-selection mutants; the lean registry alone also killed all 18, found the
same-frame bug, cost about 2 seconds of test time, and broke only five negative-control tests when the helpers turned
hostile. Nick: "This sounds about right." (04:20, decision 178). A fresh reviewer called the lean design "the right
size for its goal" and cut its one piece larger than the goal (a bucket of precondition cases).

Built in two parts on `k7-wip`: D, the library changes (`8293413d`); ABC, the registry, helpers and page
(`955290e5`). One round each, sign off. K7 was committed at 11:22; with CI green on both legs (`3f5c8783`) the arc
paused at 11:53 at Nick's word ("Once K7 is complete, please pause.").

**Records.** `implementation/K7_DESIGN_NOTE.md` (revision 2, the lean design; §3 and §4 say what it does not catch and
why the plugin was dropped), `implementation/K7_partD_HANDOVER.md` (§5: user-visible changes for P19),
`implementation/K7_partABC_HANDOVER.md` (§7: how to add a registry row), the design reviews and responses
`implementation/K7_DESIGN_*` (round 1 reviewed the withdrawn plugin), `implementation/k7/` (the withdrawn plugin's
drafts in `k7/proto/plugin_withdrawn/`). Decisions 175 to 188. Survey 21.

---

## The small pieces after K7 (2026-12-05)

After the pause, Nick ordered small pieces one at a time and asked that they stay light: "This should be very simple
light edits and not require sub-slices or extra machinery." Each was one implementer looking first and then making the
smallest change, the suite run once, and a reviewer only where judged useful (Nick, decision 204: "you can use
judgement about when to use a reviewer"). Every piece landed through a small side branch with CI green. The decisions
of the day about padding are stated in `docs/contributor/padding_zeroing_guidelines.md`; the summary here is per piece.

### Corewise `mask=` (`8cea63d9`, 2,083 tests)

**Purpose.** Let the corewise comparisons and reductions read real slots only, so that a uniform object with `nan` in
its padding is equal to itself.
**What it left.** An optional `mask=` (a tree of host bool arrays like `X`; `None` is the old code exactly) on seven
functions of `t3toolbox/corewise.py`: `corewise_equal`, `corewise_dot`, `corewise_stack_dot`, `corewise_norm`,
`corewise_stack_norm`, `corewise_err`, `corewise_relerr`. Each operand is selected before the product (selecting the
product gives a `nan` gradient). Private helpers `corewise._mask_children`, `corewise._selected`,
`backend.common._supercore_real_slots`. Nick's rulings: uniform `corewise_equal` compares masks and shapes bitwise and
the supercores on real slots only (a change from 2026.5.0's documented behaviour; "J1: Yes, compare real slots
only."); `utv_corewise_inner` switched from product to selection ("J2: Option B.").
**How it went.** Plan reviewed once, build reviewed once. About three hours; the library change came in at more than
twice the estimate of about 70 lines. Planning it turned up the doubled `allclose`.
**Records.** `implementation/corewise_mask/` (`PLAN.md`, `PLAN_REVIEW.md`, `HANDOVER.md`, `REVIEW.md`, `records/`).

### The junk-rule survey (notes only)

**Purpose.** During the mask piece, Nick noticed that the fix K7's registry named for its known gaps ("one selection
of the result ... in retract / project"), read plainly, would have zeroed a frame that a projection only carries along
(decision 191): "A user who asks for their tangent vector to be projected does not intend to get a new frame." His
rule: what is new in an output has zero padding; what is carried through is returned untouched (firmness not
recorded). He then ordered a survey "looking for cases where a blind reading of the junk-in clean-out rule may have
led to unintended or undesirable consequences" (decision 194).
**What it produced.** Nine findings, no library change. Their outcomes: the local model should keep a caller's frame
(done next); the corewise `project` and related gaps (done in the padding gaps); `ut3_unscale_coordinates` keeps
zeroing its TT supercore, against the survey's recommendation (Nick, decision 198, **firm**, with his two tests: what
the function's contract hands back as "the same thing", and what would break either way); the engine's echoed sample
and held variables stay zeroed copies (**tentative**: "the preference is weak, and the decision may be reversed later
with little fanfare"); the batch's `take` left as a holder. The survey's list of sentences stating the plain rule is
open work for P19.
**Records.** `implementation/JUNK_RULE_SURVEY.md`; decisions 191 to 206.

### The doubled `allclose` (`ba58cc4a`, 2,088 tests)

**Purpose.** `T3Frame`, `T3Variations` and `UT3Variations` each defined `allclose` twice. The newer definitions of
2026-08-24 (a symmetric reference `max(‖a‖, ‖b‖)` and a dtype-dependent default `rtol`), which the 2026.2.0 changelog
describes, sat above the older ones, so the old ones were live and the new ones dead code for three releases.
**What it left.** The three old definitions deleted; `UT3Variations.allclose` reads real slots via the masked
`corewise_stack_dot`; `T3Variations.allclose` raises a `ValueError` on different stack shapes. A new test fails if any
class defines a method twice. Nick: "Yes, do it as a small fix after the mini-arc."
**How it went.** One review; about 40 minutes.
**Records.** `implementation/allclose_fix/` (`NOTES.md`, `REVIEW.md`).

### `local_model(frame=F)` keeps the caller's frame (`99f0d17a`, 2,092 tests)

**Purpose.** A local model built at a given frame `F` re-derived its frame, so the tangents it returned lived at an
equal but different object. Finding 5 of the junk-rule survey.
**What it left.** Three lines in `fitting.local_model` seed the model's cached `frame` with `F` (no new field, since
P16's review had rejected storing the frame twice): `model.frame is F`, and gradient and Hessian products are tangents
at `F`. After a pytree or `jit` round trip the frame is derived again. Nick held this with medium confidence: "not so
confident in it as to make it a hard rule."
**How it went.** Read by the orchestrator, no reviewing agent; about 40 minutes. `model.batch` (rebuilt on each
access) was left, as a lean.
**Records.** `implementation/carried_frame/LOOK.md`.

### The padding gaps (`d8bc281f`, 2,092 tests)

**Purpose.** Close the registry's four known gaps: the uniform corewise geometry passed a start's junk through to its
results.
**What it left.** `UNIFORM_COREWISE.retract` (and its backend `_uniform_additive_retraction`, `utv_corewise_retract`)
returns zero padding; `UNIFORM_COREWISE.project` returns a new tangent at the **same frame object** with selected
variations (it had returned its input); `utv_to_ut3`, behind `UT3Tangent.to_ut3`, selects before returning. Private
helper `backend.common._select_real_slots`. The registry lost its known rows, gained two, and now checks that a
returned tangent carries the given frame object. Clean-padding results bitwise unchanged, optimizers included.
**How it went.** No reviewing agent; about 1.5 hours. Found in passing: `UNIFORM_COREWISE.randn` left random values in
the padding, and `utv_to_ut3`'s docstring says "FULL ones" where the code appends zeros (left for P19).
**Records.** `implementation/padding_gaps/LOOK.md`.

### `UNIFORM_COREWISE.randn` zero padding (`402ee628`, 2,093 tests)

**What it left.** `randn` returns `self.project(...)` of its raw draw, as the manifold geometry does. The implementer
found that a test had become vacuous (its input padding was now zero) and rebuilt it from the raw draw.
**How it went.** No reviewer; about half an hour. A process handoff for a separate session on the working method was
written at the same time (`f975600e`; see `10_PROCESS.md`).
**Records.** `implementation/padding_gaps/RANDN.md`.

### The `zero_padding` keyword (`6ade2284`, 2,095 tests)

**Purpose.** Nick asked whether tests had relied on `randn`'s junk. They had: three groups of tests had silently
weakened when `randn` started zeroing. He also wanted a way not to zero.
**What it left.** `zero_padding: bool = True` on `UNIFORM_COREWISE.randn`/`randn_like`, `UNIFORM_MANIFOLD.randn`/
`randn_like`, `SharedGeometry.randn`/`randn_like` (uniform base only), and `UT3Variations.randn`/`randn_like`, whose
default changed to zero padding (a released-behaviour change). `False` keeps the raw draw in the padding with the same
real values. Private helper `uniform_manifold._keep_raw_padding`. The weakened tests pass `False`. Nick on its scope:
"Medium confidence. Not precedent." The ragged geometries take no such keyword.
**How it went.** A survey agent and an implementer; no reviewer.
**Records.** `implementation/padding_gaps/RANDN_SURVEY.md` (one test-quality caveat open),
`implementation/padding_gaps/RANDN_KEYWORD.md`.

### The zeroing guidelines page and its validation (landed in `6ade2284`)

**Purpose.** Replace "junk in, clean out", which had been applied as a rule and over-reached several times, with
guidance a person or an agent can reason from.
**What it left.** `docs/contributor/padding_zeroing_guidelines.md` (105 lines), listed in the contributor guide. It
separates **reading** (no real value may depend on the padding; close to absolute) from **returning** (what the
returned padding holds; a judgement call), and asks of each piece of an output: made or carried; the contract; what
breaks downstream either way; cost; and, when still unsure, the `zero_padding=` keyword. It is mechanism-neutral: it
says padding must be masked out, not how. Nick, **firm** (decision 218): "it is important that we be disciplined and
not change the guidance document or create more precedent, unless there is a strong reason to do so."
**How it went.** Drafted by the orchestrator from Nick's principles; corrected by him several times. Validated once:
a context-free agent read only the page and answered nine cases; it agreed on seven and differed on adding two tangents
and adding two tensors. Nick changed his own answer on tensors to "zero" and let the agent's answer on tangents stand:
"If we try too hard to make the agents match our decisions in borderline cases, we are trading lower variance for
higher bias." The page then gained a worked case and definitions (`53f22f80`, on the side branch) and, after the
library survey below, its "never a multiply" was removed because it ran ahead of a decision Nick had not made. The page
as it stands has not been validated since those changes.
**Records.** `dev/archive/consolidation_2026-12-05/zeroing_validation/` (`PROMPT.md` and `CASES.md`, reusable for a
second run; `OUR_ANSWERS.md`; `AGENT_ANSWERS.md`).

### The library survey from the page, and fixes A and B (`b58752e3`, 2,097 tests)

**Purpose.** Check the uniform layer against the new page.
**What it produced.** One read-only agent, told not to read `dev/`. With clean inputs every made output had zero
padding. With junk: six places read the padding (two even with finite junk), ten return junk in something they make
(five sure, five a lean), one carried-but-new case; all 22 frame-identity checks held. Nick: "Fix A, B"; the leans
left; the mechanism "requires further thought", which opened `dev/OPEN_QUESTION_masking_mechanism.md` (whether the
uniform layer should mask by product or by selection; see `09_DECISIONS.md`). Until it is answered, fixes use the
module's existing mask functions.
**What fixes A and B left.** Through the existing product masks, no new helper: `ufv_variations_sum_stack` masks
before summing (one element's padding had landed in a real slot when the stack's masks varied, off by 2.1e3 on values
of size 7.8, a wrong answer); `ut3_squash_tails` returns the masked Tucker supercore it already computed, so tensor
`+`, `-`, `sum_stack` and `squash_tails` return zero Tucker padding; the TT orthogonalizations likewise;
`ut3svd_supercores` and `_ut3svd_shared_supercores` state "zero padding in" as a precondition. Six code lines; tests
that fail before and pass after. No reviewer; CI green (`4da89c93`).
**Records.** `dev/archive/consolidation_2026-12-05/zeroing_validation/LIBRARY_SURVEY.md` (holds the unfixed rows) and
`AB_LOOK.md`.

### The adam-on-manifold investigation (2026-12-02, during K4's design)

**Purpose.** A K4 reviewer measured `adam` on the manifold geometries differing from 2026.5.0 by a relative 3e-4 to
8e-4 after a few steps, while other optimizers agreed to about 1e-10. Was the manifold path wrong?
**What it found.** Not a bug. In 2026.5.0 itself, perturbing the data by 1e-14 moves adam's iterate by 3.5e-4 after two
steps. After the first retraction every singular value the frame sweep sees is exactly 1, so the singular vectors are
fixed only up to a rotation that rounding chooses; gauge-invariant quantities do not move, but adam's elementwise
moments are not invariant. A bisection of 35 commits found two rounding-level change points (P12a and P16). Nick: "I
don't think adam actually makes sense on the manifold because the entries of the representation have no meaning
there," and asked to allow it with a warning that it is "ill-advised and un-supported".
**What it left.** No behaviour change; K4 reworded the warning, `adam`'s docstring and the fitting page.
**Records.** `implementation/ADAM_MANIFOLD_INVESTIGATION.md`, scripts in `implementation/adam_investigation/`;
decisions 122 to 125.

The session closed at 22:52: "that is all for now. I will do the cleanup in another session."

---

## The side arcs

### The "How do I ...?" pages (2026-12-04/05)

A separate session wrote task-oriented documentation on its own branch, `howdoi-docs`, off `main`, committing through
a separate git index so the refactor's working tree was never touched. No library code changed.

**What exists, and where.**
- Twenty pages in `docs/howdoi/` (15,143 lines; arithmetic, rounding, stacking, ragged and uniform, creating, tangent
  vectors, checking, marginals, outside tools, ranks, numpy and jax, orthogonalizing, tensor trains, weights, safety,
  shared factors, modes, errors, compressing, reproducibility) and a landing page `docs/howdoi/index.md` in five
  groups. Each page shows its task in every cell of {ragged, uniform} × {tensor, tangent vector} × {frontend, backend}.
  The pages leave out sampling, fitting and packing, which were under change.
- 145 standalone programs in `examples/howdoi/`, generated from the pages, never edited by hand.
- The drift guard `docs/howdoi/check_howdoi.py`: runs every program, checks the printed output against the page, the
  program files against the page code, and every link. Run by hand; not in CI.
- `docs/contributor/howdoi_pages.md`, how to write a page, validated by two fresh agents.
- Working notes in `dev/howdoi/` (they stay live): `LIBRARY_FINDINGS.md` (about 125 library behaviours found while
  writing, 20 of them promoted by Nick to fixes after Part 1: 16 silent wrong answers and 4 of high priority),
  `PAGE_IDEAS.md`, `FEATURE_IDEAS.md`, `IDEA_traced_masks_for_part2.md`, the `wiring/` plan, held drafts.

**How it went.** Commits `f3192798` (first four pages, guard, contributor page), `339aeb06` (wave 1), `73df8bf9`
(wave 2), `de7142dd` (wave 3), `fab5cce3` (a consistency pass), each page by a writer and critic pair and signed off
by Nick per wave. The turning point was that writing the "checking" page found two silent wrong answers in the released
uniform layer, which led Nick to move silent wrong answers ahead of the matcher arc. Merged into `graded-messages` as
`8530f679` (2026-12-05 23:13). The pages carry `orphan` marks and are not yet in the navigation or CI; they were last
checked before K7 and the 2026-12-05 pieces landed. Open work (wiring, the promoted findings, page ideas) is in
`08_ROADMAP.md`. Survey: `dev/archive/consolidation_2026-12-05/survey/24_howdoi_docs.md`.

### The matcher plan (2026-12-03)

A one-day planning session, separate from the K arc and read-only on the library, planned a **matcher**: one function,
`match_shapes`, that checks a call's arguments against shape patterns written in the library's signature-comment
language (such as `len=d, elm_shape=C+(ri,ni,r(i+1))`) and returns what it solved (`d`, `C`, the sizes), so that
function bodies stop re-deriving them. Nick's rulings widened the scope to every public backend function ("this
checker obviates the main reasons against backend checking") and asked that his words "checker" and "validator" be read
as "matcher".

**What exists, and where** (all in `dev/validator/`, which stays live): `PLAN.md` (revision 2), `DECISIONS.md`
(Nick's 18 rulings in five rounds, with his words), `FOR_THE_REFACTOR.md` (what the rulings ask of this refactor),
`prototype/shapespec.py` (a working prototype, about 565 lines; of 56 recorded backend mistakes it refused 50 with a
message naming the argument), lint and duality-lint prototypes, ten survey reports, and their data (stale, to be
regenerated on resuming).

**Effects on this refactor.** Two rulings reached the K arc: the seed route for the transposes' argument `c` became a
slice of its own between K7 and P17 (decisions 144, 145), and the `typ.Any` audit moved to the start of the matcher arc
(decision 146). Nothing of the matcher is built. Commit `89df9995` on `validator-plan`, merged into `graded-messages`
as `2200e159` (2026-12-05 23:13). The arc's work is in `08_ROADMAP.md`. Survey:
`dev/archive/consolidation_2026-12-05/survey/25_validator_matcher.md`.

---

## The git cleanup of 2026-12-05

After the session closed, between 23:13 and 23:14:

- The two side-arc branches were merged into `graded-messages`: `validator-plan` as `2200e159` and `howdoi-docs` as
  `8530f679`. Neither touches `t3toolbox/` or `tests/`. Their local branches were deleted; `origin/validator-plan` and
  `origin/howdoi-docs` remain.
- The fifteen side branches of finished pieces were each given an annotated tag `archive/<name>` and the local
  branches deleted:
  `p16-wip`, `m2-wip`, `k1-wip`, `k3-wip`, `k4-wip`, `k5-wip`, `k6-wip`, `k7-wip`, `corewise-mask`, `allclose-fix`,
  `carried-frame`, `padding-gaps`, `randn-padding`, `randn-keyword`, `padding-ab`. Each was already squashed into one
  commit on `graded-messages`; the tags keep the per-part commits (for example K5's `31bd509d`, `8f420e40`,
  `b2de5de3`) reachable. `p16-wip` and `m2-wip` had never been pushed, so before the tags their part commits existed
  only as unreachable objects; the tags (`572de7b1`, `35a5421a`) now keep them. There never was a `k0-wip` or `k2-wip`:
  K0 and K2 were built on `graded-messages` directly.
- Nothing was pushed. The tags exist only locally, and thirteen of the side branches (all but `p16-wip` and `m2-wip`)
  are still on `origin`. Pushing the tags and deleting the remote side branches is left to the maintainer.
- Still present and unrelated to the refactor: the local and remote `optimization-layer-value-typed` and
  `origin/review-2026-08-22`.

---

## What this stretch of work did not finish

Each kind of item is listed where it lives; none is repeated here.

- The two slices Nick placed next, before P17 (the `from_t3` slice and the seed route for `c`):
  `07_REMAINING_PART1.md`.
- What the K slices left for P17 (deleting the translation and its old-form tests, `chunk_size`, `sum_over_probes`,
  the root `README.md` call form): `07_REMAINING_PART1.md`.
- What they left for P19, the documentation slice: CHANGELOG and upgrade-note lines for every released behaviour
  changed above, pages that describe old forms, the testing page's plain padding rule, the engine's contradictory
  docstrings on `'w'`, `docs/api_reference.rst`: `07_REMAINING_PART1.md`.
- Items carried from one K slice to a later one whose closing was never reported: `07_REMAINING_PART1.md` (its
  checklist).
- The `typ.Any` audit and the matcher arc: `08_ROADMAP.md`.
- The fixes promoted from the "How do I ...?" findings, the pages' wiring into the docs and CI, and the unfixed rows of
  the library survey: `08_ROADMAP.md`.
- Part 2 and backlog items met here (traced masks, the `vmap` repair of the older pytree classes, `nan`/`inf` in core
  padding, an audit of the rest of the uniform library): `08_ROADMAP.md`.
- The masking-mechanism question, and decisions made here by the orchestrator or an agent that read like the
  maintainer's call (the exception rule, the same-frame guard's new structural refusals, the `aligned_padded_frame`
  protocol change, refusals of inputs that used to run): `09_DECISIONS.md`.
- Pushing the archive tags and deleting the remote side branches: left to the maintainer (see the git cleanup above).
