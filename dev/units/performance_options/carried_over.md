# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## Part 2 (performance): the only inventory, whole

_From `dev/refactor/08_ROADMAP.md`, lines 563 to 871; now at `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`._

**Note, 2026-12-20:** Shared by the units contractions (U5), benchmark (U6), engine_boundaries (U9) and this one. Known stale: the consumer acceptance list (old `newton_cg(padded_from=)`), "the plan lives on `LocalModel`" (the fitting unit moves it), the order "after the matcher arc".

##### 4. Part 2: performance

###### Purpose

Part 1 carries out every computation the way the old library did, through one engine, and claims nothing about speed.
Part 2 is "how it is carried out": the maintainer's original aim for the whole refactor was **a framework that gives
users control over performance options**, "such as what to recompute, which they tune for their own problems" (stated
more than once, `dev/archive/graded_messages_2026-12-05/README.md`, list of his requirements). As relayed for this
consolidation, the intent is: hooks that let a user control performance choices in the sampling layer at a fine grain;
good defaults; simple policies (for example least memory, or least flops); and automated or adaptive tuning by timing.
Behind it sit his standing requirements: no loss of performance against the hand-written kernels, "including memory at
large sample counts"; and no decisions from small-scale tests, because the target is "far larger problems, sharded
across large numbers of GPUs". Straight after the refactor he intends to profile T3Polynomial (the main downstream
consumer) and tune the new options, so every option must be usable without rewriting the optimizers (Nick,
2026-11-14, firm; ground rule 0.4 of the target decisions).

> **No sample chunking exists on the branch.** `estimate_chunk_size`, `max_chunk_size_within`, `_wchunked_sum` and
> `docs/chunking.md` are gone; `chunk_size` survives only in the translation of the 2026.5.0 call form, which accepts
> and drops it and is deleted in P17. The memory control 2026.5.0 had for large sample counts (chunked
> probe-derivative transposes and two-hole assemblies on the uniform jax path, with the default `chunk_size='auto'`)
> has **no replacement until Part 2 builds it**. T3Polynomial's uniform fits did chunk under that default; a large
> jetted uniform fit now uses more memory. This was accepted knowingly when the parts were split (target decisions,
> "The two parts", "The cost").

###### What is already decided

- **The split** (Nick, 2026-11-16, 16:35-16:45, "Ok, let's do it"; the test for an item is his line from row 2.9: a
  performance option "changes how the computation is carried out and never what is computed"). Part 2 adds to Part 1's
  interface and does not change it: the plan arrives as optional arguments and fields. By row 9.3 the result does not
  depend on the plan, so Part 1 is the reference every Part 2 option is tested against.
- **No executor; chunking is a scan inside the compiled program** (Nick, 2026-11-14, firm, "LOCKED IN";
  `REVIEW_DECISIONS.md` entries 1, 2): the loop over chunks is a scan over a sample-stack axis; the user pads and
  reshapes, so chunk sizes are array shapes and compile keys are structural; scanned axes are named by a tuple of axis
  indices, not a count ("a user of this feature can handle the generality, and this kind of generality tends to pay
  off later"). A host loop remains only for numpy and streamed data. One mechanism serves outer chunking, inner
  chunking and holding: an ordered tuple of levels (Nick agreed, "LOCKED IN").
- **The plan's form** (rows 7.1, 7.4, 7.8 of the target decisions; standing as decided for Part 2): a plan is an
  ordered tuple of scans over sample axes, each with a `hold` (variable names to keep), plus a top-level `hold` and the
  `over_orders` setting; chunk sizes are array shapes with pad-and-reshape helpers; `chunk_size` has left the kind
  (done). The post-review names were `SamplePlan(hold, scans, scan_sites, vectorize_sites)` and `SampleScan(axes,
  hold)`; nothing of it is built.
- **The form over the orders** (row 2.9; Nick, firm, 2026-11-15 19:32): "two options, controllable by the user through
  the Plan abstraction ... The scan is the default." Part 1 sets it by layout (scan on uniform, loop on ragged).
- **Trial points** (row 4.3): three policies, (a) raw cores, (b) a frame per trial with its plain variables held, the
  decided default, (c) a frame per trial with the gradient. Part 1 builds (a) only. Default (b) rests on an unmeasured
  estimate that an adjoint pass costs about a forward pass.
- **Padded entries samples**: a 0/1 mask, accepted "for now" with his reservation on record ("gives me pause"; revisit
  if "an index value that gathers a zero column" turns up). Tentative.
- **The contraction order inside one step** was deferred to Part 2 by Nick (2026-11-17, 01:51): "clearly marked so we
  don't forget".
- **The benchmark** moved out of Part 1 into Part 2 (Nick, the answers to O-1 and O-2 of the plan review). The old
  kernels were then deleted in K0 (2026-11-25) without the planned performance gate.
- **Order 0 as the one-coefficient case of the jet functions** was conditional (Nick, 2026-11-15): "If we can make
  this work without sacrificing performance for order-0, then we should do it." Never measured.
- **His criterion for the measured slowdown** (2026-11-21, paraphrased in the target decisions, not quoted): overhead
  on microbenchmarks is acceptable; a limit at scale is not.
- **Where the plan lives** was put on `LocalModel` (2026-11-14, entry 3) against his own stated view that the plan "is
  a solver parameter, not part of the local model", because threading it through about 25 optimizer functions was "too
  much"; reopened as row 7.3. A conflict to settle when Part 2 is planned (`09_DECISIONS.md`).
- **Held for "one sitting on performance hooks and defaults"** with him: rows 5.3, 5.5, 7.2, 7.3, 7.5, 7.6, 7.7 (4a).
  He wants the sizing names taken up "in the broader context of performance optimization hooks and defaults".
- **Pre-review ideas, not decisions** (`EXECUTION_PLANS.md`, 2026-11-14, partly superseded): an immutable plan made
  once and executed, "on the FFTW model", with policies as plain functions from a problem to a plan, so users can write
  their own: `current` (reproduce today's choices; the default), `balance` (scratch comparable to what is resident),
  `fill(fraction)` (size to a fraction of a measured memory budget, spending memory in a stated priority order), and
  `measure` (time a few candidates on one small block; opt-in). "Fill the available memory" is not his preferred sizing
  rule; he leans (not a decision) towards a larger outer chunk before more caching. Record the chosen plan with each
  run, so a performance result can be reproduced.

###### Inputs

- The target decisions: "The two parts", "Carried to Part 2 from the implementation of Part 1", "What remains, in
  groups" (groups D and E) and rows 2.9, 4.3, 5.3, 5.5, 7.1 to 7.8, 8.3.
- `dev/archive/graded_messages_2026-12-05/EXECUTION_PLANS.md` (constraints, keep-against-chunk reasoning, small-scale
  timings with their limits), `EVALUATOR.md` (reuse identities, the fusion, the parked idea), `DESIGN_AFTER_REVIEW.md`
  §5, `REVIEW_DECISIONS.md` entries 1 to 5, 9, 76 to 80, 85, 94 to 96, 101, 111.
- **The benchmark scripts** `dev/archive/graded_messages_2026-12-05/implementation/bench/` (`bench_apply_jets.py`,
  `bench_probe_jets.py`, `bench_order3*.py`, measured 2026-11-21) **need the old kernels, which K0 deleted**; they run
  only against a 2026.5.0 checkout (tag `v2026.5.0`). The two `p16_part*_side_by_side.py` scripts need the pre-P16
  library (`git archive 0acf7868 t3toolbox`). The folder's README still says the kernels go "in P20".
- Timing prototypes in `dev/archive/graded_messages_2026-12-05/scripts/` (`eta_axes.py`, `sweep_blocks.py`,
  `gn_fusion_check.py`, `order_numpy.py`) and `scripts/review/` (`levels_jax_check.py`, `contraction_order_check.py`,
  `pad_reshape_check.py`, `order_scan_check.py`): all run against `v2026.5.0` only.
- `dev/sharded_fitting_plan.md` (a postponed design, written for code since replaced).
- `dev/uniform_cpu_cost_attribution_2026-08-26.md` (measured on deleted code; the lessons stand).
- `dev/archive/bench_uniform_vs_ragged_2026-07-11_broken_on_branch.py`: broken on the branch (calls removed functions); a new benchmark is needed anyway.
- P18's dry port of T3Polynomial (`07_REMAINING_PART1.md`): what lets T3Polynomial's own benchmark run on the branch.
- `dev/howdoi/IDEA_traced_masks_for_part2.md` and `dev/howdoi/reviews/jit_recompile_scout.md` (4e).
- `IDEA_open_leg_leaves_for_part2.md`, beside this file (added 2026-12-14, from the redesign of frames, tangents and
  geometries): how the engine's input leaves meet an open boundary leg, whether an open leg should be extra sample
  axes (every sweep times `r0 · rd`) or a leg letter in each step's contraction, and the other costs that redesign
  accepted without measuring. The maintainer, 2026-12-14: not to be settled by a small timing on a CPU.
- Vectorization over sites as an option for the user (item 1 below, row 5.3): the maintainer expects Part 2 to offer
  it (2026-12-11), so today's sequential scan over sites is temporary, and engine drivers are better kept regular per
  term meanwhile.
- `dev/archive/OPEN_QUESTION_masking_mechanism_2026-12-06_resolved.md` (bears on 4c item 9 and 4e).

###### The items

####### 4a. Rows held open for "one sitting on performance hooks and defaults"

Sources: survey 03 §5 A; survey 05, items 1 to 6; survey 04, items 3 to 6; survey 06 §5 E.

1. **Sites scanned or vectorized** (row 5.3). Per variable, map one site at a time or all sites at once on the
   uniform layout; the default; which variables admit which. Part 1 maps one site at a time through `xmap` (O-19,
   "must be revisited in Part 2"), so plain uniform map steps are slower than 2026.5.0, whose plain kernels did all
   sites at once; vectorizing the jetted maps would make their intermediates `d` times larger. All-sites code would be
   uniform code of its own with the `d` axis, not a site group (Nick, 2026-11-17: there is no site group).
2. **The contraction order inside a term** (row 5.5). Granularity (per term function or per use; Nick "unclear"); the
   plan field's form (a tuple of operand-position pairs; `contract` has no path argument and numpy and jax spell paths
   differently); helpers to choose an order: a bound on the intermediates' memory, or measured test contractions tied
   to the `measure` policy (he does not trust flop counts: "flops often don't reflect real world performance",
   `REVIEW_DECISIONS.md` entry 79), which "need a design phase. We can do several"; and Claude's unconfirmed reading
   of what an order means when the operands are jets (the operand paired with the core first is taken coefficient by
   coefficient).
3. **The defaults** (row 7.2): the default plan; what a model holds between calls (Part 1 holds the plain sweep
   variables and the residual; a lean default of "the frame sweep, plus `r` only in exact mode" was chosen late on
   2026-11-14 and flagged as a behaviour change); which phases are compiled by default; which minibatch draws ship.
   Evidence: holding residual-dependent state costs about +60% of the resident jet sweep for 10 to 15% of the two-hole
   cost, and the `nu` re-sweep is 1 to 3% (review 2, F15).
4. **Where the plan lives** (row 7.3): the model, a solver parameter, or a field of the least-squares oracle; and how
   it reaches the jitted CG, whose Hessian product takes one argument (review 2, F3).
5. **Inert padded samples for entries** (row 7.5): the 0/1 mask, with his reservation; the readout form "has not been
   rerun". Entries has been order 0 only since 2026-11-17.
6. **Automatic sizing** (row 7.6): confirming a size by compiling costs about four compiles per Newton solve, which
   T3Polynomial already avoids, so it "should be opt-in and reusable across levels. Not designed"; sizing the outer
   chunk is untried; the names of the sizing and pad-and-reshape helpers (`estimate_chunk_size`,
   `max_chunk_size_within`, `chunk`, `unchunk` were the candidates); the `measure` policy; quantize policy-produced
   sizes so compile keys stay few (review 2, F6).
7. **Sharding and device placement** (row 7.7). `dev/sharded_fitting_plan.md`: shard the sample stack `W` over devices
   with `shard_map`, a `psum` at the reductions over `W`, everything else per-sample or replicated, one all-reduce per
   matrix-vector product; tests on a fake CPU mesh. Three decisions open there (scope: `newton_cg` only?; API: a `mesh=`
   and `w_axis`?; plumbing: an `axis_name` threaded into the reductions?); a smaller first step is a sharded-transpose
   building block plus a docs recipe. Postponed by Nick (2026-07-16, "wants to think about the scope more"); written for
   `SamplingKind.sumsq/transpose`, now replaced by the engine and the oracle, so it needs re-deriving.

####### 4b. Decided rows whose options wait for Part 2

Sources: survey 03 §5 B; survey 05, items 8 to 11; survey 06 §5 E.

8. **The user's choice of `over_orders` through the plan** (row 2.9). Its name is undecided; on layouts where the
   scan is a Python loop, `'scan'` does more work than `'loop'` for nothing; nothing timed.
9. **Trial policies (b) and (c)** (row 4.3), an optimizer option; its name and values are open. Check the adjoint cost
   estimate before fixing (b) as the default.
10. **The plan itself and sample chunking** (rows 7.1, 7.4): an optional `plan=None` keyword on `sampling_variables`
    and wherever row 7.3 puts it; chunk sizes as array shapes of the batch; the pad-and-reshape helpers; the
    least-squares oracle's fixed hold list (`xi`, `mu`, `nu`, `eta`, `r`) becomes a field of the plan. **This restores
    the memory control lost in Part 1** (see the box above).
11. **Compiled phases** (row 8.3): which phases are compiled; several MC-SGD steps in one program (natural size
    `check_every`; a user's draw would need a host part and a traceable part; "wanted eventually, not in this arc");
    a whole Newton iteration as one program was "not proposed". Part 1's requirement: nothing may block these.

####### 4c. Carried to Part 2 from the implementation of Part 1 (target decisions, that section)

Sources: survey 03 §5 C; survey 07, items 1 to 6; survey 09, item 8; survey 10, items 15, 16; survey 02, items
42 to 45; survey 16, items 19 to 21; survey 21, items 13, 14; survey 17, item 32; survey 11, item 9; survey 12, item 20.

12. **The contraction order inside one step of `jet_contract` on numpy.** A product step is one three-operand
    `contract` call; numpy's forced `_pairwise_path` breaks a three-way tie towards the first pair and contracts the
    carried jet (all its slots) with the core first, the expensive order, at every step: 16 of 20 product cases at
    orders 2 and above, 20 of 20 at order 1. Representative step (`W = 2000`, TT ranks 24, Tucker rank 12, order 4):
    7.2e7 against 2.0e7 flops. Measured 2026-11-21 (numpy, laptop): the engine is 2 to 6 times slower than the old
    kernels at scale; with only this order fixed it is 2 to 3 times faster on every operation measured; numpy's
    `optimize='greedy'` made it 5 to 8 times worse; jax not measured. jax's default already picks the cheap order on
    full-slot steps. **Markers:** `PART 2 (row 5.5)` comments in `backend/contractions.py` (lines 490, 906) and the
    expected-failure test `TestOrderInsideAStep.test_on_numpy_no_product_step_pairs_the_carried_jet_with_the_core_first`
    (`tests/test_jet_contract.py` line 1038, the "1 xfailed" of every run). The day the order is fixed that test passes
    unexpectedly and the run fails: remove the decorator and the notes, and update the pinned counts of
    `test_on_numpy_what_a_product_step_pairs_first_today`. The fix is internal to `jet_contract` (or `contract`'s path
    choice) or the per-term order of item 2; `over_orders` is not the handle.
13. **Map-type operations on the uniform layout one site at a time** (= item 1).
14. **The benchmark against the released 2026.5.0**, on CPU and on a GPU pod, including the order-0 condition. It also
    stands in for the deleted bridge tests as a cross-check of the dense reference's conventions (K0 design note). It
    needs a 2026.5.0 checkout (see Inputs) and T3Polynomial running on the branch (P18). Known so far: Part 1 is slower
    on small problems (`examples/fit_hilbert_from_apply_derivatives.py` went from 5.8 s to about 11 s: per-call
    overhead plus item 12; whether users are told is not recorded); the cost of `Kp` (the curvature part of the exact
    Hessian product) against the old two-hole kernel was never measured ("the benchmark is Part 2's").
15. **A scan over several jet axes**: with two or more jet variables `jet_contract` loops over the partners'
    multi-indices under both `over_orders` settings, so the compiled program grows with the box. Faster algorithms
    (order of multi-indices, a scan over more than one jet axis, transforms) live inside `jet_contract`. Marker:
    `PART 2 (row 5.4, jets in several variables)` in `backend/contractions.py` (lines 485, 899). Not verified: whether a
    nested scan over several jet axes fits the scan-body rules.
16. **The zero slots of an input affine in several variables**: `affine_jet(ww, p_1, ..., p_m)` fills a box of `2^m`
    slots holding `m + 1` nonzero coefficients, and Part 1 visits every slot. A sparse form, if it matters.
17. **Data measured to a total degree**: Part 1 stores it in the box with weight zero on unmeasured slots. A cheaper
    storage, if wanted.
18. **The contraction order of a many-operand einsum**: `jnp.einsum`'s default `optimize` differs between jax
    versions (`'auto'` on 0.10, `'optimal'` on 0.4.30, exhaustive and exponential); the dense reference contracts a
    whole network in one einsum, which hung CI's floor leg, so `sampling_definitions._einsum` passes
    `optimize='greedy'` (line 455). Open: how such an order is chosen, and whether the house rule "no `optimize` on
    jax" needs a caveat in `CLAUDE.md`. Marker: that function's docstring.
19. **Hard typing inside the engine** (Nick, 2026-11-22): a group letter (`Q`) for dual jets in `jet_contract`'s
    grammar beside the jet group `P`; products of `P` give `P`, a `Q` operand makes the product `Q`, a readout needs
    exactly one `Q`, two are an error; checked once per cached string. And types on the declared graph (each variable
    and step typed, checked at import). Meant to take the matcher arc's declaration language and arrow table (§2b
    item 10). The target decisions still write the jet group as `J` (renamed `P` in M0).
20. **The option to skip the engine's entry masking** (the packing plan, §10; "it may become part of the Plan object.
    Not certain, let's deal with it when we get there"). **Its stated premise is now false**: the packing plan argued
    it was safe because outputs are "canonical everywhere", but since decision 191 a carried frame keeps the caller's
    padding (tangents from `project`, `project_oblique`, `transport`, `+`, `randn`, `local_model(frame=)`,
    `newton_cg(start_frame=)`, and a batch's `take`), and since 2026-12-06 nothing is promised about any output's
    padding. It needs its own precondition. Related cost: the engine re-selects a frame held fixed
    through a CG loop on every call (junk-rule survey, "Not covered").

####### 4d. Further Part 2 items from the notes

21. **Algebraic fusion of the Gauss-Newton product for probes.** With an orthogonal frame and a gauged tangent,
    `xi_tilde` seeded by `Jp` equals the frame's `eta_D_dot`, and the Tucker term reduces to two `n x n` Gram matrices
    with no intermediate of ambient size (5e-16; `EVALUATOR.md` "Two kinds of fusion"; `scripts/gn_fusion_check.py`).
    Needs a composed product hook; unchecked with weights, jets or a tangent stack; does not apply to the corewise
    frame. **Proved in the first design and mentioned in no later plan**: possibly lost (survey 04, item 7).
22. **Cheaper alternative rules in the variable graph** (`EVALUATOR.md`, "Open questions"): `nu` through `L` as the
    bond gauge matrix applied to `nu`; for apply and entries, `nu_tilde` as the residual times the held plain `nu` (a
    multiplication in place of a sweep). Should the engine choose between rules, resolved before the walk? (Survey 04,
    item 8.)
23. **Route selection by what is held** (e.g. use a held `eta_D` instead of recomputing `eta` on the centers route):
    deliberately not built in P5 (survey 10, item 17).
24. **Exact mode on a manifold frame recomputes `nu_L` and its tilde at every `Kp` query** (not on Part 1's hold
    list); at parity with 2026.5.0's two-hole re-sweeps (survey 12, item 21).
25. **Costs accepted in P16**: the floor value `f_resolution` is queried per trust-region rejection (O(data); 2026.5.0
    cached it once per run); the display's slow path costs one forward per row on another batch; a `start_frame`
    without centers costs one extra compile under `use_jit` and, for probe, recomputes `nu`, `eta` in every Hessian
    product; the alignment loop recomputes the forward at each pass. (Survey 12, item 22.)
26. **Entries' scatter on numpy** (`np.add.at`, `backend/sampling_steps.py` line 832) is slow; swap in `np.bincount`
    per column, or a sort and `add.reduceat`, behind the step (survey 11, item 10).
27. **The same-frame guard masks both frames even when `p.frame is frame`** (0.07 to 0.15 ms per call), recorded and
    not taken; `utv_corewise_inner` on the CG path (0.53 against 0.64 ms eager), informational. (Survey 21, items 15,
    16.)
28. **Compilation per `(want, held)` pair under jit**, and **memoized scan bodies keyed on a hashable structural
    specification** (else eager jax recompiles every call): status unknown. (Survey 04, items 9, 13.)
29. **Bond arrays of length `d+1`**: per-site maps read `mu[:-1]` and `nu[1:]`, which are copies on jax; storage as
    `d+1` arrays or `d` plus a terminal behind a view: cost unknown (survey 04, item 12).
30. **A readout holds all order slots of its pair at once** (one `contract` along the order axis); which jet carries,
    and which two form a readout's pair, is a free and untested choice (a per-term choice belongs to item 2); strings
    with more than three full jets loop beyond the first (none exist in Part 1). The maintainer was to be told of
    the three-full-jets readout choice before P6; no record that he was. (Survey 09, items 9 to 11, 13, 14.)
31. **The open questions of `EXECUTION_PLANS.md`**: the priority for spending memory; whether a timed `measure`
    policy is wanted at all (it makes the plan machine-dependent); which executors first and how streamed data enter;
    reduction order and accumulator precision over very many chunks; padding the last chunk so one trace serves any
    count; several sweeps in one scan; float precision; held variables kept in host memory and fed a chunk at a time;
    measurements on target hardware (`eta_axes.py`, `sweep_blocks.py` "need a GPU run before any default beyond
    `current` is chosen"). (Survey 04, item 10.)
32. **Untested in the level experiments** (2026-11-14): real GPUs; eager jax (needs a stable scan body with operands
    on the carry); whether XLA copies on reshape; compile time of nested scans; the exact Hessian and apply under
    levels; held variables per level on the uniform layout. (Survey 05, item 3; survey 04, item 24.)
33. **Not assessed for speed**: order 0 against the old plain kernels where it matters; the tilde-dot grade, the uniform
    layout, `K`/`C` stacks, several sample axes, apply and entries at higher order; "whether one contraction per term
    is itself the best plain program". (Survey 05, item 13.)
34. **Tests the plan design called for**: plan invariance (including a sample count not divisible by the chunk); no
    reference cycles after a call; peak memory within budget for every call a sizing function claims to serve; memory
    affine in the chunk size; plan validation at construction. (Survey 04, item 11.)
35. **Lessons from 2026.5.0's chunking** for when it returns: on current XLA a remainder chunk is allocated on top of
    the full one (`max_chunk_size_within` overshot about twice; `_wchunked_sum` doubled the peak). (Survey 26, O-20;
    survey 04, item 34.)
36. **Lessons from the uniform CPU cost attribution** (2026-08-26): padding every TT bond to the uniform maximum costs a
    factor `r` on the boundary modes, whose true rank is 1 (predicted 11.1x, measured 10.1x); batching over `d` on CPU
    turns many small BLAS-friendly einsums into fewer, much dearer batched ones; a memory estimate that compiles XLA
    cost about 0.8 s per call on the numpy path, at every continuation level; time only on a quiet machine (contention
    once inflated a gap 15x). (Survey 26, O-44, O-48.)
37. **A consumer acceptance list** (2026-11-14, "draft, not yet agreed in detail"): a `plan=` keyword on the frontend
    `newton_cg` reaching the local model; chunking of the sample, the data and the validation pair from that call; all
    three backends with jit, a sharing geometry, `padded_from`, the exact Hessian and the verbose display. Re-derive
    against the new signature `newton_cg(geometry, oracle, batch, x0, ...)`. (Survey 04, item 44.)
38. **An operator data metric** (within-mode mass matrices or quadrature weights for probe, correlated slots, a
    nonlinear loss's Hessian): "Part 2 at the earliest" (data-metric audit, R-2); only the `Y`-typed argument leaves
    room for it. **Placement uncertain** (a feature more than performance; see also §5c). (Survey 13 §5 B, item 5.)
39. **The `jnp.einsum` / jit test-time costs** that grew with the engine (`test_dispatch.py`'s `jet_contract` jit test
    about 53 to 60 s): listed in §5f; Part 2's test-time work could take them.

####### 4e. Traced masks: no recompile when uniform ranks change

Nick's idea (2026-12-04, `dev/howdoi/IDEA_traced_masks_for_part2.md`: "a note, not a plan: nothing here is designed or
decided"); he wants it **raised when Part 2 is planned**.

- **The situation.** A jitted function of a uniform object recompiles whenever the ranks change, even at fixed padded
  sizes `N`, `n`, `r`: the masks are host numpy arrays, static structure hashed by value into the compile key, and a
  traced mask is refused (`require_concrete_masks`). New values never recompile; new ranks always do. Padding buys
  shared layouts (stacking, `+`, batching), not fewer compiles (`jit_recompile_scout.md`, with trace counts under both
  supported jax versions).
- **The idea.** Grow the padded size rarely and in big steps (20, 40, 60, ...) while ranks grow often and in small
  steps, with no recompile between big steps: masks become traced data, at least somewhere.
- **His scope thoughts.** Find a clean way that does not re-architect the uniform layer; if one exists, Part 2 is the
  time. It could be limited to what fitting needs. The backend sampling functions look easy (they mask only on input
  and output), so Newton-CG's inner CG loop could be jitted on traced masks and not recompile on a rank change.
  Retraction and orthogonalization are less clear.
- **What exists.** `backend/linalg.py::pad_safe_svd` accepts traced masks; `tests/test_dispatch.py::test_jit_pad_safe_svd`
  shows one compile for every mask pattern. Every caller passes host masks today. The packing plan noted that masking
  by `where` "would work with traced masks". The current plans keep "a rank change recompiles, as today" on purpose.
- **When to grow the padded size.** Nick: a fixed schedule is the wrong shape; compile cost is roughly constant while
  operation cost grows with rank, so recompile more often at high ranks (e.g. 20, 30, 35, 37, 39, 40, 41, ...),
  eventually at every change; look at ski rental, measure compile and operation times, decide adaptively. Claude's
  first analysis (unchecked): offline this is lot sizing (Wagner-Whitin); a continuous approximation gives a
  square-root rule for the step; an online rule keeps time wasted on padding about equal to time spent compiling
  (2-competitive). Caveats: the cost may be flat on GPU at small sizes; a persistent compile cache favours a fixed
  lattice of sizes; memory caps; three padded sizes. Prefer a user-settable schedule with a model-based default over a
  hidden controller.
- **Bears on it:** how masks are applied (a selection does not need host masks): item 56b, and the measurements in
  `dev/archive/OPEN_QUESTION_masking_mechanism_2026-12-06_resolved.md`.
- **If done, update** `docs/howdoi/numpy_jax.md` ("What recompiles", "Uniform objects under jit", whose printed trace
  counts will fail the guard) and sentences in `ragged_uniform.md`, `ranks.md`, `rounding.md`.

###### What it waits on

The matcher arc (ruling 3 puts it first). P18's dry port, so T3Polynomial runs on the branch. A 2026.5.0 checkout for
the comparison, and a GPU pod. How masks are applied (item 56b), for item 20 and traced masks. The sitting with Nick on
performance hooks and defaults, for 4a. The conflict over where the plan lives (`09_DECISIONS.md`).


---

## Question A15: the Part 2 design decisions

_From `dev/refactor/09_DECISIONS.md`, lines 438 to 459; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A15. The Part 2 design decisions

Part 2 changes how things are computed, not a number. `08_ROADMAP.md` describes it as work; the questions below are
yours to settle in its design sitting. Until answered, Part 1's behaviour stays.

| # | Question | What is known | Source |
|---|---|---|---|
| 1 | On the uniform layout, run the per-site steps one site at a time or all sites at once, and which is the default? | Part 1 does one at a time (your "Let's do the xmap style one (less memory) temporarily. This must be revisited in Part 2.") | TD 5.3, O-19 |
| 2 | The contraction order inside one term: per term function or per use (you: "unclear"); the form of the plan's field; helper functions ("need a design phase") | The engine measured 2 to 6 times slower than the old kernels at scale, because numpy's pairwise path contracts the carried jet with the core first; with that fixed, 2 to 3 times faster. Your criterion (paraphrased): overhead on small problems acceptable, a limit at scale not. An expected-failure test marks it | TD 5.5; LOG 43-48 |
| 3 | Defaults: the default plan, what a model holds between calls, which phases are compiled, which minibatch draws ship | | TD 7.2 |
| 4 | Where the plan lives: the local model, a solver parameter, or the oracle | RD 3 put it in `LocalModel` against your own reservation that the plan "is conceptually a solver parameter"; reopened | TD 7.3; RD 3 |
| 5 | Padded samples for the entries kind | A 0/1 mask accepted with your reservation ("gives me pause"); revisit if an index value that gathers a zero column turns up | TD 7.5; RD 2 |
| 6 | Automatic sizing of chunks, the names of the sizing helpers, a "measure" policy | Sizing by compiling costs compiles T3Polynomial avoids | TD 7.6 |
| 7 | Sharding and device placement; sharded fitting: `newton_cg` only? a `mesh=` argument? an `axis_name` threaded into the two reductions over samples? | The three leanings in `dev/sharded_fitting_plan.md` are Claude's, written for deleted code | TD 7.7; survey 26 O-26 |
| 8 | Trial-point policies: you decided three options with default (b) (retract and orthogonalize at every trial, value through the centers); Part 1 runs (a). Name and values of the option | Default (b) rests on an unmeasured estimate that an adjoint pass costs about a forward pass | TD 4.3; RD 66 |
| 9 | The name of the setting that chooses scan or loop for products of full jets (`over_orders` in Part 1) | | TD 2.9 |
| 10 | Your condition on order 0: "Do it only if order 0 loses no performance" | Never measured at scale; at example size the engine is about 2 times slower (overhead). The benchmark against 2026.5.0 owes it | TD 2.7 |
| 11 | The engine option to skip its input masking: its name, and whether it is part of a Plan object | You: "Not certain, let's deal with it when we get there." | PN 2; INV §10.9 O1 |
| 12 | Several MC-SGD steps in one compiled program | "Wanted eventually, not in this arc"; nothing may block it | TD 8.3; RD 85 |
| 13 | Traced masks, so that ranks can change without recompiling | Your idea, "Look for a clean way that does not re-architect"; tied to A14 | `dev/howdoi/IDEA_traced_masks_for_part2.md` |
| 14 | Whether the house rule "no `optimize` argument to `einsum` on jax" needs a caveat | The dense reference passes `optimize='greedy'` on jax (the floor's jax hangs otherwise) | TD "Carried to Part 2" item 7 |

---

## Sharded fitting: the goal and the three scope questions (2026-07-17)

_From `dev/sharded_fitting_plan.md`, lines 1 to 64; now at `dev/archive/sharded_fitting_plan_2026-07-17_stale.md`._

**Note, 2026-12-20:** Its design was written for `SamplingKind` and code that no longer exists; the goal and the questions are live.

#### Sharded fitting (postponed slice "D") — design notes

_Postponed 2026-07-16 by Nick (wants to think about the scope more). This captures the design points
raised so the thread can be resumed cold. Follow-on to the `chunk_size` work (slices A/B/C, shipped);
the estimator already takes `n_shards` and `docs/chunking.md` ships the manual `shard_map` recipe._

##### The goal

Let a fitting user with a very large minibatch `|W|` (too big for one device even chunked) shard `W`
across devices and get a correct, per-device-chunked Gauss-Newton solve — by establishing a `shard_map`
boundary + `psum` inside the optimizer, so the user passes a `mesh` and it "just works".

##### The key finding (grounds everything)

The Newton step's **only** W-reductions are two `SamplingKind` ops:
- **`kind.sumsq`** — the objective `½‖ω⊙r‖²` and the Gauss-Newton quadratic `‖𝒥Πp‖²`.
- **`kind.transpose`** — the gradient `Π𝒥ᵀr` and the GN matvec `Π𝒥ᵀ𝒥Πp`.

Everything else is either a **per-probe map** (`kind.forward`, `kind.point_forward` — output carries `W`,
no cross-probe mixing) or **replicated** state (`x_cores`, the frame `(U,O,P,Q)`, the CG carry, the line
search). So the whole step data-parallelizes cleanly: shard `W`, run the step per device, `psum` those
two reductions → every device computes the identical replicated update. (`LocalModel` in
`backend/optimizers.py` is where `sumsq`/`transpose` are called: `misfit`, `gradient`, `gn_quadratic`,
`hvp`.)

##### The boundary

Wrap the per-step kernel (what `_maybe_jit` currently jits in `backend/optimizers.py`) in `shard_map`
over the W mesh axis:
- **`in_specs`**: `sample` / `data` / `residual` → `W`-sharded; `frame` / `x_cores` / CG-carry → replicated.
- **`out_specs`**: replicated (the update).
- **`psum`** at the two reduction points: `sumsq` / `transpose` produce per-shard partials; a `psum`
  over the mesh axis finishes them. With those psummed, the CG `while_loop` + line search run *inside*
  `shard_map` (single-device code per shard) on identical reduced values → a consistent update. The
  per-probe `forward` runs on each device's local `W` shard. Cost: one all-reduce per matvec (the
  standard distributed-CG price). `chunk_size='auto'` inside `shard_map` reads the *local* W → per-shard
  chunking for free (this is exactly why the estimator is eager + takes `n_shards`).

##### Genuine decisions (unresolved — Nick to steer)

1. **Scope — `newton_cg` only, or all four optimizers?** `newton_cg` is the workhorse and the
   full-batch case where sharded `W` actually bites; `mc_sgd`/`adam` minibatches are usually small enough
   that single-device chunking suffices. _Leaning: `newton_cg` first._
2. **API — a `mesh=` (+ `w_axis='w'`) parameter** on the optimizer. When given, the step shards over that
   axis; absent → unchanged. _Leaning: this, over a global/context var (explicit; composes with `use_jit`)._
3. **The `psum` plumbing — thread an optional `axis_name` into `sumsq`/`transpose`** (the only two ops
   that must `psum`, and only when a mesh is active), scoped so non-sharded calls stay byte-identical.
   _Leaning: thread it (explicit) over a context var._

##### Effort / testing

Genuinely multi-file and design-sensitive (unlike A/B/C it changes the optimizer + `SamplingKind`
contract): a `shard_map` wrapper parallel to `_maybe_jit`, psum-aware `sumsq`/`transpose`, pytree
`in_specs`/`out_specs` derivation, and **2–4-device fake-CPU-mesh tests** (`XLA_FLAGS=
--xla_force_host_platform_device_count=N`) asserting the sharded fit matches the single-device fit and
that the HLO has no operand `all-gather` (only the `psum` all-reduces). The all-gather trap (dynamic
slice on a GSPMD-sharded axis) is why `shard_map`, not plain `jit` on sharded inputs, is the path — see
`docs/chunking.md` "Sharding over W".

##### Smaller first step (alternative to the full `mesh=`)

A tested standalone **sharded-transpose building block** (`shard_map` `tv_probe_derivatives_transpose` +
`psum`, on a fake mesh) + the end-to-end recipe in the docs, deferring the optimizer `mesh=` integration.
Lower risk, delivers the memory-critical piece, leaves the optimizer contract untouched.

---

## What Part 1 deliberately left out (as written for P19)

_From `dev/refactor/07_REMAINING_PART1.md`, lines 1195 to 1221; now at `dev/archive/refactor_notes_2026-12-20/07_REMAINING_PART1.md`._

##### 8. What is deliberately not in Part 1

- **The `typ.Any` audit.** Moved by the maintainer to the start of the matcher arc (2026-12-03, ruling 18, KAD 146(a)):
  it is a pass over the same signatures, and its survivors start that arc's list of exceptions. Part 1 closes with
  that debt open, by decision. The rule for a slice is unchanged: annotate what Python can express; each handover
  lists the `typ.Any` it leaves, with reasons. The per-slice lists are the audit's starting point (`08_ROADMAP.md`).
- **The grammar of the two signature-style pages** (`docs/contributor/signature_style.md`,
  `docs/reading_signatures.md`): the matcher arc's (V2). P19 fixes only what is stale (ruling 18). Likewise the backend
  checking texts (O-18 and `_check_stacks`' "removable check" label at `sampling_variables.py:1206`) wait for the
  matcher arc, which replaces those checks.
- **Performance** (Part 2): chunking, the plan object, the contraction order inside a `jet_contract` step (the suite's
  one expected failure), sites scanned at once on the uniform layout, fast algorithms for several jet variables, the
  benchmark against 2026.5.0 (which uses P18's dry port), traced masks, the option to skip the engine's input
  masking.
- **The how-do-I findings**: the silent wrong answers and high-priority items run after Part 1, before the matcher arc
  (Nick, 2026-12-04), except finding #82, which the `from_t3` slice closes. Writing the sampling and fitting how-do-I
  pages also comes after Part 1.
- **The backlog** (a possible Part 3, considered after Parts 1 and 2: re-gauging for corewise optimization, an
  accurate norm of a difference, the `vmap` repair on old jax, float32 end to end, a `sample_weight` factor, the
  upstream cleanups of the packing investigation) and the
  simplification pass: `08_ROADMAP.md`.
- **Questions for the maintainer** (audit decisions 3 and 4, the process questions, the fate of
  the old Claude doc, the side branches): `09_DECISIONS.md`.
- The draft PR #26 is not to be merged before Parts 1 and 2 are done (PLAN:2811).

