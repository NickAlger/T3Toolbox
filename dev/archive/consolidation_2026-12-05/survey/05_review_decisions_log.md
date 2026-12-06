# Survey 05: the review-decisions log (`dev/graded_messages/REVIEW_DECISIONS.md`)

Read in full (2,017 lines, entries 1 to 122). Cited as `RD` plus entry number ("RD 57"). The log is a record of
the design conversation, written by the orchestrator (Claude) as it went. Its companion `TARGET_DECISIONS.md`
(the numbered agenda the entries settle: "row 2.4", "row 8.3", ...) is covered by another survey; where an entry
only says "the details are in the note to row X", this report gives the decision as the log states it and points
there.

## 1. Inventory

| path | what it is | dates | status | disposition |
| --- | --- | --- | --- | --- |
| `dev/graded_messages/REVIEW_DECISIONS.md` (2,017 lines, 122 entries) | Time-ordered log of design decisions taken with the maintainer, from two reviews to the Part 1 plan | 2026-11-14 evening to 2026-11-17 16:26 (last commit `872e4cf9`, 2026-11-17; 90 commits touch it) | RECORD (closed: no entry after the pause of RD 122; later decisions are logged elsewhere, e.g. `implementation/M_ARC_DECISIONS.md`) | FOLD: its ground rules (section 3) and open items (section 5) go to the consolidated documents, its maintainer quotations to the history; then ARCHIVE |
| `dev/graded_messages/scripts/review/` (not assigned; cited throughout) | 23 prototype and check scripts, `run_review_checks.sh`, two expected-output files | 2026-11-14 to 11-17 | TOOL (prototypes; RD 50: "the prototype is just that", not the reference for code form) | ARCHIVE (other surveys may know whether the runner is still run; this log does not say after RD 90) |

The log's own header (lines 1 to 18) is stale: it calls itself "the running log of 2026-11-14", says to read
`DESIGN_AFTER_REVIEW.md` first, and says "the log ends with a pause (last entry)", meaning RD 11. It runs to RD 122.

## 2. What was done

Facts in order of time. No library code changed before RD 110.

- **2026-11-14, evening (RD 1 to 11).** The two reviews of the first proposal (`reviews/review_1_design.md`,
  findings D1 to D23; `reviews/review_2_library_fit.md`, F1 to F22) were answered one decision at a time:
  sample loop, blocking levels, where the plan lives, sites and orders, `chunk_size`, explicit arguments, the
  value route, names, triage of the other 32 findings, the consumer requirement. Experiments: `levels_sketch.py`,
  `levels_jax_check.py` (jax 0.12, 4 virtual CPU devices; scans not unrolled; `shard_map` with 0 all-gathers),
  `pad_reshape_check.py`, `unbundled_examples.py` (22 component functions, 59 terms, 7 literal strings, match to
  4e-16), `reuse_check.py`, `tilde_adjoint_check.py`, `kind_readout_check.py`, `jet_steps_check.py`. The
  maintainer paused at 22:19 (RD 11).
- **2026-11-15, 02:32 to 05:53 (RD 12 to 30).** The maintainer's diagnosis (RD 12) reset every decision whose
  reason was compatibility or staging. `TARGET_DECISIONS.md` was created at his request as an ordered list of
  target decisions without proposed answers (RD 13). Order-0 assessment (`order0_assessment.py`, RD 14): the
  explicit Taylor form at order 0 makes the same 124 contractions as a jet-free program and the same 287 jax
  primitives; today's library's order-0 jet path costs one extra contraction per mode and 2.5 to 3.7 times the
  primitives. Scope set (RD 15, 16). Merged frontend prototype (`merged_frontend_prototype.py`, RD 19). The
  tilde-jet analysis (`tilde_jet_pairing_check.py`), the type catalog `TYPE_CATALOG.md`
  (`type_catalog_check.py`, 30 variables), the arrow type checker (`arrow_type_check.py`: 424 contractions, 176
  sums, seven wrong calls rejected) and `gauge_arrow_check.py` (RD 22 to 29). Pause 05:53 (RD 30).
- **2026-11-15, 15:34 to 23:23 (RD 31 to 57).** 35 of 54 target rows remained, grouped A to G by Claude (RD 31).
  Group A (jets and the misfit) began: 2.4 decided (RD 34), 2.5 (RD 37 to 39), 2.3 (RD 44), 2.9 (RD 45 to 48).
  `T3POLYNOMIAL_SCALING_SURVEY.md` from T3Polynomial at `dbda0de` (172 commits) (RD 35). `bad_scaling_example.py`
  (RD 40). T3Toolbox 2026.5.0 fetched into the read-only clone (head `309e637`, 17 commits after `3dc15d9`) (RD
  40). At 17:47 development moved into T3Toolbox (RD 41); the folder was committed to `main` as
  `dev/graded_messages/` (git: `baa3090d`, 2026-11-15) and work continued on the branch `graded-messages` (RD 42).
  A commit slip: `fbc7d44` carried only the adapter doctest draft and its runner although its message said more
  (RD 44). The library was re-read at the maintainer's demand (RD 50). Every variable made public (RD 51 to 53).
  The notation "four letters and a basis" locked at 23:23 (RD 57); `SAMPLE_VARIABLES.md` and
  `sample_variables_check.py` written.
- **2026-11-16, 00:03 to 04:46 (RD 58 to 82).** The notation carried through the folder by Opus agents (RD 57,
  63): a diagram drawer (21 rows, all right; 17 unclear places fixed: `reviews/notation_2026-11-15/DIAGRAM_TEST.md`),
  a surveyor (103 findings, `SURVEY.md`), an editor and a reviewer over two rounds (`EDIT_REPORT_r1/r2`,
  `REVIEW_r1/r2`), a doc editor and reviewer (`DOC_EDIT_REPORT.md`, `DOC_REVIEW_r1.md`); `NOTATION_HISTORY.md`
  created for superseded naming ideas. Groups A and B finished; group C mostly; 5.2, 5.6, 8.1 decided. Pause
  04:46 with 41 rows decided, 11 remaining (RD 82).
- **2026-11-16, 13:03 to 21:16 (RD 83 to 110).** 8.3 and 8.4 decided; the oracle/batch split (RD 87); 9.3, 9.7
  (RD 88, 89). 5.4 prototyped (`term_stacks_check.py`: 3,912 calls to 9.5e-16; rewritten as 41 literal strings,
  2,760 calls to 4.1e-16) and decided (RD 90 to 93). The refactor split into Part 1 and Part 2 at 16:45 (RD 94).
  `PART1_PLAN.md` written by an Opus writer and reviewed by an Opus reviewer in four rounds
  (`reviews/part1_plan/`; 35 findings, all accepted; 20 slices, 30 proposed names, 27 open points) between 17:07
  and 18:04 (RD 96). Commit authorship rewritten: 77 branch commits and the last two of `main` re-authored to
  NickAlger with Claude as co-author and force-pushed; `COMMIT_HASH_MAP_2026-11-16.md` maps old to new hashes
  (RD 96). Names approved (RD 97 to 99); open points O-1 to O-28 answered (RD 100 to 107); revision to 21 slices
  P0 to P20, O-29 to O-35 (RD 108, 109). Plan approved at 21:16, `PART1_PLAN.md` at `9d070e1` (git `9d070e18`)
  (RD 110). Workspace tools installed (`pytest-xdist`, `pytest-subtests`, `optax`, sphinx); Python 3.13, numpy
  2.5, jax 0.12, ahead of CI.
- **2026-11-17, 01:51 to 16:26 (RD 111 to 122).** Implementation of Part 1 under way: P1 (`jet_contract`; a
  numpy contraction-order cost found and marked, RD 111), P3 (`kind` on the dual-jet helpers;
  `check_coordinate_scales`, RD 115). Group `S` removed, `A` kept (RD 112, 113). Jets in several variables:
  first noted as future (RD 114), then decided into this arc (RD 116 to 120). The jet-group plan change (slices
  P4a to P4d) written by an Opus writer, agreed by an Opus critic in three rounds (`reviews/jet_group_plan/`);
  its open points O-36 to O-47 answered (RD 121, 122). Pause "of a couple of days" before implementing the new
  slices (RD 122).
- **Target-row counts as the log gives them:** 54 rows, 35 open (RD 31); 57 rows after 9.7 was added (RD 89); 46
  decided at RD 92; the 7 open rows went to Part 2: 5.3, 5.5, 7.2, 7.3, 7.5, 7.6, 7.7 (RD 92, 94).

## 3. The design as it stands (principles and rules this log states)

The full design (each target row) is in `TARGET_DECISIONS.md` and `SAMPLE_VARIABLES.md`; later arcs amended both
(the jet group renamed `J` to `P` in M0; the weight split into `block_weight` and `full_weight` by the data-metric
arc; per-kind helper functions after the packing arc's principle G3). Only what this log itself states follows.

**Vocabulary used below.**
- *Sampling operations*: `probe`, `apply`, `entries` (contract a T3 with sample vectors / one-hot indices), their
  tangent (Jacobian) forms and transposes. *Kind*: which of the three; a plain string `'probe' | 'apply' |
  'entries'` everywhere (RD 8, 76).
- *The engine*: one public backend function `sampling_variables(kind, frame, sample, want=..., ...)` (named in
  RD 8) that computes any requested *sampling variables* (all intermediate and output quantities) and accepts
  already-computed ones as *held* inputs. *want*: the static tuple of names asked for; the return is aligned
  with it (RD 6).
- *Edge variables*: `mu`, `nu`, `xi`, `eta`, the contracted subnetworks on the four sides of a cut edge (left of
  a TT bond, right of a TT bond, the leaf side of a Tucker edge, the trunk side) (RD 55, 57). A store suffix
  names the basis where it is not the usual one (`nu_L`, `eta_D`, `mu_R_dot`, `xi_U_dot`, ...) (RD 57).
- *Grades*: plain; `_dot` (varied in the cores along a tangent direction `p`); `_tilde` (adjoint, varied in the
  samples along the seed); `_tilde_dot` (RD 8). The letter under a tilde names the variable it is a variation
  of, which is the adjoint of its partner on the same edge, a change from the library's old usage (RD 8).
- *Seed* `w_tilde`: the residual-like input of a transpose (RD 8, 34). *Outputs*: `z` (probe output, every
  kind), `r` (residual), `f` (misfit), `g` (gradient blocks), `Jp`, `JtJp` (Gauss-Newton product; really
  `Jt W J p`), `Kp` (curvature part), `Hp = JtJp + Kp` (never Gauss-Newton), `r_block_sumsq`, `Jp_norm_sq`
  (RD 8, 9, 60, 82).
- *Frame stores* D, U, L, R (down, up, left, right cores); base point `(D, L)`; centers `Vc` (Tucker) and `Hc`
  (TT) supplied beside a frame (RD 7, 65). *Raw core direction* `core_directions = (D_dot, L_dot)`, corewise
  `(B_dot, G_dot)` (RD 59, 97).
- *Jet*: Taylor coefficients of `f(w + s p)` (later: of several variables). *Dual jet*: the functional on jets;
  the *turn* is the order reversal that represents it (RD 22 to 34). *Groups* in contraction strings: uppercase
  letters standing for zero or more axes (`W` samples, `K` directions, `C` base points, `T`/`A` then `J` the jet
  axes) (RD 13, 18, 112, 116).
- *Oracle*: the fitting layer's extension point; a hashable description (no arrays) with one operation `query`
  taking `want` and `held` (RD 70, 75, 83, 87, 98). *Batch*: the arrays (sample, `y`, weight), passed as an
  argument (`LeastSquaresBatch`) (RD 87, 97).
- *Plan* (`SamplePlan`): the Part 2 performance object (scans over sample axes, held sets, site and order and
  contraction-order options) (RD 1 to 5, 8, 48, 78).

**Principles and ground rules, latest statement first where they changed.**
1. **Target before sequencing; compatibility is not a reason** (RD 12, Nick). A choice justified by "as the
   library does today", "no user-visible change" or staging convenience is not settled.
2. **Scope** (RD 15, 16, Nick, "principles to help guide judgement"): redesign allowed for everything downstream
   of sampling (fitting, optimizers, frontend and backend sampling functions). Off limits: non-sampling operations
   (t3svd, orthogonalization, T3 addition), the data structures of the flagship types, and the signatures and
   behaviour of frame construction, projection, lift and retraction; additive features (e.g. retraction fused
   with frame construction) are allowed. Fixed: both layouts, both backends, the `W`/`K`/`C` stacks, the frame's
   four core families, Tucker-factor sharing (a "quasi-exception": another handling allowed only with no loss).
   The split "tangent-specific things on the tangent class, general things on the geometry" is preserved.
   Criteria conflicts are decided case by case.
3. **Writing rules** (RD 49, 50, Nick): numpy or jax inferred from inputs at the lowest level; layout deduced
   from input types; scan-type operations generic through `xscan` (a real scan only with jax on the uniform
   layout); mask first on the uniform layout; map-type operations may differ by layout under the plan's control;
   the library's contributor notes (`scan_body_principles.md`, `uniform_polymorphism.md`), not the prototypes,
   are the reference for code form.
4. **Every variable is public** (RD 51 to 53): every variable of the graph at every grade can be wanted and held;
   wanting a variable never changes a value; not wanting lets the engine skip work. Held values: shapes checked,
   values trusted, and a user may run the sweeps on modified variables (RD 71).
5. **No graded containers** (RD 6): each variable its own array; each step function takes exactly the arrays it
   reads and returns one. Held variables later became one fixed-slot object `HeldVariables` (RD 102).
6. **Safety and the two users** (RD 101, 103, 104): no safe mode in the backend; the backend provides checkers,
   the frontend enforces them; the backend makes no checking guarantee. A frontend user and a backend user must
   each be able to do every important operation in their own layer, with nontrivial logic in a backend function
   the frontend calls.
7. **Arrows** (RD 26 to 29, 9.5): an arrow shows the way a vector travels (plain index where it leaves an array,
   dual where it enters); a contraction joins the two ends of one arrow; frame arrows point away from their store
   towards the hole. Direction words stay in names; prose says "left-to-right", "right-to-left", "bottom-to-top",
   "top-to-bottom".
8. **Correctness is defined by definitions** (RD 88): each output checked against its dense definition on small
   problems, with no sweeps; identities are tests; the generic twin a second check; the old library a one-time
   bridge.
9. **Groups are added only after deliberation** (RD 112): new contraction groups "must be weighed carefully and
   only introduced with good reason and after deliberation"; one operation must not treat a uniform supercore and
   a single core alike.
10. **Squashed tails are suspect** (RD 68): frames support arbitrary tails, allowed and unchecked.
11. **dtype** (RD 78, 100): the engine creates no array with a default dtype; jax beats numpy, lower precision
    beats higher; every floating array that could affect the output counts.
12. **The two parts** (RD 94): Part 1 is what is computed (variables, names, conventions, layer interfaces),
    carried out as the library does today; Part 2 is how (the plan and every performance option) and changes no
    number. No release of Part 1 alone (RD 95).
13. **Process** (RD 108; RD 95 for the "tricky in the past" list): plan signed off by the maintainer;
    implementer and reviewer per slice; Claude looks over each slice; "major issues go to the maintainer, minor
    ones Claude decides". Commits authored by NickAlger with Claude as co-author (RD 96).

## 4. Decisions

"Nick" = the maintainer. "Rec." = a recommendation by the orchestrator (Claude). Rows with **REVISIT** say why.
"Still in force" checked against later entries of this log and, where marked, against the code.

| source | decision | who | how firm | purpose and limit | still in force? |
| --- | --- | --- | --- | --- | --- |
| RD 1 | No executor concept: the loop over sample chunks is a scan over a `W` axis inside the compiled graph; the user pads and reshapes, never the operation; the plan names scanned axes as a tuple of indices into `W` | Nick (log paraphrases his reasons: the user "can handle the generality", generality "tends to pay off later") | not recorded | generality, as general `W` batching paid off | Part 2 (Part 1 has no plan). **REVISIT** (c): RD 12 unsettled all pre-target decisions |
| RD 1 | Consequences: block sizes leave the plan; padded apply/probe samples are zero vectors; entries need a 0/1 mask; the helper sits on the kind beside `take`; sharding is the user placing the chunk axis | orchestrator, "Claude's proposals, not objected to" | tentative | — | Part 2. **REVISIT** (d): accepted by silence |
| RD 2 | A plan is an ordered tuple of levels (later `SampleScan`s), outermost first, each naming held variables and scanned axes; outer/inner blocking and holding are one mechanism | Nick, "LOCKED IN ... after the experiments" | firm, with a reservation: the entries mask "gives me pause" | — | Part 2. **REVISIT** (c): RD 12; reservation still open |
| RD 3 | `LocalModel` carries the plan, with a default (amends "the plan is passed to every call") | Nick, agreeing, with the reservation that the plan is "conceptually a solver parameter" | tentative | spare users the `Plan` abstraction; threading costed at ~25 functions | No: row 7.3 reopened, Part 2; Part 1 has no `plan` anywhere (`PART1_PLAN.md` l.83). **REVISIT** (a) |
| RD 4 | A per-variable site option (scan or vectorize over sites); association order out of the plan; no option for orders (`Plan.orders` dropped) | Nick | not recorded | order option = the dense `trs` form removed in 2026.3.0 | No-orders reversed by 2.9 (RD 48); association order reversed by 5.5 (RD 78); site option Part 2 (O-19). **REVISIT** (c) |
| RD 5 | `chunk_size` removed in this refactor; two-stage sequencing | Nick; on stages "ambivalent and accepted" | removal not recorded; stages tentative | — | Removal yes (Part 1 drops it); stages set aside by RD 12 |
| RD 6 | No graded container anywhere; every variable its own array; functions take exactly what they read; held values as one keyword argument each; the generic graded program kept only as derivation and test twin | Nick, "in three steps"; his objection: a `None` slot "does the job of a dict key" (log's words) | not recorded | the rule is for the reader of the code; costs accepted (two-hole functions take 10 to 12 arrays) | Yes, except held keywords: replaced by the `HeldVariables` object (RD 102). **REVISIT** (c) |
| RD 7 | One route to the value (through the point's own cores); the route through the frame parked; carry `r` from an accepted trial via want/held; frame consistency a diagnostic, not a precondition; `(D, L)` the base point | Nick, "all four points" | not recorded | — | Points 2 and 4 reversed (RD 65, 67). **REVISIT** (c) |
| RD 8 | Names: `sampling_variables`; "sampling variables"; grade suffixes `_dot`, `_tilde`, `_tilde_dot`, with the moved letter spelled out in the docs (his condition); site rules named by the variable produced (`*_term`), per-site functions `*_step`, drivers `left_to_right`, `right_to_left`; output names `f r z g Jp JtJp Kp Hp`, aliases only as documented identities | Nick, "one at a time"; on no direction words "he let the proposal stand" | not recorded | `Hp` never Gauss-Newton (his concern) | Yes, refined by the notation of RD 57 |
| RD 8 | `Hp` is not a sampling variable (`Kp` takes the lifted direction, `LocalModel` assembles `Hp`); the gauge projection stays in the geometry | Nick, agreeing | not recorded | layering | Yes (4.5, RD 69) |
| RD 8 | The kind is a string first argument; one output name `z` for all kinds; the `SamplingKind` protocol unchanged | Nick, agreeing ("accepted with the known wrinkle") | not recorded | sampling layer must not import fitting classes | String yes (RD 76); protocol replaced by the oracle (RD 70) |
| RD 8 | Plan vocabulary: `SamplePlan`, `SampleScan(axes, hold)`, `scan_sites`, `vectorize_sites`, `chunk`/`unchunk`, "held"; the mockup's `fill`, `balance` go | orchestrator proposal, recorded under "decided" | not recorded | avoid glossary clashes | Part 2; never re-examined. **REVISIT** (d) |
| RD 9 | Triage: tails, start values by grade (his clarification), finite carriers, unread inputs an error, estimators size for the worst call | Nick, agreeing ("adopted as the library does it") | not recorded | — | Tails and starts restated as 4.4 (RD 68); reason type "as the library does it" disowned by RD 12 |
| RD 9 | Weighted least squares built into the engine (against review D22) | unclear ("Decided:", no decider named) | not recorded | fuse `f` and `g` in one pass | Re-decided by Nick as 3.6 (RD 60); later reshaped by the data-metric arc |
| RD 9 | Top-level `hold` (lean default); summed variables `r_block_sumsq`, `Jp_sumsq`; the list of reductions over samples; entries mask moved to the readout | Nick, agreeing | not recorded | the display needs no per-sample `r` | Reductions yes (8.4); `Jp_sumsq` renamed `Jp_norm_sq` (RD 82); `hold` Part 2 |
| RD 10 | Consumer requirement: after the refactor T3Polynomial must be able to use every addition through public arguments, without rewriting optimizers or changing T3Toolbox | Nick (paraphrased: "his requirement") | not recorded | he will profile and tune T3Polynomial right after | Yes (the dry port, RD 95) |
| RD 10 | Jets keep the library's derivative normalization at the boundary, Taylor coefficients inside | orchestrator, accepted | — | "no user-visible convention has to change" | No: Nick's example of the "crutch" (RD 12), replaced by RD 13. **REVISIT** (c) |
| RD 12 | Compatibility is not a reason; target before sequencing; the two stages and the adapter set aside | Nick, own words, 2026-11-15 02:32 (section 6) | firm | — | Yes (a standing principle) |
| RD 13, 86 | Taylor coefficients are the default and used everywhere inside; derivative mode first an adapter at the outer fitting level (RD 13, RD 44: one keyword), then moved out of fitting entirely: four standalone functions, the fourth preparing data, validation data and weight (`t!` when none) | Nick, own words ("Taylor coefficients becomes the default and is used for everything under the hood"; 15:12 RD 86 "Ok, let's move it out and add the standalone conversion function like you suggest") | not recorded | Taylor and derivative mode as "first class citizens" | RD 86 form yes |
| RD 13, 14, 18 | Order 0 is the one-coefficient case, with no order axis created and squeezed; the order axis is an "optional axis" (zero or one axis), letter `T`; "optional axis", not "batch block" | Nick, own words ("If we can make this work without sacrificing performance for order-0, then we should do it"; "I support the idea of allowing it to be a grouped axis which can be either empty or have one entry") | not recorded | not to be confused with batch axes, which "have a different meaning" | Structure yes; `T` (and `A`) merged into one jet group `J` (RD 116 to 120), later `P` (M0, outside this set) |
| RD 15, 16 | Scope of the redesign (section 3, item 2) | Nick, own words | explicitly guidance: "not hard answers but more principles to help guide judgement" | — | Yes |
| RD 17 | 2.6: input jets are affine, `w + s p` only ("We are not supporting things like f(w + sp + tq)"); the order axis does not move ("The location of each axis was carefully considered") | Nick, own words | firm on the axis; the scope later reversed by himself | — | Axis location yes; affine-only and one variable reversed (RD 116 to 119). **REVISIT** (c) |
| RD 19, 22 | 6.6: one merged frontend function per operation (plain and jetted), plus a backend function using the engine | Nick, own words: "Perfect. This is good for a frontend method of the flagship classes, and a backend function which uses the engine under the hood." | firm | revive his old goal "if it can be done cleanly" | Yes. **REVISIT** (d): its reach to apply, entries, the transposes, `T3Tangent` and the uniform twins is "Claude's reading", never said by him (RD 19, 22) |
| RD 20 | 2.8: three fitting kinds with an `order`, the six `*Derivatives` kinds go | Nick: "Yes, let's make the fitting layer consistent." | not recorded | consistency | Yes; entries later order 0 only (RD 120) |
| RD 21, 22 | The sample is `Union[ww, (ww, pp)]`, `order` decides, never the type; frontend functions take `pp` separately; comment `T=(order+1,) if order else ()` | Nick, agreeing ("Ok, agree with this recommendation"; RD 22 blanket: "all of these decisions are approved, including the two ones which I did not say") | not recorded | the type alone is ambiguous | No: `pp` leaves every signature, `order` is a tuple (RD 117 to 121). **REVISIT** (c), (d) blanket approval |
| RD 23 to 34 | 2.4: a tilde variable is an adjoint (multiplier) of a Lagrangian; data and residual are of the type of `z`, in forward order; the misfit is slot by slot; dualization is one step at the seed (weights, then the turn); tilde variables stored turned; sign `r = S(x) - data` | Nick's own formulation (RD 32, 33), Claude's three precisions agreed "1. Agree. 2. No preference ... Keep the libraries sign convention ... 3. Ok." | not recorded | — | Yes, as far as this log goes (the data-metric arc revisited the metric; outside this set) |
| RD 26 to 29, 32 | 9.5: the arrow convention (section 3, item 7); base-point arrows bottom-to-top and left-to-right, last `L` and first `R` the exception | Nick's own picture and lean (RD 26 to 28); the typing-rule rewording by Claude agreed ("this is right"); base point "I think so" | 9.5 decided; base point tentative | type-check every contraction | Yes |
| RD 29 | Direction words stay in store names; prose uses "left-to-right" etc. | Nick, own words: diagram directionality "is immensely valuable to humans ... It's a risk that is worth it" | firm | — | Yes |
| RD 37 to 39 | 2.5: the default weight is ones at both layers; its shape is exact, `(d,) + T` for probe, `T` for apply and entries | Nick, own words: "do-nothing (ones) by default, with an asterisk that the default is subject to change in a later release if and when we figure out a more robust 'just works' method"; shape agreed | tentative (the asterisk) | prepare once in a continuation loop | Ones yes; the weight split into `block_weight`, `full_weight` later (outside; engine signature checked) |
| RD 36 to 43, 87 | 6.7: preparation as standalone functions: block norms, filtered inverse `1/max(x, floor*max(x))` (floor 1e-6), direction rescaling, coordinate rescaling and its inverse; zero blocks masked by a zero weight; the equalizing weight is an explicit call when the batch is made, no keyword in the fitting functions | Nick's lean (standalone + "nicety kwarg") agreed (RD 38, 39, 43); keyword dropped "Confirmed both" (RD 87) | not recorded | — | Yes (`backend/data_preparation.py`). The "keyword inside a fit does only loss-only preparation" rule (RD 38) is moot after RD 87 |
| RD 45 to 49 | 2.9: a product of two full jets has two forms chosen by the plan: the scan (default; the library's 2026.5.0 scheme) and a loop with slices; no dense order-by-order form; written with `xscan` | Nick, own words ("Let's have two options, controllable by the user through the Plan abstraction ... The scan is the default"), after "Oh hold on ... Performance is important" | not recorded | higher orders for other users; memory | Part 1 sets the form by layout (`over_orders`), the plan chooses in Part 2; the setting's name undecided |
| RD 50 | Decision 4 (no option for orders) marked superseded | orchestrator, after Nick's correction | — | — | — |
| RD 51 to 53 | Every variable public at every grade; wanting never changes a value; T4S notation consistency "not to be attempted" | Nick, own take ("which suggests that we provide all of them"); the "never changes a value" rule Claude's, confirmed | not recorded | — | Yes |
| RD 54 | `zeta` for the down variable through the base point ("zeta is great!") | Nick | — | — | No: `eta_D` one hour later (RD 57) |
| RD 55 to 57 | 9.6 and 3.1: the notation "four letters and a basis" | Nick, own words: "I want to lock in this new notation" (23:23) | firm | a variable = a contracted subnetwork in a basis | Yes (`SAMPLE_VARIABLES.md`) |
| RD 58, 59 | One step function per letter and grade, serving both bases (reverses his 00:03 answer) | Nick, own words 00:23 | not recorded | — | Yes |
| RD 58, 59, 95 | The "engine is manifold-focused" principle set aside: a corewise call must not sweep twice; corewise calls pass `(B, G)` | Nick: "The against is more convincing, particularly the extra sweep cost. This will be a real performance hit and is unacceptable." | firm | performance | Yes |
| RD 59, 97 | The raw core direction is `(D_dot, L_dot)`; argument `core_directions` | Nick: "Ok with D_dot and L_dot"; argument name Claude's, approved in the name table (N-table) | not recorded | reads as the product rule | Yes |
| RD 60 | 3.6: the weight is an engine keyword, optional on `f`, `g`, `JtJp`, `Kp`, ones by default; transposes take no weight; `JtJp` keeps its name | Nick, own decision 01:04 (words in the note to 3.6) | not recorded | with one weight the outputs are derivatives of each other | Later reshaped by the data-metric arc (outside) |
| RD 61, 62 | Transposes that return cores sum `W` by default (today's default reversed); kept on request, then `W` among the result's stacks, never before the site index; the sampling layer supports `C` and `K`, the fitting layers may assume none; 3.7 table of what happens to `W` per output | Nick, own words (recorded "word for word" in the note to section 3); "Confirmed." | not recorded | — | Yes (`sum_over_samples=True`) |
| RD 64 | 3.3: tilde names refer to the residual-seeded adjoint sweep; the `Jp`-seeded one is reached by a call with `Jp` as the residual | Nick, agreeing ("Proposal confirmed.") | not recorded | rests on 6.5 | Yes |
| RD 65 | 4.1: both value routes: centers used if supplied, else through `D`; the library's optimizers supply them; the frame stays four stores; wrong centers an error in safe mode; names `Vc`, `Hc` | Nick's own idea (he asked for both routes); names "Agree with Vc, Hc." | not recorded | — | Yes (engine reads `Vc`) |
| RD 66 | 4.3: three trial-point policies (a: value through raw cores, as today; b: retract-and-orthogonalize at every trial, value via `Vc`; c: b plus gradient in the trial's pass); default (b) | Nick, own words: "Add all three as options, default to (b)" | not recorded | — | Part 1 implements (a) only; b and c are Part 2 (`PART1_PLAN.md` l.88, 114). **REVISIT** (c): the decided default is not what ships in Part 1 |
| RD 67, 95, 101 | 4.2: frame consistency a precondition in safe mode, checked only where needed, never through a dense tensor; narrowed to a caller-supplied frame, `L` against `R` through `D`, when the model is built; checkers in the backend, enforcement in the frontend | Nick, own words (note to 4.2; RD 101 "Backend importing from frontend is not acceptable ... There is no such thing as safe mode in the backend.") | firm | — | Yes (`is_consistent` now forms no dense tensor, checked) |
| RD 68, 69 | 4.4: frames support arbitrary tails, unchecked; the tails discipline only in functions this refactor touches | Nick, own words ("Functions which require squashed tails should be looked at with suspicion"; "This refactor arc is already too big ...") | firm | — | Yes |
| RD 69 | 3.2: `nu_L` an ordinary variable; 4.5: projection, lift and exact-Hessian assembly stay in the geometry, the engine returns unprojected blocks | Nick, agreeing ("Agree with proposal.") | not recorded | — | Yes |
| RD 70, 75, 82 | 3.4 and 8.2: a kind is closed in the sampling layer; the open extension point is one operation in the engine's vocabulary in the fitting layer, named `Oracle`; required outputs `f g JtJp Jp_norm_sq`, optional `Kp Jp r` | Nick, agreeing ("Agree with split. I have been wanting to do something like this for some time."); the name: "Oracle is ok ... I have not thought of anything better" | split not recorded; name tentative | answers `OPEN_QUESTION_extension_surface.md` | Yes (`backend/optimizers.py`) |
| RD 71 | 6.5: held variables trusted, shapes checked | Nick, own words ("Check shapes, trust values. Also, I want to leave it open to the user to apply the algorithm to whatever they want.") | not recorded | flexibility | Yes |
| RD 72 to 74 | 6.2 the engine's signature sketch ("Perfect. sketch looks good"); 6.4 the variable table written out and tested against the declared graph ("Let's go with the second"); 6.3 the public sampling functions: the engine, the jet/dual-jet helper pair, the preparation functions, one function behind each frontend method; per-variable kernels, `*_derivatives` and sweep functions go; steps and terms private ("Confirmed. Exactly what I intend.") | Nick, agreeing | 6.3 firm | — | Yes (helpers later per kind, outside) |
| RD 76 | 9.2: the three kind strings are the kind everywhere; the unit name `'sweep'` goes, a `hold` lists names | Nick ("Confirmed"; "We will need to discuss 3 more later") | not recorded | — | Yes |
| RD 77 | 5.2: one set of step functions for both layouts | Nick, confirming and restating in his words (note to 5.2) | not recorded | — | Yes; his "all sites at once" on uniform became one site at a time in Part 1 (O-19) |
| RD 78 | 5.6: the dtype rule (section 3, item 11) | Nick, own words ("Lower precision taking priority is because the output will not be more precise than its inputs.") | not recorded | — | Yes |
| RD 78 to 80 | 5.5: the contraction order goes into the plan, reversing Claude's "no option"; helpers "need a design phase"; granularity undecided | Nick, own words ("The user must be able to specify the contraction ordering and tune it on their problem.") | firm on the need; the rest open | he distrusts flop counts | Part 2 |
| RD 81, 82 | 8.1: `LocalModel` is the geometry, oracle and regularizer at one frame and the holder of local information; `residual` and `jacobian(p)` stay (as optional oracle outputs); it stores only what `hold` keeps; `Jp_norm_sq` | Nick, objecting to Claude's removal ("serves as a holder for local information at a point ... Having access to the residual can be useful"), then "Go with Jp_norm_sq. 2. confirmed" | not recorded | user's own optimizers; MC-SGD's Cauchy step | Yes |
| RD 83 | 8.3 part 1: the oracle's one operation takes `want` and `held`, returns values and `held` (alternative A; named `query` in RD 98) | Nick, after questioning it twice, chose Claude's original over Claude's later lean (B): "I have a greater appreciation for your original design with oracle.evaluate. Let's go with that" | not recorded | — | Yes |
| RD 84 | 8.3 part 2: a minibatch is an oracle from `draw(rng)`; scaled by `n/batch`, regularizer unscaled; default draw keeps drawn indices | orchestrator; drawn indices at Nick's word | not recorded | — | Reworded by RD 87 (a minibatch is a batch) and O-21 (RD 107). **REVISIT** (c) |
| RD 85 | 8.3 part 3: five compile units (build, gradient, CG solve, trial, stochastic step), module-level functions of pytrees; safe-mode preconditions checked on the host before a compiled call; `take(indices)` traceable | orchestrator proposal; Nick corrected a claim about eager scans; "Confirmed" | not recorded | keep multi-step MC-SGD an addition | Yes; defaults Part 2 |
| RD 86 | 8.4: display and diagnostics read optional oracle outputs (`r_block_sumsq`, `y_block_sumsq`, `f_resolution`); nothing reduced over modes or orders | orchestrator; "nothing reduced" at Nick's word | not recorded | — | Yes |
| RD 87 | The oracle is a hashable description with no arrays; sample, `y`, weight are a batch passed as an argument; no `Problem` at the seam; target API `newton_cg(geom, oracle, batch, x0, regularizer=None, ...)` | Nick, own concern and API ("I am concerned about how the data is bundled with other things at such a high level and so early in the program"; the API "is ideal if we can make it work without substantially complicating the rest of the code"); "Confirmed both" | not recorded (conditional) | — | Yes (`LeastSquaresBatch`) |
| RD 88 | 9.3: correct means the definitions (section 3, item 8) | Nick: "I agree wholeheartedly" | firm | checks double as documentation | Yes |
| RD 89 | 9.7: documentation in four layers (engine docstring as index, one docs page with an entry per variable, an example tour, a `.tex` derivation); definitions shipped as a public reference module; dependency structure as table and diagrams | layers and module: unclear (decided, proposer not named); dependency structure: Nick added | not recorded | one source per fact | `sampling_definitions.py` exists; the rest P19 |
| RD 90 to 93 | 5.4: literal contraction strings per placement at the call sites, through `jet_contract`; every call passes one record of axis counts (`GroupLengths`) | Nick, own reason ("Option A ... so the code is more self-documenting"); the record: "I'm ambivalent regarding lens. Let's go with it." | strings not recorded; the record tentative | readability; strict rank errors | Yes (`GroupLengths(P, W, K, C)` in code) |
| RD 94 | The split into Part 1 and Part 2 | orchestrator's split; Nick "Ok, let's do it.", his mind "running out of metaphorical context" | not recorded | — | Yes. Cost: Part 1 has no sample chunking |
| RD 95, 101 | Part 1 small items: old kernels deleted as the last step, on the tests alone (benchmark moved to Part 2, against 2026.5.0); no release of Part 1 alone; a dry port of T3Polynomial's main fit is in the plan (Claude may edit T3Polynomial via the GitHub connector); names proposed by the plan's writer | Nick | not recorded | — | Yes |
| RD 96 | Commits authored by NickAlger, Claude co-author; history rewritten and force-pushed | Nick | firm | — | Yes |
| RD 97 | Names N1 to N15, N17 to N30 (engine keywords `variations`, `core_directions`, `sum_over_samples`; `jet_to_dual_jet`/`dual_jet_to_jet`; `LeastSquaresBatch` with `minibatch_scale`, `drawn_indices`; `GroupLengths`; `residual`; modules `sampling_variables`, `sampling_steps`, `sampling_definitions`, `jets`, `data_preparation`) | Nick, agreeing in one line ("I agree with all the proposals in the table of names") | not recorded | — | Mostly (helpers now per kind). **REVISIT** (d): 29 names approved in one sentence, proposed by an agent |
| RD 98, 99 | N16: the object first, then the sample, then what is applied; keywords `pp=None, order=0`, `sum_over_samples=True`; one name on both layouts; ambient transposes the same order with `sum_over_samples=False`; `query` | Nick: wanted "a first principles decision"; ambient rule and "query is better than evaluate" his words | not recorded | today's forms disagree | Argument order yes; `pp` gone, `order` a tuple (RD 117 to 121) |
| RD 100 to 107 | O-1 to O-28: as proposed O-3, 4, 7, 9, 12, 13, 17, 23, 26; O-11 dtype (his); O-6 safety (his, firm); O-18 the rule of the two users (his); RD 104 checkers not guarantees (his correction of Claude); O-19 one site at a time on uniform in Part 1; O-20 "the backend divides; the frontend raises in safe mode"; O-21 the minibatch scale belongs to the batch's inner product (multiplies `f g JtJp Jp_norm_sq Kp f_resolution` only); O-22 corewise Hessian takes a vector of the type of `z`; O-24 the switch in two commits; O-25 the bridge a temporary CI test; O-27, 28 `dense_*` functions with `pp`, `order`, tensor first; O-14 estimates not shipped; O-15 `.tex` archived, paper-to-code map to `docs/`; O-16 preparation in both tiers; RD 105 checks placement, no frontend entry to the engine | Nick (mix of own words and "as proposed") | not recorded | — | Yes, except `pp` in O-27/28 (gone after RD 120). The as-proposed ones: **REVISIT** (d) batch approval |
| RD 102 | O-8: held variables in a frozen dict-like object with a slot per allowable variable (`HeldVariables`, `held=None`); O-10: `jet_contract` gets no layout argument; `over_orders` set by the engine in Part 1 | Nick allowed the object; O-10 not attributed | not recorded | — | Yes. Conflicts with RD 6 (keywords) |
| RD 108 | Process for Part 1 (section 3, item 13): "major issues go to the maintainer, minor ones Claude decides" | Nick | not recorded | — | Yes. **REVISIT** (d): the channel through which "minor" calls were made by the orchestrator |
| RD 109 | O-29 to O-35 (Claude's answers): `check_batch` an optional protocol member; `held` any object, jax-carriable when compiled; the geometry's consistency member dropped (N21 withdrawn); a paper-to-code page; uniform `unscale_coordinates`; one scale per coordinate | orchestrator, approved "Agree with all O-29 -- O-35. Names approved." | not recorded | — | Presumably. **REVISIT** (d) blanket approval |
| RD 111 | Under `'scan'` a readout taking a third full jet is a real scan; the numpy contraction-order cost inside a product step deferred to Part 2 and marked | the readout: orchestrator (P1 review); the deferral: Nick, "I lean to defer this to part 2. Make sure it is clearly marked so we don't forget." | tentative ("lean") | — | Marked: `@unittest.expectedFailure` at `tests/test_jet_contract.py:1038` (checked) |
| RD 112, 113 | The site group `S` removed ("S should go."); new groups only after deliberation; `A` (affine jet group) kept after he weighed three tests | Nick, own words | firm | a supercore and a single core are different things | `S` removal yes; `A` removed by the merger into `J` (TARGET amendment 2026-11-19). **REVISIT** (d): both groups had been put in by Claude "without raising it" |
| RD 114 | Jets in several variables: a future feature, not this arc | Nick | — | — | Reversed in about 1.5 hours (RD 116, 117). **REVISIT** (c) |
| RD 115 | `kind` first (then `order`) on the dual-jet helpers and derivative conversions: "such a function is three mathematical functions in one, so the caller says which"; Claude's minor P3 decisions (`check_coordinate_scales`) | Nick's reason (log's paraphrase); minor ones orchestrator | not recorded | — | No: the code now has one function per kind (`probe_jet_to_dual_jet`, `apply_jet_to_dual_jet`, ...), in line with the later principle G3 (one mathematical operation per function). **REVISIT** (a), (c) |
| RD 116 to 120 | One jet group of any number of axes (box truncation; an operand's shape means zeros beyond it; explicit output shape); the public interface generalized from the start; one `ww` plus `order` (a jet shape) with a helper for `(ww, pp)`; input jets with any number of slots; entries is order 0 only (`entries_derivatives` and its tangent forms go; `index_to_one_hot`); letter `J` | Nick proposed the generalization (RD 116) and the timing ("this release is the time to break things", log's paraphrase); "I think I agree. Definitely I prefer having one ww plus order" ("not yet locked down"); "Let's allow it (differing p1, p2) per your proposal"; "Agree on both: entries is order-0 only and J is the jet letter" | jet group "decided in principle"; API firm by RD 120 | complete the picture; break now rather than later | Yes; `J` renamed `P` in M0 (outside) |
| RD 121, 122 | Jet-group plan points: `order` a tuple only (O-36); helpers at top level (O-37); a loop under both forms for two or more jet variables in Part 1 (O-38); `rescale_direction` one length or per variable (O-40); no `dtype` on `index_to_one_hot` (O-41); display columns the multi-indices in unfolding order, table switchable off (O-42); ambient transposes without jets, "no plan to add them" (O-43); no default `order` on the oracle (O-44); `order=()` for entries (O-46, 47); "Every slot along a jet axis is data": no mask on jet axes (O-45); names agreed | Nick, answering a plan's points | not recorded | — | Yes (`error_table` exists in `optimizers.py`) |
| RD 9 (D3 to F22), 41 to 43, 56, 63, 72 | Routine: the fix list for a revision pass; "step" renamed "direction"; laptop copy superseded; drawing style (Greek letters, subscripts); notation edit rounds; record slips | mixed | — | — | Routine; no design content |

## 5. Open items

Scheduling uses `PART1_PLAN.md` lines 80 to 119 ("seams left for Part 2") where this log is silent. "Unsure" means
the log does not say whether a later step resolved it.

**Part 2 (performance; the plan)**
1. **The plan object as a whole** (rows 7.1 to 7.7): `SamplePlan` / `SampleScan`, where the plan lives (7.3:
   `LocalModel`, oracle or solver; RD 3's decision reopened), default held set (7.2: the lean default of RD 9),
   chunking via user reshape and the `chunk`/`unchunk` helpers (7.4), tuple semantics of scanned axes and
   validation at construction (RD 1), sharding promise (7.7). Source RD 1 to 5, 8, 9, 94.
2. **Sizing** (7.6): the estimators size only the inner chunk; sizing the outer chunk untried (RD 5); sizing by
   compiling costs the compiles T3Polynomial avoids (RD 10); the sizing functions' names (RD 76: "we will need to
   discuss 3 more later ... performance optimization hooks and defaults").
3. **Untested in the level experiments** (RD 1, 2): real GPUs, eager jax (needs a stable scan body with operands
   on the carry), whether XLA copies on reshape, compile time of nested scans, the exact Hessian and apply under
   levels, held variables per level on the uniform layout.
4. **The padded-entries mask** (RD 2): "gives me pause"; revisit if an index value that gathers a zero column is
   found. The mask moved to the readout (RD 9); "not rerun in this form". (Entries is order 0 only since RD 120.)
5. **Sites** (5.3, RD 4, 50, 77; O-19): Part 1 maps one site at a time on uniform, so plain uniform operations may
   be slower than 2026.5.0; the site option is a real choice only on uniform with jax; the order and site settings
   combine there; whether a scan over sample chunks is real on ragged cores with jax (RD 50).
6. **Contraction order** (5.5, RD 78 to 80): in the plan; helper functions "need a design phase. We can do
   several" (memory bound of intermediates, measurement tied to a `measure` policy; not flop counts); granularity
   undecided; "how an order reads where the operands are jets" still to be confirmed; `contract` has no path
   argument and numpy/jax spell paths differently (`contraction_order_check.py`).
7. **The numpy order inside one product step** (RD 111): 3.6 times the flops in a representative case; marked by a
   code comment and the expected-failure test `tests/test_jet_contract.py:1038`; recorded in
   `TARGET_DECISIONS.md` "Carried to Part 2 from the implementation of Part 1".
8. **The order-form setting** (2.9, RD 48, 49): its name undecided; Claude's readings (one setting per call; the two
   agree to rounding only) recorded as readings; on layouts where `xscan` is a Python loop, `'scan'` does more work
   than `'loop'` for nothing (RD 49). Nothing timed (RD 46, 47). Fast algorithms for two or more jet variables
   (O-38).
9. **Trial-point policies b and c, and the decided default (b)** (4.3, RD 66): Part 1 ships policy a.
10. **Compile defaults** (7.2, RD 85): which of the five phases are compiled by default. **Several MC-SGD steps in
    one program**: "wanted eventually, not in this arc" (RD 85).
11. **Memory and speed given up in Part 1** (RD 94, 96): no sample chunking, the uniform chunked assemblies go;
    T3Polynomial's fitting module does chunk today (`chunk_size='auto'` on its uniform backends), so a large
    jetted uniform fit uses more memory until Part 2.
12. **The benchmark** (O-1, O-2; RD 95, 101): Part 2 benchmarks the branch against 2026.5.0, on CPU and a GPU pod.
13. **Order-0 and higher-order performance not assessed** (RD 14): orders above 0 checked for correctness only;
    not covered there: tilde-dot grade, uniform, `K`/`C`, several sample axes, apply/entries; and "whether one
    contraction per term is itself the best plain program". RD 18 asks that these cases "still have to be shown to
    behave the same way" (unsure whether Part 1 tests did).

**Part 1 (remaining slices; P19 is the documentation slice)**
14. **The bad-scaling example** (RD 39, required by Nick): bad fit as given, good after preparation. Planned as
    `examples/fit_badly_scaled_data.py` (`PART1_PLAN.md` section 8, l.2473); not present in `examples/` (checked).
    Content to carry: the equalizing weight alone does not rescue the fit, the coordinate rescaling decides it
    (RD 40); guidance "adjust the length scales first, before equalizing" (RD 38). P19.
15. **The derivative-mode doctest** (RD 44, rewritten RD 86): documentation with a doctest of the three cases,
    showing what happens to the data. Draft `scripts/review/adapter_doctest_draft.py`. P19 (unsure where planned).
16. **Documentation of the variables** (RD 89, 73, 8): docs page with an entry per variable whose code CI runs; the
    example tour; the `.tex` derivation; the dependency structure as a table and as diagrams (his addition); the
    variable table in the engine's docstring tested against the declared graph; the docs must spell out that the
    letter under a tilde moved (RD 8, his condition); one table of the group letters saying the jet groups are not
    ordinary groups (RD 113). P19.
17. **Upgrade notes** (RD 120, 61, 99): `entries_derivatives` and its tangent forms removed; transposes now sum the
    samples by default (reversed); `ztildes`, `sum_over_probes` gone (checked: no longer in `t3toolbox/`); `pp`
    leaves every signature. P19.
18. **Paper-to-code map** (O-15, RD 103, 109): the `.tex` note archived, the map moved to `docs/` and updated. P19.
19. **Deleting the old kernels** (RD 95, 101; O-24, O-25): last step of Part 1, on the tests alone; the switch in
    two commits; the bridge to the old library is a temporary CI test, to be removed with it. P20 (by the plan's
    numbering of RD 108).
20. **The dry port of T3Polynomial's main fit** (RD 95; RD 117 "the consumer's calls"): in the plan (its section 9);
    slice not named in this log.
21. **F1 remainder** (RD 6): keep the subscript literals inside `contract(...)` calls so the call-site check sees
    them, and pin them in `HISTORICAL`. "Implementation-time"; unsure whether done.
22. **F10** (RD 9): where the `W` axes sit in each held variable on each layout. Listed as an open implementation
    item; probably settled by the stack conventions of RD 61 and 5.4, unsure.

**Unscheduled (not in this arc or no date given)**
23. **`T3Frame.to_t3` reads `(D, R)`** while `(D, L)` is the authoritative base point (RD 7): "noted for the
    maintainer; no change is proposed here". Still reads `(D, R)` (checked, `frame_variations_format.py` l.730).
24. **The squashed-tails audit** beyond the functions this refactor touches (RD 68, 69): "we can deal with other
    ones at a later time".
25. **Weighted inner products in the network** (RD 28), "parked for another arc": diagonal weight matrices between
    cores as (pseudo-)inner products, hidden identities on a plain T3, orthogonality with respect to weighted inner
    products. (Unsure whether the data-metric arc took any of it.)
26. **A "just works" default weight** (RD 37): ones "with an asterisk"; the zero block is "an open research
    question" (RD 38).
27. **Forward-only probing** (RD 70): "Leave it off this arc. Nice to have not need to have." (A T3Polynomial need,
    per `dev/OPEN_QUESTION_extension_surface.md`.)
28. **Shared sample vectors** (RD 10): the parked idea applies to T3Polynomial's main fit, whose samples repeat the
    same vectors at every input mode.
29. **The twin relation under damping** (RD 55): the frame's dots and the base point's dots are the same tangent
    vector; with damping "the statement is not exact; not examined".
30. **Estimates of length and coordinate scale** (O-14, RD 103): not shipped now; the example computes them inline.
31. **No frontend entry to the engine "for now"** (RD 105).
32. **Ambient transposes with jets** (O-43, RD 121): "no plan to add them". A deliberate gap; worth a line in the
    deferred ledger.
33. **Jets in several variables** (RD 114): RD 114 said "to be entered in the library's ledger of deferred items in
    the documentation slice"; RD 116 to 120 then brought it into the arc. Unsure whether a ledger line is still
    owed for what remains deferred (the fast algorithms, item 8).

**Unconfirmed points left by the log**
34. **`error_table`** (RD 122): Claude read "Agree with proposed names" as covering it, "to be confirmed". The name
    is in the code (`optimizers.py` l.557).
35. **The base-point arrow exception's wording** (RD 32, 34): recorded as the maintainer's convention ("I think
    so"), with Claude's wording of the exception marked as Claude's.
36. **The reach of 6.6** (RD 19, 22): that the merged-function pattern covers apply, entries, the transposes,
    `T3Tangent` and the uniform twins is "Claude's reading", "not in that message". (The backend `t3_probe` now calls the engine, checked; the
    rest not checked; never confirmed in his words in this log.)
37. **F17** (data-shaped weight; RD 11): "Not discussed". Probably overtaken by the data-metric arc's `full_weight`;
    unsure.
38. **The "Target decisions" tab of the Claude doc** is shorter than the file's notes in places; "known and left"
    (RD 63).

## 6. Story material

**Shape.** Six sittings over four days, much of it at night: 2026-11-14 evening; 11-15 02:32 to 05:53; 11-15
15:34 to 23:23; 11-16 00:03 to 04:46; 11-16 13:03 to 21:16; 11-17 01:51 to 16:26. From the reset (RD 12) to the
split (RD 94), 46 of 57 target rows were decided in four sittings totalling about 24 hours of clock time; the
Part 1 plan was written and reviewed in four rounds in about an hour (RD 96) and approved three hours later.

**Turning points.**
- *The first pause* (RD 11, 2026-11-14 22:19): "I feel like we are cutting corners here for expediency. Let's slow
  things down and plan everything right."
- *The diagnosis* (RD 12, 11-15 02:32), after "some hours of thought": "We are relying on preserving old behavior
  as a crutch, instead of doing the hard work of deciding what stays and what goes from first principles
  reasoning. This is a major and breaking change with a wide blast radius, there is no way around that, we must
  embrace it." And: "We are focusing too much on the sequencing of phases of the refactor (how we will get it
  done), before we have fully decided on the target (what we want to do)." His example was the jets: "Taylor
  coefficient is better. It should replace the derivatives ... If we designed the library from first principles
  knowing what we knew now, this is what we would have done." This produced `TARGET_DECISIONS.md`.
- *The mathematics came together* (RD 22 to 34): the tilde jet as a dual functional, the arrows on edges and
  cores, his picture of the residual. At the 05:53 pause: "Thanks for talking through this slowly; this has really
  clarified things for me. It's nice to see everything come together in a coherent mathematical framework."
- *The notation* (RD 55 to 57): from "what is the minimal information that identifies a variable?" to a table of
  diagrams to "This is excellent and further confirms that this notation is the right one. I want to lock in this
  new notation." An Opus agent given only the definitions page drew 21 diagrams, all right: the page was tested
  by whether a reader could use it.
- *The split* (RD 94): asked for with his mind "running out of metaphorical context".
- *Generalized jets* (RD 114 to 120, 11-17): at 02:35 jets in several variables were "not in this arc"; at 13:49 he
  proposed them, and at 13:58 he wanted the public interface generalized at once because this release is the time
  to break things. This also reversed his RD 17 ruling ("We are not supporting things like f(w + sp + tq)").

**Mistakes and corrections, and what was learned.**
- Claude's cost model of the order scan counted all contractions alike; separating the expensive one showed the
  library's existing scheme was right and Claude's recommended pair-table scan cost 2 to 7 times more (RD 47).
- After a context compaction the maintainer saw Claude reaching for the prototypes: "the prototype is just that;
  the way the code is written there may be what we are going for, or it may be something that was done for
  expediency" (RD 50). The library and its contributor notes became the reference.
- A false alarm about the tilde variables, caused by the word "seed": "This is making me worried that we somehow
  changed the probing algorithm in this proposal process" (RD 58); nothing had changed.
- Claude claimed eager scans recompile on every call; he asked whether the bodies are closures; they are not
  (RD 85).
- Claude introduced the groups `S` and `A` into a decided row "without raising it" (RD 112): "S should go", and the
  rule on new groups followed.
- Record slips: a commit whose message said more than it held (RD 44); an edit that replaced the wrong row (RD
  72); times written from memory, wrong by up to an hour (RD 97); a count of 20 that was 16 (RD 112).

**On state and design taste** (RD 83): "we are trying very hard to avoid state (a worthy goal) for an operation
that is fundamentally about state". On data (RD 87): "I am concerned about how the data is bundled with other
things at such a high level and so early in the program." On diagrams (RD 29): "Describing directionality with
respect to diagrams ... is immensely valuable to humans, even if there is the risk of misinterpreting or switching
it (as I have already done)." On the geometry singletons (RD 16): simpler ways "always ran into chains of mutual
contradiction".

**Agents.** Notation work: one diagram-drawing agent, one survey agent, an editor and a reviewer (two rounds), a
doc editor and a reviewer (Opus) (RD 57, 63). Part 1 plan: an Opus writer and reviewer, four rounds, 35 findings
(RD 96), and a revision round (RD 108, 109). Jet-group plan: an Opus writer and critic, three rounds (RD 121).
Implementation: an implementer and a reviewer per slice, Fable 5.2 at medium effort (RD 108, 110).

## 7. Doubts

1. **Dates.** The brief describes this log as running to about 2026-11-19; it ends at RD 122 on 2026-11-17 16:26
   (git agrees). The 2026-11-19 amendments for the generalized jets are in `TARGET_DECISIONS.md`, not here.
2. **The header is stale** (lines 1 to 18): see the inventory.
3. **Silent reversals inside the log.** Several entries were later reversed by other entries without a pointer back
   at the earlier entry: RD 4 (no order option; RD 50 marks it superseded only in other files), RD 6 (held as
   keywords) against RD 102 (`HeldVariables`), RD 7 points 2 and 4 against RD 65 and 67, RD 17 against RD 116 to
   119, RD 21 against RD 117 to 121, RD 84 against RD 87, RD 98 (`pp=None, order=0`) against RD 120, RD 113 (`A`
   kept) against the 11-19 amendment, RD 114 against RD 116. A reader taking any single entry as current can be
   misled. Only RD 53 and 54 carry "superseded by entry 57" notes.
4. **`held`: fixed slots or any object?** RD 102 makes the engine's `held` a fixed-slot `HeldVariables`; RD 109
   (O-29 to O-35, Claude's answers) says "`held` any object, jax-carriable when compiled". Probably the oracle
   protocol's `held` against the engine's, but the log does not say.
5. **Who decided RD 9's weighted least squares** ("Decided:", against review D22) is not recorded.
6. **RD 89's four documentation layers and the public reference module**: "Decided", proposer not named.
7. **RD 115 against the code**: one function with `kind` first, "three mathematical functions in one", is no longer
   the form (`backend/jets.py` has `probe_jet_to_dual_jet`, `apply_jet_to_dual_jet`, ...); the change belongs to a
   later arc outside this set (likely principle G3).
8. **RD 97 names against the code**: `jet_to_dual_jet` / `dual_jet_to_jet` do not exist under those names now;
   `J` is `P` in `GroupLengths` (M0). Later arcs, outside this set.
9. **RD 66 against Part 1**: the maintainer decided default (b); Part 1 runs (a). Recorded in `PART1_PLAN.md` as a
   Part 2 seam, not as a change of his decision.
10. **O-20** ("the backend divides; the frontend raises in safe mode", RD 106): the log does not say what is
    divided (probably the minibatch scale or a weight); see `TARGET_DECISIONS.md`.
11. **Blanket approvals** (RD 22, 97, 100, 109, 122) cover agent- or orchestrator-proposed content approved in one
    line, sometimes late at night. Per the brief these are the most likely places where a tentative "yes" became a
    fixed decision; the log itself records no later objection to them.
