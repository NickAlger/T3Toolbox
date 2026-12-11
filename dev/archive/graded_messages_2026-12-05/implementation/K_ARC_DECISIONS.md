# Decisions Claude made during the K slices, for discussion with the maintainer after the arc

The maintainer (2026-11-25): "The orchestrator is advised to use their judgement for decisions along the way, except
for big decisions or major unforseen problems which they can pause and talk to me about. The orchestrator logs all
decisions, and then after the entire arc is complete, discusses it with me." Each entry: the decision, the reason,
where it is recorded. Larger rulings are also in `LOG.md`. The design's decisions are not here: they are in
`PACKING_PLAN.md` §11 to §14, already ruled.

## The arc's start (2026-11-25)

1. **The agents' brief is a new page, `K_BRIEF.md`, read before `BRIEF.md`.** `BRIEF.md` is written for
   `PART1_PLAN.md`, names an older scratch folder, three planned pauses and 19 GB of disk, and tells the agents to
   decide nothing ("Issues: stop and report it. Do not decide it"). The maintainer's process asks for judgement, so
   `K_BRIEF.md` states the process in his words, gives the precedence rule, and replaces that paragraph: small choices
   are the agents', recorded; the cases that reach the orchestrator are listed.
2. **Every slice has a reviewed plan phase,** the small ones too (the M arc built M4 and M5 without a design review).
   His process says "each slice includes a plan phase".
3. **The orchestrator relays and rules; it does not edit the library or the tests.** `ORCHESTRATION.md` §2 step 4 had
   the orchestrator add a missing test itself. Here a gap goes back to the implementer ("approves … or sends it back
   for more work"; and the standing rule that the library changes only through the process).
4. **The plan phase's records:** `K<n>_DESIGN_NOTE.md`, `K<n>_DESIGN_REVIEW_r<k>.md`, `K<n>_DESIGN_RESPONSE_r<k>.md`,
   with the reviewer's verdict on the first line, as the build's reviews have it. The M arc had one design review and
   Claude's rulings in the log; with rounds "until the reviewer signs off", the rounds need numbers.
5. **The two agents start together.** The implementer orients and writes K0's design note; the reviewer orients at
   the same time and writes down its own view of K0's risks before it sees the note (a review not anchored on the
   note). Only the implementer may run the suite in that time (one `-v` run of the starting tree, the baseline of
   K0's per-test tally).
6. **The two planning commits (`1eda7fc8`, `b5125f76`) are pushed with K0's commit,** not before: they change `dev/`
   only, and a push starts both CI legs. *Overtaken the same day:* the maintainer asked for the push at once, so that
   the plan is safe on the remote; pushed as `5848e687`, with a third commit holding the arc's start records
   (`K_BRIEF.md`, this file, the log entry).
7. **Disk.** 8 GB are free (19 GB when `BRIEF.md` was written). The agents delete a gate's Sphinx output once it is
   read and keep kept logs gzipped. To raise with the maintainer if it falls further.

## K0, the plan phase (2026-11-25)

8. **The floor of two scan tests is lowered from 100 to 60** (`tests/test_contractions_interpreter.py:551`,
   `tests/test_contractions_sharding.py:102`: "the library holds more than 100 grouped subscripts"). After the
   deletion 86 remain (209 today; measured by both agents on their own simulated trees). The floor guards against a
   scan that silently finds nothing; every scanned string is still checked. A lowered assertion, so logged.
9. **The non-vacuity clause of `TestTransposeOutputHygiene` is replaced, not kept.** It asserted that the old seam
   left garbage in the padding; the engine returns zero there even with its exit mask removed (measured by both), so
   the clause cannot pass. In its place a negative control: with every engine mask removed, the zero-padding check
   fails on garbage-padded input.
10. **`sum_over_probes` stays in the tests after K0** (the plan's K0 says it "goes here", having measured it in
    deleted code only): it is a keyword of the test helper `tests/_derivative_data.py`, passed in about 60 test
    lines, and a label in a few others. Not renamed in a deletion slice. **For P17's list, by name.**
11. **The per-kind negative control for the uniform direction mask is deleted with the old kernel it tested.** In
    general position the engine has no such property (removing the direction masks leaves the real blocks unchanged,
    since every other operand is masked on entry); at TT slack the probe kind is pinned by `TestKpAtTTSlack`.
    **For K5: its design note adds the apply and entries cases of `TestKpAtTTSlack` first, against the engine as it
    then is, before it changes the masking** (the reviewer tried the parametrization: the harness is probe-shaped, so
    it is real work).
12. **Every docstring or comment that K0 rewrites has its new text in the design phase** (`k0/prose_edits.md`, before
    and after), reviewed with the note; a deleted comment needs only its lines. The maintainer: "comments are
    important … when in doubt, do the review."
13. **No permanent test with frozen export lists or name patterns for the deletion** (the implementer's proposal):
    K1 and K5 change those lists. At most one assertion that the deleted module cannot be found.
14. **K0 removes from `docs/api_reference.rst` the names of things that no longer exist** (the deleted module at
    `:130`, and six model factories at `:75-80` that P16 deleted and nobody removed: Sphinx is silent because
    `nitpicky` is off), where the removal leaves the text correct. Adding the new names is P19's. Strictly the six
    are outside K0; the file is edited anyway and the fix is of the same kind.
15. **K0's design note approved** after three rounds (`K0_DESIGN_REVIEW_r1.md` to `_r3.md`; NOT YET, NOT YET, SIGN
    OFF). With it: the rewritten `backend/fitting.py` module docstring keeps the factoring `J = 𝒥∘Π`,
    `Jᵀr = Π∘𝒥ᵀr` that the old one stated (my addition: it is what says why the oracle and the geometry are two
    halves), with `Π` named as `geometry.project` (the gauge projection on the manifold; on the corewise geometry the
    identity, or the per-group mean of tied factors: the reviewer's correction).
16. **One `-v` run of the suite may serve as both the gate's suite step and the tally's input** (the gate's own suite
    step is the same command with `-q`), to spare a second 40-minute run on a machine that holds one at a time.
17. **A second reviewer takes K0's build review** (and stays for K1). The first reviewer's context filled in the plan
    phase and it expected to hand over partway through the build review; a fresh one, oriented while the build runs
    and started from `K_REVIEWER_CARRYOVER.md`, avoids a handover in the middle of a review and has not watched the
    design being made. It writes its own tools and its own list of what the build review must establish
    (`k0/REVIEWER2_PLAN.md`). The maintainer (2026-11-25): "Don't worry about the token cost."

## K0, the build (2026-11-25)

18. **A third scan floor is lowered** (`tests/test_contractions_sharding.py:136`, `checked > 400`, to 150): the
    sweep checks 228 cases after the deletion, 930 before. The design missed it because the vocabulary floor fails
    first in the same test. Same kind as decision 8 (`checked` is a fixed function of the scanned vocabulary; the
    reviewer verified that the vocabulary floor already implies at least 122). The reviewer searched every count
    asserted against a literal in `tests/`: no fourth floor trips at K0. **For K5:** the call-site floor
    (`> 90`, 113 at K0) is the one the removal of the per-mode loops is most likely to reach.
    *Correction to decision 8:* the tests' own scan on the built tree gives 84 subscripts, not 86 (the 86 was a
    simulated tree that still held two dead scan bodies).
19. **K0's suite count rests on one `-v` run taken before the third floor's fix, plus that one file rerun** (1,881
    passed and 1 failed, then 4 passed in the fixed file: 1,882). Not rerun in full: the reviewer checked that the
    library was last written before the run started and that the only file written after it is the fixed test file,
    and ran that file on the final tree. Both CI legs run the final tree after the push.
20. **A second implementer takes K1** (the first one's context filled building K0; it finishes K0's three minor
    fixes). Started on its orientation and K1's design note while K0's fixes are made, with no test runs until K0 is
    committed.

## K1, the plan phase (2026-11-25)

21. **A third reviewer takes K1's design review.** The second reviewer, after K0's two build-review rounds, judged
    that K1's note, its rounds and its six part reviews would not fit its context and stopped before reading the note
    (no opinion given), at a clean point, as asked. Its tools are kept in `k0/reviewer2_tools/`, its view of K1's
    risks in `k1/REVIEWER_PRENOTES.md`, its handover in `K_REVIEWER_CARRYOVER.md`. Observed so far: a reviewer or an
    implementer lasts about one phase of a slice after its orientation (the orientation is the maintainer's
    instruction and is kept); rotations are planned at clean points, and each agent is asked after every turn how much
    room it has.
22. **`flat_draw(batch, batch_size)`**: the default draw loses its `oracle` argument, which nothing reads once the draw
    calls the batch (the plan's §4.3 moves `take` and `n_measurements` to the batch). A public backend signature, on
    this branch only (P16 introduced the oracle form; no release has it).
23. **The guards on a second batch arrive with the move of the kind, in K1's part 0, not in K4:** the frontend entries
    refuse a validation batch whose kind or order differs from the batch's, and `_frontend_draw` compares each drawn
    batch's kind and order with the full batch's. The plan's §4.3 lists them without a slice. Reason: before part 0
    a validation batch was read under the oracle's kind; after it, under its own, so without the guards the "pure
    refactor" would change a reading silently. (The reviewer found that a user's `draw=` receives only `rng`; what
    must agree is what it returns.)
24. **No sentinel default to make the old two-argument `LeastSquaresBatch(ww, y)` "fail on its kind"** (the plan's
    §2.4 says an old positional call fails on its kind; with two arguments Python refuses first, "missing
    'sample'"). The form exists only on this branch, it fails at once and loudly, and a default on `sample` would
    make the signature lie.
25. **The frontend re-exports the renamed helpers** (`t3toolbox.fitting`: the three metrics,
    `derivative_block_weight_to_taylor`, the two `prepare_*_derivative_data`, in place of `data_metric`,
    `blocks_to_weight`, `derivative_weight_to_taylor_weight`, `prepare_derivative_data`). The names are the plan's
    (§5); their place in the frontend follows that module's rule that a fit needs no import from the backend. It
    changes the frontend's public surface, so logged.
26. **K1's parts are amended** (the implementer's proposal, checked by the reviewer by experiment): each old name is
    deleted with its last library caller (the frontend re-exports four of `jets`' names, so deleting them in the
    `jets` part would stop `import t3toolbox`); one temporary line in the oracle, `full_weight=batch.weight`,
    between parts 2 and 4 (with it every weight is either refused by the new rule or read as before: the new rules are
    subsets of the old, with the same meaning, so no intermediate tree runs silently wrong); the translation of the
    old call form moves to part 4 with the batch's fields.
27. **Two audits by construction are part of K1's evidence** (the reviewer's findings): part 0 pairs every removed
    `LeastSquaresOracle(kind, order)` with the batch constructions it served (a wrong order passes every shape
    check); part 4 maps every removed `blocks_to_weight(...)` to a `block_weight=` and lists every `weight=` that
    became `full_weight=` (for apply and entries the wrong one of the two is legal and bitwise equal).
28. **A part of K1 is built only when its public docstrings are written in full and reviewed** (parts 0 and 1 for
    the design's sign-off; parts 2 to 5 before each is built). K0 had every rewritten text in the design phase; K1
    is too large to write every docstring twice, so the public contract is written first and the rest is reviewed
    with each part's build.
29. **For the maintainer at K2:** the plan's `check_probe_data` is documented for "y, a full weight, a residual", but
    `y` and a residual are exact on `W` and a full weight may be 1 there; a public full-weight checker (three, one
    per kind) is proposed. Public names the plan does not have. In K1 the batch's `check` uses a private helper.
30. **K1's design note approved** (revision 2; `K1_DESIGN_REVIEW_r1.md` NOT YET with no error in the design,
    `K1_DESIGN_REVIEW_r2.md` SIGN OFF), with round 2's five minor findings to be folded into the note before part 0 is
    built and checked with part 0's review, not in a third round: the audit of the kind and the order follows one
    level of test helper and lists what it cannot pair (11); part 1 takes over the rewrite of the tests that hand the
    dense reference a form it now refuses (12); the expected red of parts 2 and 3 is recorded per subtest, and part
    4's green run is named as the first check of the engine on cases hidden behind a red node (13); the backend
    `mc_sgd` and `adam` say that a draw's batch is not checked there (14); part 0's interim docstrings state part 0's
    rule for `y`, not the final one (15).
31. **K1 is built on the local side branch `k1-wip`**, one commit per reviewed part, squashed onto `graded-messages`
    when part 5's gate passes (as M2 and P16 were). The branch is pushed to the remote as a backup (the maintainer:
    the session ends at 03:00 CT and nothing should live only on the laptop); CI does not run on it.

## The maintainer's instructions during the arc

- **2026-11-25, on `typ.Any`:** "I have been skimming the code and see a lot of typ.Any's. Many of these are going
  to change to have clear types by the time this K slice arc is over. However, at the end of the arc (once all
  planned K slices are done) I would like to do an audit of typ.Any's in the sampling layer and downstream
  operations, and assess why they are there and see if we can make them strict on a case-by-case basis. Sometimes
  typ.Any may be unavoidable, but often it signals a sub-optimal design." **Done about it now** (Claude): the audit
  is on the list after K7 (`K_ORCHESTRATOR_HANDOFF.md` §1); from K1's part 0 on, each handover lists the `typ.Any`s
  left in the signatures its slice touched, with the reason for each (`K_BRIEF.md` §5), so the audit starts from a
  reasoned list and not from a grep. **The count at K0's tree** (`grep -c 'typ\.Any'`, annotations and the few
  mentions in prose alike): `sampling_definitions` 185, `backend/optimizers` 108, `jets` 47, `sampling_variables` 28,
  `backend/fitting` 28, `sampling_steps` 23, `t3toolbox/optimizers` 19, `data_preparation` 17, `t3toolbox/fitting` 10,
  `uniform_fitting` 6, `geometry` 5, `optimizer_display` 1; none in `probing`, `apply`, `entries`, `ut3_sampling`,
  `utv_sampling`; 492 in the library as a whole.
- **2026-11-25, the same day:** "sampling_definitions is exempt from the typ.Any audit" (the dense reference
  `backend/sampling_definitions.py`, 185 of the 492). The handovers' lists leave it out too.
- **2026-11-25:** "Don't worry about the token cost." The session ends at 03:00 CT on 2026-11-26 and is resumed later
  that day; everything is committed and pushed before it ends.

## K1, the build (2026-11-25 and 26)

32. **Part 0 approved and committed to `k1-wip`** (`K1_part0_HANDOVER.md`; `K1_part0_REVIEW_r1.md` SIGN OFF with five
    minor findings; `K1_part0_RESPONSE_r1.md`). The four fixes made after the sign-off (an aligned comment pair in a
    page, a blank line before a doctest, a test for an untested branch of `_require_draw`, the layout of one module
    docstring) were checked by Claude by a diff of the two diffs and by running what they touch, not by a second
    review round: the reviewer's context was three quarters used, and the changes are four small hunks.
33. **Prose is not re-flowed incidentally** (told to the implementer, written into its carry-over): where a part
    rewrites a sentence of a docstring, the lines that do not change stay byte for byte, so that the diff shows the
    change; a paragraph is re-wrapped only where an inserted sentence forces it. Cause: a wrapping script of the
    implementer's re-filled the `backend/fitting.py` module docstring (and, earlier, long lines already in the test
    files, which it reverted before the handover). The reviewer confirmed by text and token comparison that no other
    line moved. Found by Claude reading the library diff.
34. **Towards precise types, small departures from the approved signatures are the implementer's** (the maintainer's
    `typ.Any` rule): in part 0, `minibatch_scale: typ.Optional[typ.Union[float, NDArray]]` and two typed frontend
    helpers. The reviewer checked each is true under jit. For the audit after K7, noted by the reviewer: the batch's
    `sample`, `y` and weights could be `Union[Sequence[NDArray], NDArray, None]` today; left to K2's `PerSite`.
35. **A third implementer takes part 1** (the second one's context: the design, its two rounds, part 0 and its
    fixes), started on `K_IMPLEMENTER_CARRYOVER.md`; a fourth reviewer will take part 1's review from
    `K_REVIEWER_CARRYOVER.md`.
36. **Four points for part 1 passed to the implementer during its build**, from the fourth reviewer's own first look
    (made before any handover, with its own dense pins of the reference: 1,473 checks pass on the committed tree):
    the pin of `g` must not be a difference quotient of the reference's own `f` (the two share the weight's reading,
    so a misplaced block row would pass on both sides: the right-hand side is a loop over the dense arrays); the 15
    functions that read the weights through the seed need a law test each or named coverage; one engine-against-
    reference case with both weights (the one-weight engine takes `blocks_to_weight(b) * f`); the `block_weight`
    signature comment kept within 120 columns in the house form. None changes the design.
37. **Part 1 approved and committed to `k1-wip`** (`K1_part1_HANDOVER.md`; `K1_part1_REVIEW_r1.md` SIGN OFF, no blocking
    or should-fix finding). The suite's `-v` run was not repeated by the reviewer: it checked that the last library
    or test file was written before the run started (the check the two earlier slices each failed), ran the eight
    changed test files itself, and its own tally agrees.
38. **The reference's own tests stop using `jets.blocks_to_weight` to place a block table in part 2**, not in part 5
    (three expectations of `tests/test_sampling_definitions.py` and `Problem.data`). The reviewer found no
    correlation risk (the reference never calls it, and its reading is pinned without it), but a test of the
    independent reference should not lean on `jets`, and part 2 is where `Problem.data` stops feeding the engine.
39. **For part 2, from the reviewer:** the reference accepts a probe full weight whose modes disagree in their
    pattern of size-1 `W` axes (the plan puts that rule on the engine, the checkers and the batch), so the engine's
    refusal of such a weight cannot be checked against the reference: it is tested as a refusal on its own.
40. **Part 2's prose signed off after two rounds, before its build** (`K1_part2_PROSE_REVIEW_r1.md` NOT YET,
    `_r2.md` SIGN OFF). Two things the round settled that would otherwise have been found in the build: the dtype
    rule of the private metric core, stated as the definition (the result's dtype is the lowest floating precision of
    the data and every weight given, each cast to it; the draft left the data uncast, so a float32 weight against
    float64 data would have given float64 where today's metric gives float32, and the battery compares dtypes); and
    the layout of four rows of the engine's rule table whose new entry is wider than the shared column (the table's
    own overflow form, a continuation line; no other row moves, so the table keeps one layout).
41. **The session stops here (2026-11-26, 01:36 CT; the maintainer's limit is 03:00), at a part boundary**, not later: part 2 (the engine) with a fresh implementer could not reach a reviewed state in the time left, and a half-built engine is the worst thing to leave for a restart. Parts 0 and 1
    of K1 are on `k1-wip`, pushed; part 2 is not started. A resume pointer is on `graded-messages`
    (`K_ORCHESTRATOR_HANDOFF.md` §0), since a new session starts from that branch's `CLAUDE.md`. Tokens so far (Opus,
    from the agents' own counts): K0 about 2.0M; K1 so far about 3.6M (the design 1.0M, part 0 about 1.5M, part 1 and
    part 2's prose about 0.9M, the reviewers' orientations within those figures).

## The session resumed (2026-11-30, 23:48 CT)

The maintainer, on resuming: "We can continue the K slice arc now. I'm ambivalent about whether the full weight gets
public checkers. Probably good for completeness, but also it is small. You can use your judgement. The decisions are
fine." So entry 29 is Claude's to decide, in K2's design. He asked how many of the `typ.Any`s are new to the refactor
and how many were there before it; the answer, for the audit after K7:

- **Measured on `k1-wip` at `c0172056` against the branch's base `c96b19db`** (`main`, three `dev/` commits after
  `v2026.5.0`), counting lines that contain `typ.Any` (annotations, with a few mentions in prose), and reading
  `git blame -w c96b19db..HEAD` for which of today's lines are unchanged since the base.
- **The library: 153 lines at the base, 532 now.** Without the exempt dense reference (`sampling_definitions`, 227, a
  new file): **305 now, of which 63 are lines unchanged since the base and 242 are new or rewritten in the refactor.**
- By module (base, now, unchanged, new): `backend/optimizers` 63, 108, 35, 73; `backend/jets` (new file) 0, 47, 0,
  47; `backend/sampling_variables` (new) 0, 28, 0, 28; `backend/fitting` 3, 26, 0, 26; `backend/sampling_steps` (new)
  0, 23, 0, 23; `t3toolbox/optimizers` 34, 19, 6, 13; `backend/data_preparation` (new) 0, 17, 0, 17;
  `t3toolbox/fitting` 22, 10, 1, 9; `backend/uniform_fitting` 8, 6, 2, 4; `backend/contractions` 0, 1, 0, 1;
  `backend/optimizer_display` 2, 1, 0, 1. Untouched by the refactor: `uniform_padded_frames` 6, `geometry` 5,
  `padded_frames` 3, `common` 2, `fv_operations` 1, the two frame-variations frontends 1 each. The deleted
  `sampling_derivatives` had 2.
- Reading it: the refactor did not inherit this debt, it made most of it. Four of the five new sampling modules and
  the rewritten fitting layer carry 150 of the 242; the two optimizer modules 86, where the frontend's count fell
  (34 to 19) and the backend's rose (63 to 108) as the oracle's and the batch's duck typing arrived. A line counted
  as "new" may be an old annotation moved or re-wrapped; blame cannot tell.

Disk: 19 GB free now (8 GB when the session stopped).
42. **A fourth implementer builds part 2 and a fifth reviewer prepares for it** (the session's restart ended the
    earlier agents; both of the last pair were at three quarters of their context anyway). As before, the reviewer
    orients while the implementer builds and writes its own checks first.
43. **Three points for part 2 passed to the implementer during its build**, from the fifth reviewer's preparation: the
    structural checks come before the packing (today a ragged probe object on a uniform frame is packed first, so
    modes that disagree would be refused by the packer's message, not the engine's); the block weight is annotated
    `typ.Optional[typ.Union[NDArray, float]]`, not `typ.Any`; and what is red between parts 2 and 4 outside the suite
    (the probe derivative fits of one page's doctests and of three examples) is recorded by a run with its cause.
    **For K5** (the reviewer's measurement): the engine casts before it masks, so a full weight whose padding holds a
    value finite in float64 and infinite in float32 (`1e200`) gives `nan` on a float32 frame today; "the padding of
    data may hold anything" needs the selection to come before the cast, or to be done on the uncast array.
44. **Part 2's review is finished by a sixth reviewer** (the fifth ran out of context after its dense pins, refusal
    table, dtype matrix, text check and the red's prediction and repair run, all passing, and before its battery
    rerun, its check of the bridge through the oracle and its mutations: `K1_part2_REVIEW_r1.md`, verdict NOT YET,
    review incomplete, one minor finding). The successor orients, reruns the pins itself, does the three checks and
    reads the diff fresh. Nothing is signed off on the strength of an unfinished review.
45. **`data_metric` is not routed through the new private core `_metric` in part 2** (the implementer's choice,
    confirmed): it is the old metric the battery compares with, and it is deleted in part 5. So `_metric`'s texts
    must not claim to be "the only place" where the weights are squared until that is true: they say what holds
    after part 2, and the sentence returns in the part that makes it true. The general rule, applied since K0: a
    docstring describes the tree of its own part.
46. **While its review is being finished, part 2's working tree is backed up on the remote without a commit on the
    branch** (a `git stash create` object pushed to `k1-part2-unreviewed`), so that the reviewer's `git diff HEAD`
    stays the part's diff.
47. **In part 3 the old `data_metric` is routed through `_metric` and `_omega_squared` goes** (the fifth implementer's
    proposal; it refines entry 45, which held for part 2 only). Then "the one place where the weights are squared and
    multiplied" is true from part 3, with the dense reference named as the deliberate exception. Condition:
    `data_metric` stays bitwise equal, dtype included, to the old tree's on the battery's rows and the dtype matrix.
48. **Two small changes of behaviour in `prepare_*_derivative_data`, accepted and to be recorded as departures:** the
    `k!` table returned when no block weight is given is a fresh, writable array (today a read-only `broadcast_to`
    view); its precision is the lowest among `y`'s arrays (today's code reads mode 0 only: a ragged `y` whose modes
    differ in precision gets another dtype).
49. **Docstrings found false while part 3's prose was written, and where each is fixed:** the batch's class docstring
    on `y`'s size-1 `W` axes (false since part 2) and `check`'s: in part 3, not by reopening part 2 (the branch is
    squashed; the sentence is stale between the two parts); `check_sample`'s, `check_data`'s and `check_weight`'s "no
    backend function calls it" (false since part 0, when the batch's `check` began to call them): in part 3.
    `docs/contributor/signature_style.md` shows `data_metric`'s signature as an example: for part 5's prose round.
    Each was found by a fresh agent reading its predecessor's work as a first reviewer, which is now part of every
    hand-over between implementers.
50. **Part 2 approved and committed to `k1-wip`** (`K1_part2_HANDOVER.md`; `K1_part2_REVIEW_r1.md`, incomplete, by the
    fifth reviewer; `K1_part2_RESPONSE_r1.md`; `K1_part2_REVIEW_r2.md` SIGN OFF by the sixth, who reran the fifth's
    tools itself, did the three checks left, and read the diff fresh). Its three minor findings are **carried into
    part 3's build as its first step, reviewed with it**, not fixed in a third round of part 2: `_weighted_sum`'s
    "the library's one place" (to point at `_metric`, whose text part 3 makes true); the engine's and
    `computed_names`' `block_weight` annotated `Optional[Union[NDArray, float]]` (the engine takes a number for
    entries); two gaps in the anchor test file (`r_block_sumsq` not compared in `TestAgainstTheReference`; `y`'s
    uniform mask never tested without a masked full weight beside it), each caught elsewhere in the suite today.
    **For part 3's tests:** a mutant that takes `_metric`'s dtype from the data alone cannot show through the engine
    (which casts every input first); the public metrics' tests must catch it.
51. **Part 3's prose, round 1: NOT YET on two text findings** (`K1_part3_PROSE_REVIEW_r1.md`); ruled: (a) the caution
    on a relative full weight gets back the condition the plan's §2.2 has and the draft lost (computed on the Taylor
    data and passed beside the `k!` table it weighs slot `k` by `k!` more; computed on the derivative data it gives
    the derivatives' relative misfit), and "a full weight is the same in both coordinates" becomes "a full weight
    chosen for the derivative residuals is passed as it is"; (b) sentences that tell the reader to pass a block weight
    "to the fit" stay as the final text, with one marked transitional sentence saying that on part 3's tree a block
    weight reaches a fit only through the old `blocks_to_weight`, which part 4 deletes: the tree is honest at each
    part at the cost of one sentence, and nothing is written twice; (c) `derivative_block_weight_to_taylor` does not
    promise to refuse a weight of the type of `z`: it checks shapes only (the price of the one kind-free function the
    plan's §12.2 chose); (d) entry 50's edit of `_weighted_sum`'s sentence is dropped: the sentence is true once
    `_metric`'s text names the dense reference as the exception.
52. **Part 3's prose signed off after two rounds** (`K1_part3_PROSE_REVIEW_r2.md`); the build starts from
    `k1/prose_edits.md` §2. The fifth implementer builds the library code and the tests (it holds a working prototype
    of part 3's functions from the prose round); if its context does not carry the evidence (the suite, the red
    record, the battery, the mutations), a successor produces it from the carry-over. A seventh reviewer orients
    during the build for its review.
53. **Two rulings on what part 3's texts left open** (found by the seventh reviewer's preparation): the inverse
    dual-jet converters follow the metric's dtype rule (an integer dual jet with no weight gives the default float,
    where the old pair kept an integer: one rule for everything that applies or undoes `M`; a recorded departure);
    `derivative_block_weight_to_taylor(order, None)` raises a `TypeError` (at `order = ()` a `None` would pass the
    rank check). And two for the evidence: P3-1's bitwise condition is shown by the dtype matrix and a direct
    old-module-against-new comparison, since the battery has no direct `data_metric` or `prepare_*` row; Sphinx with
    `-W` is run in part 3's evidence, not left to part 5's gate. **For K3 or K7** (the reviewer's observation): a
    tuple given as apply data raises a `TypeError` in the new metrics and a `ValueError` in `check_data` and the
    engine; one rule for the exception type of a wrong container is wanted across the layer.
54. **Part 3's last evidence runs are made by its reviewer, not by a new implementer.** The fifth implementer built
    the library and the tests, ran the targeted tests, the dtype matrix, the old-against-new comparison of
    `data_metric` and nine mutations, and stopped before the suite run because its context could not have examined
    the result. The runs that are left (the `-v` suite and its red against part 2's, the doctests, the pages, the
    examples, Sphinx, the two audits) are ones the reviewer would check anyway and has tools prepared for, so it
    makes them and keeps the logs. A run is evidence whoever starts it; what is not delegated is the judgement, and
    the reviewer's judgement of the code does not rest on the implementer's account.
55. **A sixth implementer writes part 4's prose while part 3 is reviewed** (no test runs, no library change), and
    fixes part 3's findings if the review has any, since part 3's implementer is gone. Part 4's prose must hold the
    account of how each recorded cause of the red since part 2 turns green.
56. **Part 3's review, round 1, is incomplete (the seventh reviewer's context ran out during the suite run), and an
    eighth reviewer finishes it** (`K1_part3_REVIEW_r1.md`: NOT YET, incomplete; one should-fix finding, five minor;
    its dense model, 3,337 checks, its 1,385 refusal and dtype checks and the battery all pass on the built tree).
    The detached suite and gate runs it started are **left running** rather than killed: they are the only suite run
    of this tree, the tree is not edited until they end, and the successor reads their logs. The fixes of the
    findings go in after the runs end, by the sixth implementer; the suite log is then of the tree before the fixes,
    and the fixes are checked by the files they touch.
    **What the rotations have taught, applied from here:** an agent that orients, prepares its own tools and then
    reviews a large part runs out near the end of the review, and the end is where the long runs are. So a reviewer
    starts its long runs first, detached, and does its static checks while they run; and whoever cannot finish says
    so before starting something it cannot examine (both of the last two did, which is why nothing was signed off on
    an unfinished check).
57. **The gate's pages step hides failures on a red tree, and is changed** (found by the sixth implementer):
    `python -m doctest a b c` returns at the first file with a failure, so the pages after it are never run. On a
    green tree the step is sound (it passes only if every page ran), and CI's identical step is too; but the red
    record of part 2 outside the suite is incomplete (`docs/numerical_contracts.md` has been red since part 2,
    unrecorded). `run_gate.sh` runs each page on its own from now on, and the pages' red is retaken page by page.
    CI's workflow is left as it is (red is red there); **for the maintainer's attention after the arc:** a failing
    page in CI hides later failing pages in the same run.
58. **Part 4's prose, the implementer's decisions accepted:** the six two-weight names are re-exported from
    `t3toolbox.fitting` in part 4, not part 5 (the two page doctests that build a weighted batch are then written
    once in their final form; part 5 only removes the four old names); the oracle's helper for `<y, M y>` and
    `y_block_sumsq` checks `y` and the full weight by the engine's rule before it broadcasts (a query for
    `y_block_sumsq` alone never reaches the engine, and without the check a `y` with a sample axis of 1 would be
    counted once per sample, silently: the case a test relies on today); `ω` stays in the texts as the product of the
    two weights.
59. **Part 3's findings are fixed by the sixth implementer** (part 3's own is gone), with the should-fix one treated
    as a class: every public function of part 3 is checked for returning its input or a view of it where the
    docstring promises a new array. Part 4's build then goes to a seventh implementer.
60. **Aliasing in part 3's functions: fixed where a text promises a new array, stated where it does not.** The
    should-fix finding (with no jets the block weight returned by `derivative_block_weight_to_taylor` and the two
    `prepare_*` is the caller's own array, integer dtype kept) is fixed for the block weight only. Two inherited
    aliases that no text promises against stay as behaviour (with nothing to apply, the metrics return `r` itself and
    the converters a view; at `order = ()` the `prepare_*` give back the caller's `y`), since copying unchanged data
    costs memory for nothing; each docstring gains one sentence saying so ("copy before writing into it"), and tests
    pin both. The eighth reviewer measured the class on numpy and jax across the edge cases before the ruling.
61. **The pages' red, retaken page by page on part 3's tree** (`k1/part3_pages_by_page.txt`, by the changed
    `run_gate.sh`): two pages, `fitting_and_optimization.md` (35 examples) and `numerical_contracts.md` (9), both
    since part 2. Part 4 turns both green.
62. **The builder of part 4 reads the prose before building it** (a seventh implementer, with a build plan,
    `K1_part4_BUILD_PLAN.md`), and its reading changed the design of the oracle's helper in two places, both
    accepted: (a) the helper checks the block weight too, by the engine's reader (a query for `y_block_sumsq` alone
    never reaches the engine, and `_metric` left-aligns whatever table it is given: a `(d,)` table at `order = (2,)`
    was accepted silently on the prototype); (b) `jets._check_of_type_of_z` is split into a shape reader and one
    private rule core that takes the expected shapes, so that the helper can check against shapes read off the frame
    and check before it packs (the old function reads its widths off the sample, which on a uniform frame may be
    packed while `y` is ragged: a mode wider than its `N_i` and within `N` would have passed). The general rule now
    stated in the texts: **the rule of `y` and the weights is enforced wherever the object is read without the
    engine**, by the same reader.
63. **The battery's rounding rule never matched its keys** (found by the same reading: the tags are not substrings
    of the keys, so rows meant to be compared to rounding were compared bitwise; the error was on the strict side, so
    nothing passed that should not have). The matcher is fixed in part 4 and the handover lists the keys per class.
    The slow tier is run in part 4, the first tree since part 1 where the weighted and derivative fits run.
64. **The engine's own checkers of `y` and the full weight are left as a second statement of the rule in K1.** Part
    4's private rule core in `jets` (`_check_against_z`) could serve them without a new import, but it would change
    the engine's messages, which tests match, in a part that does not touch the engine. **For K2, K3 and K5:** the
    rule "a size of 1 only on a stack axis" should end in one place (K2 adds the public checkers on plain arguments,
    K3 replaces the old ones, K5 rewrites the engine's reading of the forms); the design note of the slice that
    removes the duplicate says so.
65. **Part 3's review, round 2 (the eighth reviewer): the fixes are right, NOT YET on tests only**
    (`K1_part3_REVIEW_r2.md`): three of its 35 mutants survive the part's own tests, though the code is right in all
    three (the full weight's rank check; the minibatch scale's refusal; the inverse converters' division when only a
    full weight is given). The first would let a full weight of the jets' shape be read along the edge where sizes
    coincide if the check were ever lost. Three test cells are added by the seventh implementer before part 3 is
    committed. The reviewer chose to run the whole suite again on the fixed tree: the same 172 red nodes, five new
    green tests.
66. **Accepted by name: the weights audit's remaining FAIL on part 3 (four entries).** All four sites pass the block
    table as the new functions' required third positional argument; the audit pairs only `block_weight=` keywords.
    It is the audit's limit, read by two reviewers; no site changes.
67. **"The result may be the input itself or a view of it"**, not "is" (the nine alias sentences of entry 60): on
    jax the converters return new arrays, so "is" over-claims.
68. **Part 4's list of sites is produced by a scan, not written by hand** (`k1/part4_sites.py`): the hand-written
    list of test files was found incomplete three times (by the prose's author, by the builder, by the reviewer:
    last, 22 harness calls with `weight=` in seven files and a `getattr(pb, 'weight')` in a green test, which a
    rename would have turned into a silent default). The build's last check is that the scan finds nothing left.
69. **Part 3 approved and committed to `k1-wip`** (`K1_part3_HANDOVER.md`; reviews `K1_part3_REVIEW_r1.md` (the
    seventh reviewer, incomplete), `_r2.md` (the eighth: the fixes right, NOT YET on three missing test cells),
    `_r3.md` SIGN OFF; responses `_r1.md`, `_r2.md`). Built by the fifth implementer, fixed by the sixth and the
    seventh.
70. **Part 4's prose is approved for the build on the eighth reviewer's round 2** (`K1_part4_PROSE_REVIEW_r2.md`: all
    six findings of round 1 resolved, ruling 62 checked and found sound; NOT YET on one sentence, with its
    replacement written out), **with that sentence replaced as the review gives it**: the helper chooses the shapes
    it checks against by the frame's layout, not by the object's form (on a ragged frame the engine reads even a
    single mode-leading `y` mode by mode against `N_i`, and a ragged frame has no `N`; as drafted a padded `y` on a
    ragged frame would have passed a query for `y_block_sumsq` alone). No third round by a reviewer out of context:
    the ninth reviewer, who is reading the prose to prepare for the build review, confirms the sentence, and the
    scan's keep-table keyed by (file, name) instead of by name alone.
71. **Part 4's build is handed from the seventh implementer to an eighth at the end of its step 4** (the library, the
    translation, the two pages and the harness built, the module doctests passing with outputs from real runs, the
    helper's sums checked against loops and its refusals by hand; the tests that use the batch still red by design;
    no suite run on this tree). The eighth converts the tests and produces the evidence. The working tree is backed
    up on the remote as `k1-part4-wip` (not a commit on `k1-wip`), so that `git diff HEAD` stays part 4's diff.
72. **Three points for part 4 passed to the builder from the ninth reviewer's preparation** (its own record of what
    every fit computed before K1: 13,246 arrays; its own loops for the oracle's sums and the batch's methods): (a)
    the old call form now runs a packed probe dataset on a uniform `x0` that the branch refused before part 4 (the
    build unpacks it first; bitwise the ragged run): pinned by a test and listed as a change of behaviour; (b) a test
    the prose listed, a finite `f_resolution` with `inf` in a packed full weight's padding, cannot hold in part 4
    (the engine masks the full weight by a product until K5): what part 4 delivers and tests is that the oracle's own
    two sums are finite with junk in either padding; (c) a weight written out to `z`'s shape is not always bitwise
    the broadcast one (an apply `Jp_norm_sq` moves by 1e-16 in the engine's reduction): such rows are in the
    battery's rounding class, by name and count.

## The maintainer's instructions during the arc (continued)

- **2026-12-01, the name of the form-preserving type: `RaggedOrPackedArrays`** (the plan's `PerSite`, to be added in
  K2). He asked to see the proposed definition (`PerSite = typ.TypeVar('PerSite', typ.Tuple[NDArray, ...],
  NDArray)`), and then: "The concept is good but the name is opaque (to me, at least). It will be used in many places
  so we need to think through the name more; the user of the function needs to be able to look at the type and
  understand immediately that it is a sequential collection of arrays per site, which can be either a sequence of
  individual arrays, or one stacked supercore." His own candidates: `ArrayStack`, `PerSiteCores`, `StackedCores`,
  `PerSiteArrays`, `SiteArrays`, `ArraysOrSupercore` (his lean, "though it is very long and inelegant"). Claude's
  reasoning: the type is used for sample vectors and data of the type of `z` as well as for cores, so a name with
  "cores" or "supercore" is wrong on the two user-facing functions (`affine_jet`, `probe_data_metric`); "stack"
  already has three meanings in the library; the two forms have names, "ragged" and "packed", which K2's `form_of`
  returns; recommended `RaggedOrPacked`, with `SiteArrays` second. **His ruling: `RaggedOrPackedArrays`** (the forms
  and the content both). Recorded in `PACKING_PLAN.md` §3.3 and `K_BRIEF.md` §5. Nothing built uses the old name
  (none in `t3toolbox/`, `tests/`, `docs/`, `examples/`); the records of K1 that say "until K2's `PerSite`" are left
  as written.
- **2026-12-01, later the same day: "Changed my mind. Go with RaggedOrPacked."** The name is **`RaggedOrPacked`**
  (`RaggedOrPacked = typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)`); the entry above records
  how it was arrived at and the name he held for an hour. `PACKING_PLAN.md` §3.3 and `K_BRIEF.md` §5 say
  `RaggedOrPacked`.
- **Open with the maintainer, raised 2026-12-01, not yet answered:** a second, plain alias for objects that hold
  either form without returning it (the batch's `sample`, `y`, `full_weight`; the engine's arguments), for instance
  `typ.Union[typ.Sequence[NDArray], NDArray]` under a name of its own. Without it most of the `typ.Any`s that K1
  defers "to K2" have no type to become. To be put in K2's design with the name as an open point, unless he prefers
  to settle it in the `typ.Any` audit after K7.
73. **Correction to entry 72 (a): the packed old-form probe dataset on a uniform `x0` is restored behaviour, not new
    behaviour.** The ninth reviewer ran the release itself (`git archive v2026.5.0`): 2026.5.0 accepts it and gives the
    ragged dataset's numbers bitwise. Only this branch refused it, from the refactor's P16 to K1's part 3. Part 4's
    handover and one test docstring said "refused by 2026.5.0" and proposed a release-notes line; both are corrected
    and no line is due. (To the maintainer the claim had been reported as unchecked.) **Noted for P17**, which
    removes the translation: a regression of the old call form introduced inside this refactor went unseen by the 19
    pins taken before P16, because none of them uses packed data.
74. **Part 4's review, round 1 (the ninth reviewer): the code is right; NOT YET on the false account above and on a
    case nothing tests** (`K1_part4_REVIEW_r1.md`): with no weight the translation gives a derivative kind the `k!`
    table as its block weight, and a mutant passing `None` survives every test, since every no-weight derivative case
    is at order 0 or 1, where `k! = 1`; at order 2 it changes the losses by 60%. An order-2 case is added, its number
    taken from the tree before K1. Also added: a stacked harness fit with a full weight (the one property tested
    before K1 that part 4's conversion left untested).
75. **Part 4 approved and committed to `k1-wip`** (`K1_part4_HANDOVER.md`; `K1_part4_REVIEW_r1.md` NOT YET on a false
    account and a missing test, `K1_part4_RESPONSE_r1.md`, `K1_part4_REVIEW_r2.md` SIGN OFF). Built by the seventh
    and the eighth implementer, reviewed by the ninth reviewer against its own record of the tree before K1. The
    branch is green again for the first time since part 1.
76. **Part 5's prose and plan are written by a ninth implementer and built by a tenth** (`k1/prose_edits.md` §9,
    `K1_part5_PLAN.md`; the scan `k1/part5_sites.py`: 233 sites; a table of the `typ.Any`s on the headers K1
    touched, `k1/any_table.py`: 83). Its decisions, accepted subject to the prose review: the transposes' docstrings
    name `batch.data_metric(r)` and the kind's metric by name (the full five-argument call would have pushed 22 lines
    past 120 columns); `_taylor_weight` folds into `_taylor_block_weight`, its one caller left; the tests are
    re-based while the old functions still exist, then the functions go; tests whose property still holds are
    re-based, not deleted (11 test functions go with their subject); `docs/contributor/signature_style.md`'s example
    signature becomes `probing.t3_probe_corewise_transpose` (the page showed `data_metric`'s). `ω` in two lines of
    `t3toolbox/fitting.py` is left to P19 (correct if read as the product of the two weights, which the backend
    defines).
77. **Part 5 tightens the `typ.Any`s that K1 itself wrote where a precise type exists today** (Claude, reading the
    table of 83). Several signatures new in K1 took `order: typ.Any` (it is `typ.Tuple[int, ...]`) or annotated a
    single array or a number as `typ.Any`, mostly private helpers of `backend/jets.py` generated in part 3. The
    maintainer's rule was applied to the public signatures part by part and missed on the private ones. Annotations
    only. After part 5 a `typ.Any` on a signature K1 touched has one of three reasons, stated in the handover's
    table: an object in two forms (waiting for `RaggedOrPacked` or the union alias); duck-typed by design; a
    pytree of the caller's; or it predates K1.
78. **K1 read as one change, by the tenth reviewer, before part 5 is built** (nine reviewers had each seen a part).
    What it established on `ff31188e`: the public surface is the plan's (the ten new functions of `jets` with the
    plan's argument order; the batch and the fieldless oracle; `pack_batch(batch, N=None)`; the only public change
    the plan does not have is `flat_draw(batch, batch_size)`, entry 22); the rule "a size of 1 only on a stack axis"
    gives the same verdict, exception type included, in the five places that enforce it (1,308 cases: the engine on
    both layouts, `check_data`, the batch's `check`, the oracle's sums-only path, the dense reference); K1 added no
    slice or part name to `t3toolbox/` or `docs/` and left no unused import; K1's test files pass on the Python 3.9
    floor environment (207 tests in nine files; all 58 modules import). Findings for part 5 are with its prose
    review. **Added to entry 64 (for the slice that removes the duplicate):** the block weight's rule is also stated
    twice, in `sampling_variables._check_block_weight` and `jets._read_block_weight`, both new in K1. **For K2:**
    eight texts name `unpack_vectors(packed, mode_sizes)` while the function's parameter is `unpacking_shape` until
    K2 moves and renames it. **Recorded, not changed:** the batch's `take` does not itself refuse a `y` with a sample
    axis of 1 (the engine, the oracle's sums and `check` do). **Ruled:** the phrase "a later slice ends it" in
    `backend/fitting.py` goes in part 5 (no reference to the build in a library text).
79. **Part 5's builder read the plan before building and its points are accepted** (`K1_part5_BUILD_NOTES.md`): two
    re-based assertions were not independent of the function under test (the prepared derivative data checked
    against `derivatives_to_taylor`, which shares its scaling helper; a misfit with the library's metric on both
    sides): both get an index loop on one side, since a re-base is the moment to remove a circular oracle; a
    property that would have been lost with a deleted test class ("a weight never grows `r`") gets two refusal rows;
    each re-based test is witnessed once against the old function while it still exists (a plugin that recomputes
    every call of a new function with the old one and classes it bitwise, rounding or old-refused). **`typ.Any`:** 16
    of the 83 on K1's signatures become precise (83 to 67), the three of `_prepare_derivative_data` included (a
    `Union` of the two kinds' types: a sequence for probe, one array for apply; it does not wait for
    `RaggedOrPacked`). `docs/contributor/signature_style.md`'s sentences follow its new example; the library's
    signature is not changed to fit the page.
80. **Part 5's prose and plan approved for the build on one review round** (`K1_part5_PROSE_REVIEW_r1.md`: NOT YET on
    four should-fix findings; the texts themselves verbatim and accurate). Three of the four were already settled
    with the builder (the phrase "a later slice ends it"; the refusal rows for "a weight never grows `r`"; the
    `typ.Any` table); the fourth is seven items missing from the final list of what K1 leaves to later slices, which
    the builder adds. No second prose round: the build review checks them. **For P19, from the review:** of what K1
    changed, nothing was in a release except `flat_draw` (2026.5.0 has no `jets` module, no batch, no oracle), so the
    upgrade note is about the old call form and `flat_draw`, not about the names K1 added and removed; and the `ω`
    sites to reword are also in `backend/geometry.py` and `t3toolbox/optimizers.py`.
81. **Part 5's review left one run undone (the floor environment), and the orchestrator made it** with the reviewer's
    own script, on the reviewer's snapshot of the built tree (checked identical to the working tree), the heavy
    files last and with a longer time limit: all 34 test files K1 changed pass on `tttt` (Python 3.9, numpy 1.22,
    jax 0.4.30), serially (`k1/part5_floor_tttt.txt`). A mechanical run with a pass or fail result, and the only thing
    between the review and its verdict ("If the floor runs pass, the verdict becomes SIGN OFF",
    `K1_part5_REVIEW_r1.md`); an eleventh reviewer would have needed an orientation to press the same button. CI's
    floor leg (numpy 1.26) is read after the push as always.
82. **Part 5 approved and committed; K1 approved as a whole and squashed onto `graded-messages`.** The reviewer's
    two minor findings were about the handover's wording (the display refuses another kind or jet shape, not "block
    shape"; the eight entries of the whole-K1 audit of the kind and the order are not part 0's but later parts'
    rewrites, each read): corrected in the handover by the orchestrator, marked as corrections, since the builder's
    context was spent. The squash's message is drawn from the handover's "K1 as a whole", with those corrections.
83. **K1 in numbers, for the discussion after the arc.** Six parts on a side branch; ten implementers and ten
    reviewers (an agent lasted about one part after its orientation); every part with its public texts written and
    reviewed before it was built, from part 2 on. What the reviews found that the tests of the day did not: a dtype
    rule that would have changed float64 data to float32 under a float32 block weight; an oracle path that never
    reaches the engine and would have applied a block table of the wrong shape, or counted a shared `y` once per
    sample, silently (found in the design of part 4 by its builder and its reviewer independently); a returned
    block weight that aliased the caller's array; a regression of the released old call form that the branch had
    carried since P16 (packed probe data on a uniform start), unseen by the 19 pins taken before P16; a translation
    case (no weight at order 2) that no test covered and a mutant survived; the gate's pages step stopping at the
    first failing page. What kept holding: the reviewers' own dense models written before they saw a build, and
    three independent records of the numbers before K1.

## K2, the plan phase (2026-12-01)

84. **K2 starts with a fresh pair while K1's CI runs** (it came back green on both legs). The design note must settle
    what K1 handed over: the full weight's public checkers; where the shape rule lives so that it is stated once;
    whether Sphinx builds with the `RaggedOrPacked` `TypeVar` (by a trial build); and, for the maintainer, the union
    alias for objects held in either form. As in K1, the new module's public texts are written in full in the design
    phase, and site lists are scans.
85. **K2's design, round 1 (NOT YET, no blocking finding), ruled:** (a) **three public full-weight checkers**,
    `check_{probe,apply,entries}_full_weight`, beside the data checkers, which are `y`'s and say so (entry 29, left
    to Claude by the maintainer); no public checker for a held `c`, `r` or `z`, nor for the block weight. (b) **The
    rule core `jets._check_against_z` moves into `backend/packing.py` in K2, verbatim** (the implementer's proposal;
    the reviewer came with the opposite view and withdrew it after checking the prototype: no message changes, one
    pinned import changes, the engine untouched): the rule is then in two places, the core and the engine, and the
    old and new checkers cannot drift apart; the engine's statement and the block weight's pair remain for K5; the
    core's acceptance of a mode-leading array on the ragged side goes in K3. This settles entry 64 for K2. (c)
    **One rule of exception types for the sampling layer** (it settles entries 53 and 78): a wrong container is a
    `TypeError`; a wrong count, shape, size or dtype a `ValueError`. K2's module follows it, `affine_jet`'s
    mixed-form refusal with it; K3 carries it to the old checkers' callers. (d) **Parameter names:** `y` and
    `full_weight` for the checkers' first argument (named for what they check); `vectors` stays in `pack_vectors`
    and `check_vectors` (the plan's), and `sample` is the data checkers' second argument: one object, one name in a
    module (the implementer had proposed `ww`). (e) `ut3_operations` re-exports the two packers until K5; the
    `TypeVar`'s constraint stays `Tuple` though a list is accepted at run time. (f) The checkers require arrays as
    members (an object with a `.shape` attribute that is not its array's passed three of them: the plan's critic's
    trap E5).
86. **The union alias: the count is about 20, not 35** (the reviewer's correction: the 15 on the engine's steps take
    `RaggedOrPacked`, since a step's per-mode arguments share one form and its result is in it). Put to the
    maintainer with the first count and corrected. **Until he answers, K2 defines no alias** (annotation only;
    adding it later costs nothing).
87. **For P19's upgrade note:** `ut3_operations.pack_vectors` and `unpack_vectors` were public in 2026.5.0; their
    renamed parameter (`mode_sizes`), their stricter refusals (too few widths, a width above `N`, a negative width,
    `N` below the largest width) and their deletion in K5 are changes to released names.
88. **K2's builder read the design and the drafted module before building, and its points are accepted**
    (`K2_BUILD_NOTES.md`; its attack script, 112 cases, 110 as expected). (a) For an object that is neither form (a
    generator, `None`, a scalar), eight public functions let `form_of`'s own error through, so a user who called
    `check_vectors` read about a function they never called: a private reader returns the form or nothing and each
    caller raises its own message. (b) No mode at all raised an `IndexError` in two checkers: a `ValueError`. (c) The
    move of the rule core is shown verbatim by a witness of the messages (the rule tables' cases through
    `check_data`, the batch's `check` and the oracle's sums, before and after, the diff empty), since the rule
    tables compare verdicts and exception types only. (d) The re-export from `ut3_operations` is built first and
    alone, followed by a run of every test file that reaches the packers: it is the one step where existing callers
    meet the stricter packers, and a caller that relied on a silent behaviour of the old ones is a finding about the
    library. Found clean by the same reading: no function of the draft returns its input or a view where it promises
    a new array; no container is passed to `np.shape`; the padding is exactly zero.
89. **K2's design, round 2: NOT YET on one finding that the fix of a round-1 finding introduced** (requiring array
    members refused numpy scalars, and the library's own `z` for apply and entries is a numpy scalar when `W = ()`:
    from K3 the batch's `check` would have refused a batch the engine accepts). Ruled: numbers and numpy scalars are
    accepted wherever the member test stands and read as 0-d arrays; an object whose `.shape` is not its array's
    stays a `TypeError`. The revision is made by the builder (the design's author is out of context), together with
    its own accepted points, and gets a short third round before I approve. The recount of the union alias is
    confirmed by the reviewer: 17 take the alias, 24 take `RaggedOrPacked`, 4 go with K3, 22 are not forms (67).
    **For K3:** whether `vectors[i]` in a checker's message is right for a user who called `x.probe(ww)`.
90. **A second reviewer prepares for K2's build review** while the design's last revision is made (the first is at
    three quarters of its context and takes only the short third design round). Besides the checks the design
    reviews left to the build, it tries the module as K3, K4 and a backend user will call it: a module whose only
    callers are its tests can pass them and still be awkward to use.
91. **Five points from the second reviewer's preparation passed to the builder before the build** (its own 2,192 edge
    checks on a prototype: 4 fail): a relative `:py:` role in `pack_if_ragged`'s docstring that will resolve to
    nothing once the packers move (autoapi documents no re-export, and `-W` is silent about it: the evidence's grep
    must find relative roles too); the data checkers leak an `IndexError` for a sample of numbers (they read the
    sample through the sample checker's own member reader instead); `pack_index`'s own message for uneven nested
    lists; exactly the numeric numpy scalars accepted as numbers; zero modes refused by the unpackers as by the
    packers. **For K4 or K5, from its use of the module as the later slices will:** a backend user holding a uniform
    frame has no function giving the frame's padded width `N` (it is `frame[0].shape[-1]`; the frontend has `ux.N`)
    and needs it to pack for that frame; `PackedVectors.pack` reads the widths itself, after `pack_vectors` has
    checked the members; the batch's `check` rebuilt from the new checkers needs a three-way branch on the kind (the
    entries checkers take no `order`) and agrees with today's on 172 cases.
92. **The union alias: ruled by the maintainer, no alias** (2026-12-01, in his words: "I lean towards option C. For
    the union, we can spell out the exact type in the function signature. The reader will not need to go searching
    for the definition."). So `RaggedOrPacked`, the `TypeVar`, is the one named type (it says something a written
    type cannot: the form passed is the form returned); an object merely held in either form is annotated with the
    union written out, `typ.Union[typ.Sequence[NDArray], NDArray]`. **Claude's reading of "exact":** each site
    writes the type that is true of its object, so an object that is not exactly that union (the ragged entries
    index, whose members may be ints or lists) gets its own true type and not a near one. **Scope, Claude's:** a
    slice writes the union on the signatures it writes or changes (K2: `form_of`, the moved core, its private
    readers); the 17 sites counted in entry 89 (the batch's 6, the engine's 9, 2 helpers) are taken by the slice
    that next rewrites each signature (K3 and K4 the batch's, K5 the engine's), and what is left goes to the audit
    after K7. No slice edits a signature only to change its annotation.
93. **K2's design approved** (signed off in round 3, 2026-12-01, 14:55 CT; three rounds, three readers: the designer's
    reviewer, the builder and the second reviewer each found something the others had not). The build is in one
    part, in the working tree, by the builder who made the last revision; the second reviewer takes the build
    review. One nit left as it is: the member test admits `np.bool_`, which is outside the core's written
    annotation (a Python `True` is a `numbers.Number`; refusing numpy's bool beside it would be the odder rule).
    The two message witnesses (the builder's and the second reviewer's) are written independently.
94. **K2 approved and committed** (`8771fe33`; the build review signed off in round 1 with no blocking or should-fix
    finding). Two of its points taken before the commit, checked by Claude on the diff and not sent back to the
    reviewer (annotations and a comment only): the four public checkers that accept a number say so in their
    signature, `typ.Union[NDArray, numbers.Number]` (the maintainer's "exact type"); a stale comment. **For P19:**
    `common.xcat` returning a tuple when one side is empty is a fix (2026.5.0's own signature said a tuple), not a
    change of documented behaviour. **For K7's fixtures:** no test row has an index with an empty sample stack,
    `W = (0,)` (checked by hand: it works).

## K3, the plan phase (2026-12-01)

95. **K3's reviewer wrote its first look before the design exists** (`k3/REVIEWER_PRENOTES.md`, seven tools, records
    of today's tree), and the implementer does not see it until its note is written, as in K2. Found, and kept for
    the design review: no silent reinterpretation of an array index (an array of shape `(d,)+W` iterates to exactly
    its `d` members); the batch's readers on two forms between K3 and K5 as the first risk (a packed index read the
    ragged way gathers modes instead of samples, silently); the uniform frontend's `_check_sample` calls
    `jets.check_sample`, which K3 deletes, so K3 touches the uniform frontend though the plan does not say so.
    **Recorded for the maintainer, not K3's to fix beyond what its design already owes:** (a) in 2026.5.0 and today a
    Python bool in an entries index is read as 1 (`x.entries((True, 0, 1))` is `x.to_dense()[1, 0, 1]`, where numpy's
    `T[True, 0, 1]` adds an axis); K2's checker refuses a bool and K3 makes the engine and the dense reference
    refuse it. (b) `sampling_steps.py:795-829` holds a dead nested copy of `xi_gather_step` inside
    `H_readout_step`, left by P10: for K6 (the remaining helpers) or the backlog. (c) The dense reference's entries
    one-hot reads the Tucker rank instead of the mode size on a stacked frame (`sampling_definitions.py:281`); the
    reference documents that it does not support stacked frames, but nothing checks it and `sdef.f` on one returns
    a wrong shape with no error: a refusal there is cheap and is put to K3's design.
96. **K3's design, round 1 (NOT YET): the reviewer and the builder, reading independently, found the same blocking
    point.** The design kept the ragged index as a tuple inside the engine, which removed the one `asarray` that,
    by accident, was all that refused index members of different shapes: members would have broadcast silently
    (with the adjoint refusing what the forward accepted), `dense_entries`, the oracle of many tests, likewise, and
    a bool member read as a mask. Ruled: every ragged function that takes an index reads its members through
    `packing._require_index_members` (integer and not bool, one `W` exactly; under `jit`): the engine's ragged
    entry, `index_to_one_hot`, `dense_entries`, `t3_entries_ambient_transpose`, the dense reference. This carries
    out entry 95 (a); 95 (c), the reference's refusal of a stacked frame, is also K3's.
97. **K3's other rulings:** a held `c` given as one array on a ragged frame becomes a `TypeError` naming
    `unpack_vectors` in K3 (the engine's remaining container refusals keep their type until K5, listed by name);
    the ambient transposes read the form before the shape (a packed sample got "shape has no mode"); `dense_entries`
    takes the tuple; the 18 ragged sampling functions each refuse a uniform object through one private reader that
    names the uniform twin (the engine cannot know which layer its caller fixes without a new public argument);
    `vectors[i]` stays in the checkers' messages (the message names the parameter of the function that raises);
    the two definitional page lines change in K3, the narrative pages in P19; the released call form
    `x.entries(one array)` is refused naming `tuple(index)`, as the plan rules. The exact wording of every refusal
    is part of the design (a table in the prose file); the longer docstrings are written at the start of the build
    and reviewed before the code.
98. **K3's parts, reordered on the builder's proposal:** today's library already accepts a tuple index everywhere but
    the batch's `check` and `take`, so **the tests are converted first, alone, on the unchanged library (part T)**,
    green there apart from a recorded list; then the library with its new tests, the page and the example (part A),
    ending green. A converted test that passes on the old library and on the new has not been weakened into
    passing; the arc has no red middle. The audit of the conversions counts, per test, assertions, `subTest`s, loop
    cases and `assertRaises` types and regexes before and after, and compares every changed line after normalizing
    the container change away ("the assert statements are unchanged" does not show it).
99. **K3's design approved** (signed off in round 2, 2026-12-01, about 19:30 CT; revision 1). The second measurement, on a
    prototype completed with every designed change, found one more error of the design itself: the dense reference
    may not import the library's checker (a test pins its independence), so it states the member rule in its own
    lines, which is also right for an oracle (one that shared the checker would agree with whatever it checks).
    Five minor findings of round 2 go into the build (`K3_DESIGN_REVIEW_r2.md`), among them: the batch's `take` on a
    list member under `jit`; and the wording of part T's claim: that a converted test passes on the old library and
    on the new does not by itself show it was not weakened; the evidence is the counts, the audit and a comparison
    of mutants on the identical library, where a lost kill can only come from the conversion. Built on the side
    branch `k3-wip` in two reviewed parts, T then A, by the builder who read the design first; a second reviewer,
    prepared before the build, reviews both.
100. **Four points from the second K3 reviewer's preparation, accepted for part A** (in neither design round): an
     empty index leaked an `IndexError` on 12 backend paths (the member reader ran before the count check): the
     count is checked first, a `ValueError`; `t3_entries_ambient_transpose` silently dropped a (d+1)-th index
     member, on today's tree too: a count check against `len(shape)`; two stale texts naming "the checkers of
     jets"; fragments left in the note. **For P19's list of released changes:** `x.entries((True, 0, 1))` ran in
     2026.5.0 (the bool read as 1) and is refused after K3. Also: the first reviewer's witness plugin had lost its
     records to a `json.dumps` failure per xdist worker, not to reloads; the second's records every node and hashes
     the values computed at 14 chokepoints, so part T's tree is compared with the base node by node on values, not
     only on outcomes. **Corrected:** `_as_index` stays until K4 (the plan's §4.2); K3 only stops the ragged
     frontend calling it (my brief to the reviewer said otherwise).
101. **K3's first builder ran out of context before converting a test** (its orientation, its reading of the design
     and the measurement used it up), and K3's two parts now have an implementer each, working at once on disjoint
     files. **Part T's implementer has a deliberately narrow orientation** (the brief, the entries path it converts
     calls to, the design's part section, the predecessor's method and tools): part T changes only `tests/`, and a
     full orientation costs more than half an agent's context. It keeps a progress table per file, so that a
     successor continues from any point. **Part A's implementer orients fully and writes part A's texts meanwhile**
     (the note brought up to date with entry 100, every changed docstring in full, the plan of the build), running
     no suite; the texts are reviewed before any library line changes. What the first builder measured stands: with
     a recording shim on the unchanged library, 222 test nodes hand one array to the ragged layer (all 215
     index-caused red nodes of the prototype among them; 7 are not for conversion), and the mechanical rewrite of
     `np.stack` to `tuple` breaks wherever the index is also used as an array, so the conversion is hand work, file
     by file.
102. **Part A's texts are written before part T is finished** (`K3_DESIGN_NOTE.md` revision 2, `k3/prose_edits.md`
     revision 2 with every changed text in full and its doctests run on a prototype, `K3_partA_PLAN.md`), and its
     three open points are ruled: (P1) **the dense reference refuses a probe object given as one mode-leading array
     and an apply `y` given as a tuple, with the layer's `TypeError`** (the plan's K3 paragraph names the reference
     among what takes these as `d` arrays; its tests are measured by a run before they are converted); (P2) **the
     batch refuses a sample of neither form** (`LeastSquaresBatch('entries', (), None, None).n_measurements` was 1,
     silently): a `TypeError` in the reader of `W`, for every kind; (P3) `pack_index` under `jit` with list members
     (K2's function, reached from K3 through `pack_batch`): the one-line fix in part A. Also accepted: the build
     order with the callers first (frontend, batch, `pack_batch`, translation, which the old engine accepts) and the
     refusers last, so that the tree is not red from the second step; `Raises` sections on the six forward methods
     and the three ambient transposes, and the 18 functions' refusal of a uniform object documented once per module;
     `dense_entries` checks `1 <= d <= T.ndim` (fewer members than axes read the leading axes as the stack, its
     documented meaning). A third reviewer, oriented fresh, reviews the texts and then part A's build; the second
     keeps to part T.
103. **Part A's texts, review round 1 (NOT YET, nothing blocking), ruled:** (a) **a silent wrong answer the design
     opened, closed:** a packed entries batch is no longer checked by the frontend, so a bool `(d,)+W` index in a
     uniform entries fit was read as 0 and 1 on the prototype (the tree before K3 refuses it); the engine's reader
     of the uniform index refuses a bool or non-integer dtype (it reads only the dtype, so it holds under `jit`),
     which carries entry 95 (a) to both layers. (b) **The ragged entries index has one exact annotation wherever K3
     writes it,** `typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]]` (the maintainer's ruling,
     entry 92; the texts had `Sequence[NDArray]` on public signatures and a wider type on the private reader). It
     is long, on about 16 signatures; the alternative, the short `Sequence[NDArray]` with the liberal members in
     the docstring, is annotation only and is put to the maintainer as a thing he may prefer. (c) The README's
     quick tour, which is also the PyPI page and is run by no CI step, uses the refused form and is changed with the
     pages. (d) The member reader runs before any conversion (its message for an unreadable member was never raised
     on four of five paths). (e) Each ragged sampling function that has a uniform twin names it in a `See Also`
     entry (the module paragraph does not reach a function's own page), checked by the test of the faces. (f) No
     docstring names a design row; the wrapped signatures are written out in the prose as they will stand.
104. **Part T's conversion is done; its premise is corrected.** The tests of 29 files are converted by hand, file by
     file (a tuple where the index is made when every user is ragged; `tuple(...)` at the ragged call when the same
     object also serves the uniform layer or array arithmetic, the shared fixtures keeping their arrays). **Entry
     98's premise was not quite true:** under `jax.jit` a traced tuple index fails today in the ragged engine,
     `index_to_one_hot` and the frontend's `_as_index`, which convert the members with numpy; 11 conversions in
     `tests/test_dispatch.py` were reverted, and every `jit` test of an entries path with a traced index is part A's.
     The converting implementer ran out of context before the closing evidence; **the orchestrator started the
     suite on the converted tree itself** (the tree backed up first on the remote), and a successor with a narrow
     orientation finishes the evidence (the tally by node and subtest count against K2's log; the audit's
     unnormalized lines read by hand and the whole diff read once; the shim run against the list left to part A;
     the floor) and writes the handover.
105. **Part A's texts signed off** (round 2, 2026-12-01, 20:58 CT; revision 3) **and approved**: the build
     follows the note, the prose and the plan, with two minor points taken into it: the sentence "Sphinx `-W`
     resolves each name" is false (`docs/conf.py` has no `nitpicky`, so a wrong `See Also` name renders silently:
     the test of the faces and a reading of the built HTML are the check); and **step 3's expected red is written as
     a list of nodes from part T's handover and compared with the run node by node** (as worded it could not be
     told from a mistake). The uniform index's refusal of a non-integer dtype is signed on a scan (a float index
     already fails loudly in numpy's gather today, so a node it turned red would be loud), on condition that the
     four uniform entries test files are run as soon as the check lands. The texts' reviewer is at the end of its
     context; a fourth reviewer prepares part A's build review from its plan.
106. **Part A is built as scripts on a scratch copy while part T's evidence holds the working tree** (one script per
     step in `k3/steps/`, each taking the tree's root and asserting every replacement exactly once; `remake.sh`
     copies the tree and applies them): steps 2 and 3 and step 3's first test conversions stand on the copy, by a
     builder who then ran out of context; a successor with a bounded orientation builds steps 4 and 5. The same
     scripts are rerun on the working tree when part T is committed, where the long runs are made. A fourth
     reviewer has prepared the build review (the diff classed line by line against an allowlist written from the
     note and the prose; the prose's 35 inline pairs, which the earlier text check did not read; probe and apply
     byte for byte at every public name). From its reading, ruled: **the uniform index's dtype check does not
     refuse a bool mixed with integers** (numpy promotes the sequence before the dtype is read; `ux.entries((True,
     0, 1))` still reads the bool as 1, as in 2026.5.0): K3 does not widen the check (K4 and K5 close it by
     construction); its row and docstring are made to say exactly what is refused; the case goes on the list for
     K4/K5 and P19.
107. **Part A's steps 4 and 5 stand on the scratch copy** (the refusers; the old checkers deleted), by a second builder
     with a bounded orientation, who stopped at the end of step 5 with its context long. Its check script: every
     index path equal to numpy's own indexing eagerly and under `jit` (traced arrays and lists of traced scalars);
     44 rows of the refusal table with the right exception and words; the uniform dtype check turning no node red
     in the four uniform entries test files (entry 105's condition). **One finding, ruled:** the engine's refusal of
     a held variable given as one array on a ragged frame said "a tuple or a list of 4 arrays, one per mode" of any
     held variable, which is false of the bond variables (`mu`, `nu`: `d+1` bonds) and of the site variables; the
     refusal is right, the words are not. **The message states the count the variable has and says "one per mode",
     and names `unpack_vectors` as the fix, only for the per-mode objects of the type of `z` for which that is
     true;** the test row waits for the corrected words and is not converted to pin false ones.
108. **Part T is closed and sent to review** (2026-12-01, 23:41 CT). Its closer, a third agent with a narrow
     orientation, found by the shim run two real errors of the conversion (two fixtures made tuples although one
     table of ragged and uniform functions runs on them) and four nodes the conversion had missed, fixed them, and
     ran the suite again after the last change: 1,939 passed, the tally against K2's log 0 nodes differ; 222 nodes
     handed one array to the ragged layer before, 81 after, each classed for part A. A third builder for part A
     writes the new tests and the remaining conversions on the scratch copy meanwhile.
109. **Ruled by the maintainer (2026-12-01, 23:55 CT), shown one signature both ways:** "Long is fine. Let's make sure
     we have examples that illustrate all the main ways of asking for entries." The ragged entries index keeps the
     exact annotation of entry 103 (b) (Claude had recommended the short one on seeing them side by side; the
     maintainer chose the long). **And part A adds the examples:** `x.entries`' docstring and the user pages show
     each main way of asking for entries as a doctest run on the tree (one entry by a tuple of ints; many entries by
     `d` arrays; a sample stack `W` of several axes; an index from numpy's own makers, `np.nonzero`,
     `np.unravel_index`; list members; an old `(d,)+W` array converted with `tuple(index)`, and the refusal it
     replaces; the equality with `x.to_dense()[idx]`; a stacked tensor; the uniform frontend's form), one distinct
     behaviour per example, by the project's doctest style. New text: written by part A's builder, reviewed with the
     build.
110. **Part A's third builder: the held-variable message, the examples of entry 109 and the new tests stand on the
     scratch copy.** The entries examples: one passage in `docs/entries_apply_probe.md` showing every form (35
     examples as one doctest), the docstring keeping the four a first reader needs with a pointer to the page, the
     quickstart one sentence; K4 owes the uniform examples. The new tests: one new file, `tests/
     test_ragged_sequences.py` (19 tests, 905 subtests: every index path for three stack shapes and every member
     form, eagerly and under `jit`; the whole refusal table with exact words; the 18 faces and their twins; the
     batch on both forms; the released call forms), 12 mutants of part A's checks all killed by it. **Ruled:** (a)
     one new file instead of the design's five homes: accepted (the table reads in one place and no existing class
     is touched); (b) the frontend ambient transposes, given one array, said "a tuple or a list of 0 arrays" (the
     reader of the sample's shape returns `()` for what is not a sequence): the message must state the true count
     or none; the reader returns nothing for a non-sequence and the refusal is worded without a count of 0. **For
     P19:** the table in `docs/entries_apply_probe.md` §4 shows the transposes' old argument orders (found in
     passing; outside K3).
111. **Part T approved and committed on `k3-wip`** (2026-12-02, 02:05 CT; signed off in round 1). The reviewer's
     evidence, independent of the builders': its own suite runs on the base and on part T's tree with value
     hashing (1,945 nodes each, identical by node and subtest label; 352,008 hashed values at the entries
     chokepoints, none differing); the AST diff unit by unit (no unit gone, no assertion, case, exception type or
     regex lost); six mutants of the entries path killed by the same 90 nodes on both trees. **Taken from the
     review:** three nodes that build an entries batch from an array were missing from the list left to part A, and
     after part A would have stayed green while testing something else (an array index is then read as the packed
     form): added to the list by the orchestrator, to be converted in part A. **For part A's build:** on the
     prototype the oracle's sums-only path on a ragged frame accepts a packed index (the same batch accepted for
     `y_block_sumsq` and refused for `f`): one rule for both. **Left as they are:** 19 converted lines over 120
     characters (11 pushed over by the conversion, by 1 to 6 characters; `tests/` has 372 such lines and no rule
     sets a width for tests); probe and apply samples that went from a list to a tuple where one call wraps every
     kind (no node among them tests the container, and lists still reach the checkers and the engine in several
     hundred nodes).
112. **A fifth reviewer prepared part A's build review while the fourth builder brought part A onto the working tree**
     (the reviewers who wrote the review's tools were near the end of their context). It compares the values every
     test computes, node by node, with part T's reviewed run, on every test unchanged between the parts. From its
     preparation, accepted and passed to the builder: the new test did not pin entry 110 (b) (the old "0 arrays"
     message also matched its pattern, and the mutant survived); **a member list mixing bools and integers is read
     by numpy as integers on the ragged layer too** (`x.entries(([True, 0], [0, 1], [1, 2]))`, as in 2026.5.0): no
     scan of the leaves; the reader's docstring says that a member's dtype is numpy's reading of it; on P19's list,
     and, unlike the uniform case of entry 106, closed by no later slice; the page's grid example uses numpy's own
     maker `np.ix_` (refused as it stands, accepted after `np.broadcast_arrays`).
113. **Part A is built and closed on the working tree and sent to review** (2026-12-02, 05:15 CT; four builders in
     turn, the build being the step scripts applied to part T's commit, reproducible by `k3/steps/remake.sh`). The
     first whole suite run of part A showed only conversions still owed (and one the scripts had missed); the final
     run, after the last change: 1,946 passed, none failed; the slow tier, the gate's other steps and Sphinx green;
     the examples printing the lines of the tree before K3; a bitwise battery of 774 records with none differing.
     Entry 111's rule for the oracle became one private check of the sample, called by the engine and by the
     oracle's own sums. **Two points open until the review's view is in:** the local floor environment (numpy 1.22)
     fails the 21 rows of the new refusal table for an uneven nested list (numpy before 1.24 reads it as an object
     array, so the reader refuses it with another row's true words, the same `ValueError`): the lean is a row that
     states the version in the test; and one line of the new page passage prints differently on numpy before 1.23:
     the lean is an example that does not depend on how numpy reads a list.
114. **Part A's build review: SIGN OFF in round 1, no blocking or should-fix finding** (`K3_partA_REVIEW_r1.md`). The
     reviewer's own evidence: the remade tree equal to the working tree; its suite run equal to the builder's
     (1,946 passed); the values of all 1,116 test nodes unchanged between the parts equal to part T's reviewed run,
     and of 812 of the 814 changed ones (the two explained); the tally by label; three sets of mutants (14, 24 and
     14), all killed; the slow tier; the gate's other steps. **Ruled on its view:** (a) the refusal table's rows for
     an uneven nested list are made explicit by numpy version in the test (below 1.24 the reader's other true
     message is expected, word for word); the library is not changed for it (the reviewer's reason against making
     the library say the first message: "numpy cannot read it as one array" is false of an object array). (b) **The
     page does not show what numpy does with a list**: the reviewer's correction of my lean (`X[np.asarray(lst)]`
     with "numpy reads a list as that array" makes the same version-dependent claim in prose): the line is dropped,
     the comparison with the tuple kept, and the version said in the prose, in the page and in `x.entries`'
     docstring. (c) The engine's new private check of the sample is renamed: it had the name of a private function
     of `packing` with another signature and job. (d) Two slips on the page. **For P19:**
     `docs/fitting_and_optimization.md:125` still describes the old call form's index as a "(d,)+W integer grid".
     **A defect in a reviewer's inherited tool, not in the build:** the fourth reviewer's mutant runner counted a
     kill only from `FAILED` lines and reported 20 of 24 mutants as surviving, since a failing subtest prints
     `SUBFAILED`; the fifth's runner reruns them rightly. The fixes are made by a builder with a narrow orientation
     as one more step script, with the suite run again; the orchestrator checks that diff itself.
115. **Part A approved and committed on `k3-wip`** (2026-12-02, 07:54 CT). The after-review fixes were made by a
     builder with a narrow orientation as step 8; it handed back with its last suite run still going, and the
     orchestrator finished the step: the run (1,946 passed, none failed), its tally against the reviewed run (1,952
     nodes, none differing), the handover's section, and a reading of the fixes' diff against the reviewed tree (six
     files, as ruled, nothing else), in place of a second review round. K3 is then squashed onto `graded-messages`.

## K4, the plan phase (2026-12-02)

116. **K4's reviewer wrote its first look before the design exists** (`k4/REVIEWER_PRENOTES.md`, seven tools with
     records of today's tree), kept from the implementer until its note is written. Kept for the design review:
     (a) **a part T as in K3 is not possible** (today's library accepts none of K4's call forms): the smallest
     additive first part is the class and the frontend batch accepting the new forms beside the old, then the tests
     converted and compared node by node, then the refusals; (b) the translation must unpack the old form's packed
     samples on a uniform start (they ran in 2026.5.0; no pin covers them: entry 73), or a released call form is
     lost; (c) between K4 and K5 junk in the padding gives `nan` loudly in three measured places, so K4's texts
     promise only finite junk; (d) the plan's first measurement for K4 is wrong for today's tree (only 3 tests hand a
     frontend-name batch to backend calls) and the second is the large one, most of it through one helper of the
     tests' harness. **Known and released, closed by K4:** a packed array built for other mode sizes at the same
     `N` is accepted silently by every uniform probe, apply, transpose and tangent map (the plan's G1 case). **A
     public name the plan does not have, for the design review and then perhaps the maintainer:** the uniform
     entries refusal is ruled to name `pack_index`, a backend function, against the plan's test "a uniform fit names
     no backend module".
117. **K4's design note is written (revision 0) and in its first review round**; its measurement on a prototype: 117
     red test nodes (the plan said 135), 10 module doctests, no page and no example; the 2026.5.0 call form on a
     uniform start gives the same fitted tensor to 10 digits on `v2026.5.0`, today's tree and the prototype. **Ruled
     by the maintainer (2026-12-02, 09:30 CT), on the note's open points O1 and O2:** `PackedVectors` has the
     read-only properties `d` and `N` ("Yes"), and `allclose` and `corewise_equal` ("Yes"), as the library's
     equality rule gives every runtime class. **O3** (what the uniform entries refusal names for turning numpy's
     multi-index into the array `ux.entries` takes: the backend's `pack_index`, `np.stack`, or a frontend name):
     "Wait for reviewer's view": open with the maintainer, to be put to him with the reviewer's options and a
     recommendation.
118. **K4's design, round 1 (NOT YET, one blocking finding), ruled:** (a) **blocking: the translation would have
     refused released call forms on a uniform start** (the old form with an already packed sample, a packed
     `(ww, pp)`, a packed validation sample: all ran in 2026.5.0 and run today; the note's table rested on fits that
     never use a packed sample): the translation unpacks them with the start's mode sizes, with pins of the 2026.5.0
     numbers. (b) Until K5 the texts promise only finite junk in the padding of a packed operand (`inf` or `nan`
     there gives non-finite results in 14 of 20 methods). (c) What the frontend batch's `data_metric` returns is
     selected by its mode sizes, so that "every `PackedVectors` the library returns has zero padding" is true. (d)
     `prepare_batch` checks a packed batch at entry too, before the setup work. (e) The class's validation follows a
     stated precedent under jax's rebuilds and passes `jax.eval_shape`. (f) The tests' backend harness is converted
     by flow, not by import line; tests that stay green without testing their subject are scanned for. (g) Part T's
     values are compared on the real modes, not on the container's bytes. **Open with the maintainer:** O3 (entry
     117), with the reviewer's three options (as designed, the plan's test read as about fits; a frontend name,
     which reverses the notes' §3c; only `np.stack`); and **whether the frontend batch gets an `unpack()`** (a
     public name the plan does not have; without it a refusal names no way back from a packed batch). The session
     pauses for the maintainer at 11:00 CT on 2026-12-02; the implementer revises what fits before then.
119. **The session paused at the maintainer's request with K4's design at revision 1** (2026-12-02, 09:45 CT; he
     needed his machine at 11:00 and asked for an opportune stopping point). The implementer's revision answers
     every finding of round 1 (the translation accepts an old packed sample of the start's width and refuses another
     width, as 2026.5.0 and today do: the same fitted tensors to 10 digits on three trees, by its records); one
     scan is owed. A new open point for the maintainer: whether the frontend batch gets a public `unpack()` (O9).
     Round 2 is a fresh reviewer's on resume. Nothing is running; the working tree holds no library change.

## The session resumed (2026-12-02, 22:43 CT)

120. **Ruled by the maintainer on resume:** O3: "Backend packing function": the uniform `ux.entries` refusal of a tuple
     names the backend's `packing.pack_index` (option (a) of entry 118; the page shows `np.stack` beside it). O9, a
     public `unpack()` on the frontend batch: "I lean towards adding a public unpack. But I could be convinced
     otherwise", asking for the reasoning against. Claude's answer: the reasons against are that the plan's §4.3
     lists `pack` and not its inverse, that the use is rare (data are prepared ragged and packed once), and that
     the per-member route exists; none is a cost of the method itself, which needs no argument (the packed members
     carry their mode sizes), makes the refusal of a packed batch on a ragged point name one fix, and gives the
     tests a round-trip law. **Recommended and designed as added**, unless he says otherwise. **Ruled by the
     maintainer after reading it: "Ok sounds good. Agree to add it."** The frontend batch has a public `unpack()`.
121. **K4's design is at revision 2** (the batch's `unpack()` designed in: no argument; a `TypeError` on a batch that
     is ragged already, as `pack` on a packed one, by G3; a new batch, its members views on numpy; the refusal of a
     packed batch on a ragged point names it; round-trip laws in both directions) and the implementer writes the
     listed docstrings in full while a second reviewer, oriented fresh, prepares round 2. From that reviewer's
     preparation, accepted: what `pack()` and `unpack()` do on a batch with no per-mode member (a raw `IndexError`;
     a false "ragged already"); the old form with a packed `ww` and a ragged `pp`, which ran in 2026.5.0 and which
     the branch has refused since `affine_jet` refused mixed forms: it stays running, pinned; three slips of texts.
122. **A finding outside K4, being investigated before it is judged:** the second K4 reviewer measured that `adam`
     on the manifold geometries differs from 2026.5.0 by a relative 3e-4 to 8e-4 after 2 to 4 steps, on both
     layers, on today's tree, while on the corewise geometry it differs by 2e-11 and the other optimizers reproduce
     2026.5.0 to about 1e-10. The refactor's log recorded only "Adam 9e-8 by its eps" at P16. An investigator
     bisects the branch and explains the mechanism (`ADAM_MANIFOLD_INVESTIGATION.md`): a non-invariant optimizer
     following an equivalent representation that a slice changed, a changed constant, or an error in the manifold
     path that the invariant optimizers do not exercise. It goes to the maintainer with the result.
123. **The adam finding of entry 122 is explained, and it is not an error** (`ADAM_MANIFOLD_INVESTIGATION.md`, with
     its scripts; all 35 code commits bisected). **Adam on a manifold geometry was unstable under rounding in
     2026.5.0 itself:** perturbing the data by a relative 1e-14 changes the release's own iterate by 3.5e-4 after
     two steps, and its ragged and uniform runs differ from each other by 2.3e-4. The mechanism: the retraction
     returns orthonormal cores, so from the second step the frame's SVDs see singular values that are all exactly
     1, their singular vectors are fixed only up to a rotation, and rounding chooses it; every gauge-invariant
     quantity is unmoved (the dense gradient agrees to 8e-12, and the three invariant optimizers reproduce the
     release), but adam's elementwise second moment and its moments carried from frame to frame without transport
     are not invariant. The branch's difference comes from two commits that changed rounding only: P12a (the
     contraction order of the apply transpose: the gradients agree to 2.6e-16 as dense tangents at step 1) and P16
     (the minibatch scale moved onto the misfit, which changes only `eps`'s relative weight, recorded and ruled
     then). The release's own warning and CHANGELOG say that adam's manifold iterates depend on the representation
     and that the corewise geometry is the intended one. **Judged by Claude, for the maintainer's confirmation:**
     nothing to repair; K4's pins of the old call form do not pin adam on a manifold geometry at 1e-10 (those rows
     are checked for running and descending; the corewise adam rows stay pinned, 2e-11); an optional line for P19's
     upgrade notes; and for the ledger of deferred items: a Riemannian adam with transported moments would be new
     design work. **A gap in the refactor's own evidence, noted:** no battery of P12a or P16 ran adam on a manifold
     geometry against the release (every adam row was corewise).
124. **K4's design approved** (signed off in round 3, 2026-12-02, 23:08 CT; revision 4; three rounds, two reviewers).
     Round 2's two findings, ruled: the frontend `pack()` with no `N` takes the largest width of its members (a
     probe batch of `y` only, or of a full weight only, is legal and reached the backend's raw `IndexError`);
     **`PackedVectors.allclose` returns a 0-d boolean array and runs under `jit`, as the uniform tensor train's**
     (one behaviour for `allclose` in the library), `corewise_equal` a Python `bool`, as the uniform tensor train's.
     Every changed text is in the prose in full and was run on the prototype (the package's module doctests, 338,
     pass with them pasted), so there is no separate round for texts. The corewise adam pin of the old call form is
     at 1e-9 (the `eps` change of P16). **Built in three parts on the side branch `k4-wip`: A (additive), T (the
     tests), R (the refusals and removals)**; part A's builder has been writing its step scripts on a scratch copy
     since round 2 began; a third reviewer, oriented fresh, takes part A's build review.
125. **The maintainer on adam on a manifold geometry (2026-12-02, 23:10 CT, after entry 123):** "I don't think adam
     actually makes sense on the manifold because the entries of the representation have no meaning there. ... I
     recommend we allow the user to use adam on the manifold if they want to (for whatever reason, perhaps
     experimentation), but warn them that it is ill-advised and un-supported." What the library does today (Claude's
     answer to his question whether it was supported or merely not blocked): it has been allowed with a
     `RuntimeWarning` since 2026.2.0, deliberately (a CHANGELOG entry; the same release fixed a crash of adam on a
     ragged manifold at a non-minimal start, so the path was exercised), but the warning says only "It runs, but
     COREWISE is the intended geometry", and quotes a figure the investigation supersedes. **So: no change of
     behaviour; the words change.** K4's part R (which rewrites the optimizers' texts) makes the warning, `adam`'s
     docstring and the fitting page say ill-advised and unsupported, with the reason in the mathematics and no
     figure; the test matches the words; P19's upgrade notes carry a line. Entry 123's judgement stands confirmed.
126. **K4's part A stands as step scripts on a scratch copy** (the backend batch's shared reader and `repr`;
     `PackedVectors` complete, with the uniform methods accepting it beside today's forms through one interim
     private branch; the frontend batch with `pack`, `unpack` and `prepare_batch`; 7 test nodes converted; a new
     test file of 23 tests), all light runs green; its builder ran out of context and a closer with a bounded
     orientation applies the scripts to the working tree, makes the long runs and writes the handover. **Ruled on
     the builder's findings:** `prepare_batch` and the private `_setup` take a required `who` in part A already (the
     final signature; `prepare_batch` was not in 2026.5.0, so no released signature changes); the note's claim
     about one test was wrong (a test that makes "a user's own batch type" by subclassing the batch's name): part A
     gives its stub the backend class as base, and part R must make it a type of its own; the prose's blocks are
     brought to what is built where indentation pushed a line past 120 columns. **The adam texts of entry 125 are
     drafted as part R's** (the warning says ill-advised and unsupported, the reason in the mathematics, no figure;
     the backend's `adam` gets a docstring sentence and no warning, since the backend optimizer cannot tell a
     manifold geometry without a T3-specific import: accepted).
127. **Part A, a finding on the floor's jax, ruled.** On jax 0.4.30 every `jax.vmap` over a `PackedVectors` argument
     failed: that jax rebuilds an argument's pytree with placeholder leaves (`object()`) to read its structure on
     every `vmap` (jax 0.10 does so only on its error path), and the class's unflatten validated what it was given
     (entry 118 (e)). The frontend batch likewise. **Ruled: each unflatten validates when the rebuilt leaves are
     real values (arrays, tracers, abstract shapes) and otherwise builds the object unchecked**, through one
     private helper; a real but wrong rebuild is still refused, and a test pins that an object built from
     placeholders never reaches a user. **Found by the orchestrator while checking the precedent, outside the arc,
     for the maintainer:** on the floor's jax, `jax.vmap(lambda y: y.norm())(x)` over a stacked `TuckerTensorTrain`
     fails with `AttributeError: 'object' object has no attribute 'shape'`: the library's existing pytree classes
     validate in `__post_init__` and have the same weakness on the older jax; it predates this arc and K4 does not
     touch them. The first full suite run of part A on the working tree: 1,969 passed, every node of the base
     present and green with its subtest count, the 23 new ones added.
128. **Ruled by the maintainer on the `vmap` finding of entry 127 (2026-12-03, 01:25 CT):** "Restricting ragged vmap
     to newer jax is fine. Using the built in batching and stacking mechanism is the recommended approach. Vmap is
     nice-to-have if it works, but not worth bending over backwards to support." So: **the library's existing
     pytree classes are not repaired** for `vmap` on the older jax; **for P19:** one sentence in
     `docs/batching_and_stacking.md` §7, where it says "Ragged objects `vmap` fine with default axes": that this
     needs a newer jax than the floor's 0.4.30, and that the library's own stacks are the recommended way to batch.
     **Claude's reading for K4, told to him:** entry 127's ruling stands for the two new classes (their rebuild
     tolerates jax's placeholder leaves and validates every real rebuild): it is about ten lines, it is what jax's
     own documentation asks of a custom pytree's constructor, and without it a user's `in_axes` mistake on current
     jax, whose error path makes the same placeholder rebuild, would surface as the library's validation error in
     place of jax's message. If he prefers the new classes to behave as the old ones, the helper comes out and the
     `vmap` rows are skipped on the older jax.
129. **The maintainer (2026-12-03, 01:30 CT), after Claude's account of what a repair of the old classes would
     take:** "Please make a note of this in the list of things to consider for Part 3." Done: a bullet in
     `dev/HANDOFF.md`'s backlog, beside "Before the release, after Parts 1 and 2: consider this backlog" (the
     finding, his ruling of entry 128, what the repair would be, the narrow rule to keep, the tests it needs).
     **Put to part A's review as a consequence:** whether K4's helper should use the same narrow rule (only a bare
     `object()` leaf skips validation) and not the broad one (anything that is not a real value).
130. **K4's part T is written as step scripts on a scratch copy of part A while part A is reviewed** (15 scripts;
     106 of the 117 nodes converted, each file with the same passed and subtest counts before and after on part A's
     library; 10 left for part R with reasons: the tests that assert today's forms run, the refusal rows, two
     expectation rows, and one test masked by a `ValueError`; 1 was part A's). Its implementer measured with a shim
     that approximates part R's refusals: on the converted copy exactly the nodes left for R are red. The tests'
     backend harness keeps the backend class and gains one function that builds the frontend batch from the same
     members (the design's "`old_model` alone" was too narrow: the fitting tests and the sweeps reach the frontend
     entry through their own call sites). A finding about part A, passed to its reviewer: a refusal crashed while
     building its message when `order` is an integer.
131. **Part A's build review: NOT YET on two small should-fix findings, nothing moved that part A promised not to
     move** (`K4_partA_REVIEW_r1.md`: the reviewer's own suite run equal to the closer's; the tally by label; 105
     values bitwise in both call forms; the released rows and old-form pins unchanged; the surface showing only the
     new names; no unnamed unit in the scope check; 24 of 25 mutants killed). **Ruled:** (a) **the rebuild rule is
     narrow** (the reviewer measured the broad rule handing a malformed object back to a user:
     `tree_map(lambda a: a.shape, pv)` returned a `PackedVectors` whose array was a tuple): a leaf skips the
     constructor only if it is one of jax's structural placeholders: a bare `object()` (jax 0.4.30, on every
     `vmap`), or jax's class named `PytreeLeaf` (current jax, on its `in_axes` error path), recognised by its type's
     name and module and not by importing a private jax name; everything else is a real rebuild and is validated.
     (b) The helper lives in `backend/common.py`, where the library's other pytree classes could share it (entry
     129). (c) A test pins that a packed batch is checked at entry, before any work (the surviving mutant). (d) A
     refusal that crashed while building its message for an integer `order` is fixed in part A, its final home.
     The fixes are one more step script by an implementer with a narrow orientation, the suite run again; the
     orchestrator reads that diff and commits; the same implementer then brings part T onto the tree.
132. **Part A approved and committed on `k4-wip`** (2026-12-03, 04:22 CT). The after-review fixes are step A5 (the
     narrow rebuild rule in `backend/common.py`; the tests that tell it from the broad one; the check at entry
     pinned; the integer `order`; a signature's columns); 33 of 33 mutants killed; the suite after the last change
     1,971 passed, only the new rows differing from the reviewed run; the orchestrator read the diff against the
     reviewed tree (three library files, as ruled) in place of a second review round. **Left as found, for the
     record:** on the floor's jax a wrong `in_axes` over a `PackedVectors` surfaces as an `AttributeError` from the
     object's `repr` (that jax prints the placeholder-built object in its own error message); not repaired, by
     entry 128's rule that `vmap` on the older jax is nice to have.
133. **K4's part R is written as step scripts on a scratch copy while part T is closed** (the translation; where a
     batch enters, `LocalModel`, the texts; the uniform methods' refusals and the removals; the pages; the tests
     converted and the new ones), every light run green, 12 of 12 mutants killed, the released-fits rows equal to
     the base's, each step's red nodes predicted and then confirmed. From its builder, accepted: a draw and
     `newton_cg`'s validation batch check a batch's type before its kind (part A's tree checked the kind first, so a
     backend batch of another kind got a `ValueError` where the table says the container's `TypeError`; a new test
     row found it); padding selection on `LocalModel`'s results removed as dead code (the engine already returns
     zero padding, and the mutant survived); the pins of the released call form in a class of the new test file;
     `ux.entries(np.array(3))`, never a working call, now meets the engine's `ValueError`. **Not accepted:** it did
     not build the design's O5 (the ragged frontend given a `PackedVectors` names its `.unpack()`), "in no part's
     list": the design recommended it for part R and both design reviewers agreed; it is built in part R. From part
     T's reviewer, before the review: the list left for part R missed an oracle sweep's reader of a uniform model's
     Jacobian as a bare array (the implementer's shim does not model the wrapping), and one conversion had turned a
     test of the old form's acceptance into a duplicate, losing an assertion: restored and left for part R.
134. **Part R's closer, on the scratch copy: the designed item O5 is built, and its reading of part R's diff is
     ruled.** O5: a `PackedVectors` where the ragged form is due gets "...; got a PackedVectors (its .unpack() is
     the ragged form)" from one private helper of `packing` that recognises the class by its type's name (the
     backend imports nothing of the frontend); every other form keeps its words, so K3's exact-word tests pass
     unchanged. **Accepted, more than slips:** (a) part R's translation crashed on a `PackedVectors` given in the old
     call form (an `IndexError`; words naming a function the user never called): refused with rows of its own, not
     accepted, since the old form is kept and not widened; (b) to reach the ragged `c` of a corewise transpose or a
     Hessian, held per-mode variables have their container checked on the engine's entry on a ragged frame, beside
     `y` and the full weight, with the words a bare array got; a dict held there becomes that `TypeError` (it was a
     `KeyError` or a `ValueError`). **Left to K5 or K6, recorded:** the objects with no edge given as a
     `PackedVectors` (the ragged apply and entries `c`; the old form's entries index), which get the engine's or
     numpy's raw message; the raw-backend paths (the backend batch's reader of `W`; two probe-data refusals in
     `jets`) that do not name `.unpack()`. The chain remade on part T's final scripts equals the builder's and the
     working tree; 17 of 17 mutants killed.
135. **Part T approved and committed on `k4-wip`** (2026-12-03, 09:20 CT; signed off in round 1 with no blocking or
     should-fix finding). The reviewer's evidence: the suite twice with its witness, on part A's tests and on part
     T's final ones (1,977 nodes the same by node and subtest label); the values on the real modes node by node
     (about 758,000 hashes: 1,976 nodes the same, none differing only in padding, one differing by design: the
     masked test that now reaches the check it is named for; the recorded exceptions changed on that node only);
     the AST diff (no exception type, regex, assertion, `subTest` or case lost); the forms against the 13 nodes
     left for part R (11 still hand the uniform frontend a form part R refuses, all listed, none unlisted; the two
     the forms cannot show confirmed by a run and by reading); 15 mutants on one library with both sets of tests
     (no lost kill on the common and new paths; three expected losses on the path part R removes). **For the
     backlog, found in passing:** `test_fitting::TestUniformLayerLocalModel::test_same_frame_guard` draws from the
     global random generator unseeded (the suite is described as seeded per test). **For the maintainer, noticed by
     two agents:** an untracked, git-ignored file `t3toolbox/backend/.claude/settings.local.json` from June sits
     inside the package directory; left alone.
136. **Part R is built and closed on the working tree and sent to review** (2026-12-03, 11:50 CT; three implementers in
     turn; nine step scripts on part T's commit). The first whole suite run showed only what the lists named; the
     final one: 1,991 passed, none failed; against part T's log 20 new nodes and 3 converted nodes with more
     subtests, the five renamed nodes mapped; the gate, the slow tier and the floor green; the two uniform examples
     byte for byte their output before K4; 28 of 28 mutants killed. Taken in during the closing, from the reviewers'
     preparations: the old call form on a uniform start checks its batch before packing it (its refusals had come
     back in the words of things the user never called); a fit, an old draw and a validation batch at a padded
     width, a case no frontend fit covered before K4; the Hessians' one order of checks; a stale opening on the
     uniform-equivalence page; and, from the closer's reading of the built pages, three references K4 wrote that
     rendered unlinked (Sphinx is not nitpicky, so nothing warned). **For P19 or a docs pass, found in passing:**
     about 80 short references on the touched modules' pages render unlinked and predate K4. **Done at the
     maintainer's word during the closing:** the stray untracked file `t3toolbox/backend/.claude/
     settings.local.json` (an old permissions file from June, entry 135) and its empty folder deleted.
137. **Part R's review stopped unfinished, and a sixth K4 reviewer finishes it** (2026-12-03, 12:05 CT). The fifth
     reviewer did the static half on the final tree with no finding against the build (the remade tree equal to
     the working tree; 295 refusal rows passing, each message's named fix run; no silent wrong answer in the
     released rows; 25 old-form rows giving 2026.5.0's fitted tensors to below 1e-14, the others expected; the
     scope of the diff; the texts; its five points taken) and ran out of context with its suite run at 40%; it did
     not sign off, as asked. **The lesson, again:** a reviewer whose preparation used two thirds of its context
     cannot also make five long runs; the successor's brief starts its first long run before it reads, and bounds
     its reading to what the runs are judged against. The runs owed: the suite with the value witness against
     part T's reviewed run; the gate and the built pages; 41 and 28 mutants; the slow tier; the floor.
138. **The maintainer (2026-12-03, 13:18 CT): another session is starting, to plan future improvements; it reads the
     library and may create new documents in `dev/`; the K arc continues as planned.** Consequences for the
     orchestrator: commits go on staging files by name (never `git add -A` or a whole folder that the other session
     may write in); an untracked file in `dev/` that no agent of this arc wrote is the other session's and is left
     alone; branch switches (the squash onto `graded-messages`) are made only on a tree whose uncommitted files are
     none of this arc's.
139. **Part R's review, round 2 (the sixth reviewer's runs): NOT YET on one missing test and two runs it could not
     finish; the code right.** Its own runs on the final tree: the suite with the value witness (1,991 passed, the
     handover's count); the tally by node and subtest label against part T's reviewed run (20 new, 3 with more
     subtests, none fewer, none gone; four nodes whose labels differ, each explained); the values on the real modes
     (1,965 nodes the same; 12 differing, 10 the converted nodes and 2 through the changed order of two checks, each
     explained); 14 nodes handing the uniform frontend a refused form, all refusal tests; the gate and the built
     pages (the references part R re-linked all link; the two classes named `LeastSquaresBatch` never confused);
     40 of 41 and 28 of 28 mutants. **The surviving mutant is the finding:** no test checked that `newton_cg` reads
     the validation batch's type before its kind (entry 133's change): one row. Fixed with a cosmetic point as one
     more step by an implementer with a narrow orientation, the suite run again. **The two runs the reviewer could
     not finish (the slow tier; the floor) are made by the orchestrator on the final tree**, as in K1 (entry 81);
     the closer's own runs of both were green.
140. **Part R approved and committed on `k4-wip`** (2026-12-03, 16:15 CT). The after-review fix (step R8: the one test
     row; a blank line grouping `_old_fit`'s signature) was made by an implementer whose session ended on an expired
     login with its suite still running; the orchestrator finished the step: read the fix's diff against the
     reviewed tree (four lines, as asked), repeated the remake (identical to the working tree), read the suite
     (1,991 passed, 92,294 subtests; against the reviewer's run of the reviewed tree one node differs, the new
     row), and made the two runs the second review round could not finish: the slow tier (52 passed, 13,076
     subtests) and the floor (the seven changed test files and the four changed pages, all passing). **A mistake
     of the orchestrator's, recorded:** it started those runs with `nohup` and ended its turn, so nothing told it
     when they finished, and the arc stood idle for 35 minutes until the maintainer asked; a detached run is
     started with the harness's background mode, which notifies.

## K5, the plan phase (2026-12-03)

141. **K5's reviewer wrote its first look before the design exists** (`k5/REVIEWER_PRENOTES.md`; seven tools with
     records of today's tree), kept from the implementer until its note is written. **The junk matrix is built and
     is the bar** (1,857 rows: finite junk, `inf`, `nan`, in every padded slot of every input of the engine, the
     held variables, the 19 twins, the oracle and `ut3_unscale_coordinates`): today finite junk is clean but for
     the `'w'` echo and `ut3_unscale_coordinates`; with `inf` or `nan` about two thirds of the rows fail. A
     prototype of about 15 lines (selection in place of the multiply, before the cast) passes all of it but those
     two, with 538 of 550 clean outputs bitwise equal and 12 differing only in signed zeros: selection on entry is
     enough on the configurations built. Kept for the design review: the induction and its precondition; the
     single-operation data-space steps against the dense reference; the keys allowed to move by rounding, listed;
     the program-size gate's points (`W = 3` is a poor one; the compiled program cannot see the shape reads, which
     show in the traced program); the parts in the order tests, masking, refusals and deletions, single operations.
     **A released silent wrong answer, closed by K5, for the maintainer's record:** in 2026.5.0 and today the
     uniform backend packs a ragged sample without checking its widths against the tensor's mode sizes
     (`ut3_apply(data, ww)` with widths (7, 7, 7) on a tensor of shape (4, 5, 6) padded to 7 runs and silently
     drops the extra coordinates). **Open by design (the plan's G1), to be said plainly in K5's texts:** a packed
     array built for other mode sizes at the same `N` is still accepted by the backend, which holds no mode sizes
     for it; the frontend's `PackedVectors` is what closes that. **A public name for the design review, then
     perhaps the maintainer:** a function giving a uniform frame's padded width (entries 91, 136).
142. **K5's design, round 1 (NOT YET, nothing blocking; "the design is right"), ruled.** The reviewer's independent
     junk matrix is clean on the implementer's prototype, the library's own covering design passes with `inf` and
     with `nan` in every padding (2,617 subtests each; 2,599 fail today), and the results under `jit`, in float32
     and through `jax.grad` are finite and bitwise the zero-padded call. Ruled: (a) `ut3_unscale_coordinates`
     selects its TT supercore's padding too ("exact zero in every output's padding" has no exception); (b) the
     comparison with the tree before allows rounding only on the keys measured to move (`f`, `Jp_norm_sq`,
     `f_resolution` of the probe kind), every other key held to equal values; with that the masking and the
     single-operation steps are one part; (c) the always-on tests run the junk twice (finite; `+inf`, `-inf` and
     `nan` mixed) and the slow tier runs the full matrix value by value; (d) the program-size gate is a permanent
     test; (e) `pack_batch` refuses a batch already packed; the engine's refusals of `y` and the full weight lose
     their module prefix with the shared rule; (f) a `PackedVectors` given where one bare array is due is told that
     its `.array` is the packed array; (g) the texts say plainly, as a precondition a backend user keeps, that a
     bare packed array built for other mode sizes at the same `N` is accepted and read wrongly. **Put to the
     maintainer:** the name `sampling_variables.frame_padded_width(frame)` for the new reader of a uniform frame's
     padded width (the implementer and the reviewer each chose it independently).
143. **K5's design approved** (signed off in round 2, 2026-12-03, 17:59 CT; revision 1; no finding left). On the rebuilt
     prototype, with the reviewer's own tools: only the listed keys move against today (530 of 550 arrays bitwise,
     12 signed zeros, 8 by rounding, at most 2.2e-16); its junk matrix clean in every block, `ut3_unscale_coordinates`
     included; 64 of 65 of its refusal rows (the last designed and not prototyped: checked first in part R's
     review). **Built in three parts on the side branch `k5-wip`: T (the tests whose call form changes, on the
     unchanged library), S (the selection masking, the single-operation data-space steps and the shape reads:
     values the same), R (the refusals, the deletions, the texts).** Builders for T and S have been writing their
     step scripts on scratch copies since round 1; a second reviewer, oriented fresh, prepares the build reviews.
     Open with the maintainer: the name `frame_padded_width` (part R's).
144. **From the maintainer's other session (the matcher planning, `dev/validator/FOR_THE_REFACTOR.md`, its ruling 17):
     a transpose's and a two-hole's `c` is of type `Y` and is held by 18 backend wrappers in the engine's `Jp` or
     `r` slot, of type `Y*`; ruled there: it enters as the seed ("enter at the right type").** The maintainer asked
     Claude to check the document and to find the fix a place in this refactor. **Checked on today's tree (the
     library at `614676f9`):** the 18 sites are as listed (12 `HeldVariables(Jp=c)` wanting `JtJp`, 6
     `HeldVariables(r=c)` wanting `Kp`: `probing.py` 171, 355, 410; `apply.py` 216, 313, 365; `entries.py` 231, 332,
     386; `utv_sampling.py` 128, 147, 164; `ut3_sampling.py` 135, 169, 208, 265, 287, 307); the engine's docstring
     records the route as a chosen contract of P12 ("holding any vector of `Jp`'s shape as `Jp` gives `J^T` of that
     vector": the seed step is the data metric of the held vector, the identity when no weight is given); its
     experiment reproduces as written (a turned `c` held as the seed `w_tilde`, wanting `g` or `Kp`, is bitwise the
     transpose and the two-hole at orders `()` and `(2,)`, probe kind, ragged; a held `w_tilde` with a stack `K` is
     refused; `c` held as `Jp` with a full weight of 2 gives `4 J^T c`). **So: no released result is wrong** (the
     wrappers pass no weight; the direct engine route with a weight does what the docstring says), and the finding
     is a type inconsistency with a latent hazard, as the document says. Not checked by either session: the apply
     and entries kinds and the uniform layout on the seed route. **Placement proposed by Claude, for the
     maintainer:** a slice of its own after K7 and before P17 (with the small `from_t3` slice), not inside K5 to K7:
     K5's design is signed off and its part R rewrites the six uniform wrappers (so the slice goes after K5 and
     touches each wrapper once); K6 and K7 are the helpers and the guards; P17 rewrites the examples and the pages,
     P19 the documentation, and the matcher arc lints exactly this, so all three should find the typed route in
     place. **Its design must settle:** the engine's seed entry that carries a stack `K` (today only the private node
     `_Jp.w_tilde` does) and its public name; a public way to turn a forward-order `c` (today `jets._flipped` is
     private); the six doctests and two examples that pass a `Jp` or a `z` where a `c` is due; the "one contract on
     a value" paragraph; and whether holding a `c` as `Jp` is then refused or left as the engine's documented
     linear route. Its evidence is cheap: every one of the 18 wrappers bitwise what it returns today.
145. **Ruled by the maintainer (2026-12-03, 18:08 CT):** "Let's plan it as a slice after K7 and before P17, as
     recommended. Also, yes to the name frame_padded_width." So: (a) **the seed route for `c` is a slice of its own
     between K7 and P17** (entry 144; recorded in `PACKING_PLAN.md` §9 and in the orchestrator's handoff; it has its
     plan phase when it is reached; nothing of it is done inside K5 to K7); (b) **`sampling_variables.
     frame_padded_width(frame) -> int`** is the public reader of a uniform frame's padded width (K5's part R; a
     `TypeError` on a ragged frame).
146. **From the maintainer (2026-12-03, 18:20 CT), decisions of his other session that change this arc's schedule
     (`dev/validator/FOR_THE_REFACTOR.md`, updated; its `DECISIONS.md` ruling 18):** (a) **the `typ.Any` audit
     moves out of Part 1, to the beginning of the matcher arc** (it was to follow K7; it is a pass over the same
     signatures as the matcher's, and its list of the ones that stay starts that arc's list of exceptions): Part 1
     closes with that debt open, by decision; the rule for a slice is unchanged (annotate what Python can express;
     each handover lists what it leaves, with reasons). (b) **P19 fixes what is stale in the two signature-convention
     pages and leaves their grammar to the matcher arc.** (c) On the seed-route slice (entries 144, 145): the
     doctests and examples that pass a `Jp` or a `z` where a `c` is due are left open by him, "to decide with the
     orchestrator when we get to it". Recorded in `K_BRIEF.md` §5, `PACKING_PLAN.md` §9 and the orchestrator's
     handoff. What the end-of-arc discussion with the maintainer still holds: the decision log.
147. **K5's part S stands as three step scripts on a scratch copy** (the selection; the single operations and the
     shape reads; the tests), all light runs green: after the selection alone the battery is 1,336 bitwise and 48
     signed zeros, with no rounding; after the single operations 16 arrays move by rounding, exactly the probe
     kind's `f` and `Jp_norm_sq` (at most 3.81e-16); the junk matrix clean (5,056 runs); the gate flat at `d = 3, 5,
     8` on the compiled and the traced counts; 25 of 25 mutants killed, each input's entry selection dropped alone
     among them (a test makes each of the 12 inputs hostile on its own, the reviewer's point). **Accepted from the
     builder:** `'w'` is selected on exit for every kind; part S changes no message (the whole-supercore reads word
     their failures as today until part R); two tests the design had under part R or had missed turn red with the
     selection and are converted in S (one asserted that `ut3_unscale_coordinates` returns its TT supercore as the
     same object). **A correction to the design's reasoning, for part R's texts:** with selection, selecting after
     the cast gives the same numbers (the selection also discards the `inf` the cast makes), so "select, then cast"
     is not pinned by values; what pins it is numpy's overflow warning in the cast, which the cast test turns into
     a failure.
148. **K5's part R stands as five step scripts on a scratch copy** (parts T and S applied first): the engine's
     refusals, `frame_padded_width` and the rules stated once; the 19 twins; `ut3_unscale_coordinates`,
     `pack_batch`, the oracle, the deletions; the pages; the tests (every node part T left, a new class with every
     row of the refusal table and each named fix run, the released rows, a backend user's walk). Light runs green
     but for one node. **A finding about part S, found by part R's builder:** part S's second step added a
     positional parameter to a private reader of the engine, and a test that calls it by position
     (`test_sampling_variables::TestDeclaredJetSizes::test_the_shapes_are_those_of_the_table`) is red with parts T
     and S applied; part S's light runs did not include that file. Part S's closer fixes the test's call in part S
     and the first full suite run of part S must show nothing else. **Accepted from the builder:** the twins are 19
     (13 and 6), not the 17 the texts count; replacements for six sentences that K5 makes false and the prose did
     not cover; the engine's own five-line adapter over `packing`'s rule core (the oracle's cannot be shared without
     an import cycle); the pages written with plain names where they use no roles. Left to a successor: the steps'
     annotations of the prose's §1, the mutants, the released rows on the built tree, the gate.
149. **Part S re-proven on a scratch copy by its closer, with three fixes in its steps, accepted.** (a) The red test
     of entry 148 (a positional call of a private reader whose signature part S changes): the test's call gets the
     argument; an `ast` scan finds no other outside caller of any private function part S changes. (b) **Part S
     had added a refusal:** the selection combines mask families with `&`, so a frame whose masks are 0/1 floats,
     which ran under the product, raised numpy's `TypeError`; masks are read as bool on the host, and float, int
     and bool masks give the values they gave. (c) **Part S had changed a message:** reading a uniform operand
     whole gave numpy's "inhomogeneous shape" for a ragged direction on a uniform frame where the engine's own words
     came before; a sequence is read core by core, a supercore whole (the gate unchanged); part R drops the branch.
     Left to part R, as found: a `PackedVectors` given to the engine as the sample or a held `Jp` gets the engine's
     `ValueError` on a 0-d shape in part S (Python's `TypeError` before): part R's reader refuses both first. The
     battery extended, as the design asked and the build had not done, to the oracle's query and six twins (380
     arrays: 355 bitwise, 25 by rounding, exactly the oracle's probe `f`, `f_resolution` and `Jp_norm_sq`); 26 of 26
     mutants killed, a mutant now counting as killed only when a test fails and not when the run errors.
150. **K5's part T approved and committed on `k5-wip`** (2026-12-03, 23:51 CT; signed off in round 1, no blocking or
     should-fix finding). The reviewer's evidence: the suite twice with both witnesses (the base's tests and part
     T's: 1,997 nodes the same by node and subtest label, 5 new); the values on the real modes (794,921 hashes:
     1,990 nodes the same, none differing only in padding, 7 differing and none of them a change of value: three
     `jit` nodes whose packing now happens outside the trace, three harness nodes that no longer call `pack_batch`
     on an entries batch, one that packs its batch itself; the engine's inputs the same in all seven); 12 nodes
     still handing the uniform backend what K5 refuses, all on the list of 21 left (183 on the base); the AST diff;
     14 mutants on the identical library with no kill lost on a path K5 keeps. The entries slack test rightly has
     no second negative control (no sample input with an edge to remove).
151. **From the third K5 reviewer's preparation for part S, ruled before the handover.** Its tools on a copy of part
     S: the junk matrix clean; `jax.grad` with respect to each of 17 packed inputs with `inf`, `-inf`, `nan` or 1e30
     in its padding, plain, under `jit` and in float32: finite, its padding exactly zero, its real block bitwise
     the zero-padded gradient (13 bad cells on the tree before); part S's gate test fails all 16 subtests on the
     tree before. **Outcomes of today that part S changes, found by 195 malformed calls on both trees:** (a) a 0-d
     array or a Python float as the sample, a held variable or a direction got Python's `TypeError` or numpy's
     `IndexError` and gets the engine's own `ValueError` on its shape: **accepted** (a wrong shape is a
     `ValueError` by the layer's rule, the words are the library's, and part R's reader, which refuses sequences,
     does not come first for a 0-d array): listed in part S's handover. (b) `ut3_unscale_coordinates` with masks of
     the wrong shape or a TT supercore of the wrong rank ran (its masks were never read) and now raises numpy's
     broadcast error: **accepted as a refusal** (a structural error always errors), **with the library's own words
     owed in part R** (a shape check before the selection). (c) numpy's own words for malformed masks change:
     noted. **A gap in the release gate, repaired:** part S's slow rows (the junk matrix value by value) are in
     `tests/test_sampling_uniform.py`, which the gate's slow step and the project guide's release command did not
     run: `run_gate.sh`'s slow step now names it; the project guide's command is P19's to bring in line. Noted for
     the review: under jax the product masking of the tree before does not leak junk from the stores or the
     directions (only from `w`, `y` and the full weight), so a hostile test of the stores must run on numpy to pin
     the selection; part S's tests do.
152. **Part R finished on a scratch copy by its closer (2026-12-04, 02:45 CT), on part S's final steps; four points
     ruled.** Added as steps: the steps' annotations (`R6`: 18 `typ.Any`s become `RaggedOrPacked` or the written
     union); what part S handed over (`R7`: `ut3_unscale_coordinates` checks the parts of `x` before any selection,
     two rows added to the refusal table and marked for the reviewer: its TT supercore not one array, a `TypeError`;
     a part of the wrong shape, a `ValueError` naming the part, the shape found and the shape expected; part S's
     core-by-core read of a sequence dropped, every uniform path to it closed; tests pinning a `PackedVectors`
     through the twins and a number as the sample or a held `Jp`). **(1) The design's test item 5 had not been
     built** (the 18 twins and the oracle with `inf` and `nan` in the padding): built (`R8_item5`): accepted.
     **(2) The design's mutant M13** (the oracle selecting after its metric) **computes the same values**; what kills
     it is a test run with warnings as errors, a zero beside an `inf` in the padding: accepted, as for the cast in
     part S. **(3) A Python float as the sample:** entry 151 (a) put it with the 0-d array (`ValueError`); after part
     R the reader refuses it first with a `TypeError` ("not one array"), the 0-d array keeping the engine's
     `ValueError`. **Ruled: the table's behaviour stands** (it is the arc's rule: not an array at all is a wrong
     container, a `TypeError`; an array of the wrong shape a `ValueError`); 151 (a) holds for part S alone and for
     the 0-d array after part R. **(4) `_with_K` returns the full weight in the form given:** annotated
     `typ.Optional[RaggedOrPacked]` in and out where the prose had the written union: accepted (form in, form out
     is what the `TypeVar` is for). Also from the closer: a test of the frontend's deleted width row
     (`test_packed_frontend`, row U6) was red on the full chain and in no list: converted in part R's test step; a
     return comment that said a 0-d array where the function returns a numpy scalar, corrected in the step and the
     prose. Light runs on the final copy: 51 test files each alone green, every battery array bitwise part S's, the
     gate flat, 53 of 53 mutants killed, the released rows as designed (a ragged mode wider than its width, dropped
     silently in 2026.5.0, is refused; the same packed by the caller is the stated precondition).
153. **K5's part S approved and committed on `k5-wip`** (2026-12-04, 04:25 CT; signed off in round 1, no
     blocking or should-fix finding). The reviewer's evidence: the suite with both witnesses (2,006 passed, 95,078
     subtests; by label 1,998 nodes the same, 12 new, 2 with more labels (74, every one the `'w'` echo), 2 whose
     labels carry a line number that an import's removal moved); the values on the real modes (109 nodes differ
     from part T's run and **a dual-engine witness explains every one**: 357,974 engine calls of the suite replayed
     on a frozen copy of part T's library and compared output by output: rounding only in the uniform probe kind's
     `f` and `Jp_norm_sq`, signed zeros, junk zeroed where the input held junk, every ragged call bitwise, no
     refusal added or removed beyond the accepted list); 195 malformed calls (25 change outcome, all in the
     handover's list); the junk matrix; `jax.grad` with respect to 17 inputs; the gate flat on both jax releases
     and its test failing on the tree before; the floor; 39 of 43 mutants killed. **The exit selection is pinned**
     (a mutant keeping it only for `'w'` is killed by the layered control of `TestKpAtTTSlack`). **Minors, carried
     to K7 (the guards and their coverage):** a test with unequal padded bond widths (a swap of where the two TT
     widths are read survives: it could only refuse a valid input wrongly); the dtype of the uniform one-hot
     `'w'`; a test pinning that 0/1 float masks run (the closer's C-2). Corrections of record: the tally differs in
     16 nodes by label, not 14; the builder's mutants were 25, the closer's M8 the 26th.
154. **The first read of part R (the third reviewer, static, on a copy; 2026-12-04, 04:32 CT): no blocking
     finding; one should-fix, ruled.** Its checks: the refusal table 65 of 65 rows; 195 malformed calls, part S
     against part R: 17 that ran are refused, each a designed row, 72 now carry the table's words, nothing the
     design keeps is refused; 550 of 550 clean-input arrays bitwise part S's; the junk matrix clean; the 21 nodes
     part T left all converted or replaced as designed. **The finding: entry 152's claim that every uniform path to
     the dropped core-by-core read of `_core_shapes` is closed is false for the stores:** the reader refuses a
     sequence as a sample, data, weight or direction, but a uniform frame whose `U`, `L` or `R` is a tuple or
     list of slices (or a point whose `G` is one) still reaches it, through the engine, a twin and the oracle;
     with the branch dropped, a ragged one gets numpy's "inhomogeneous shape" again. **Ruled: part R keeps part S's
     branch** (a sequence is read core by core, so that the engine's own words answer it: the behaviour reviewed in
     part S), with a docstring that says truthfully what reaches it and a test that pins the words; **refusing a
     uniform frame's store by its container is a new refusal the design's table does not have: it goes to K7 (the
     guards)**, with its row and words reviewed there. Not a regression (part S and the tree before behave so).
     Noted for the build review: the rules stated once (`y`, the full weight) raise without the engine's prefix,
     by the prose's own wording.
155. **Entry 154's ruling withdrawn in part, on the closer's evidence (2026-12-04, 04:33 CT).** The closer
     did not build it and traced the case instead (the reviewer's script on both trees, and an instrumented
     `_core_shapes` counting its calls on a sequence under a uniform frame): on part R **no store reaches the
     sequence branch** (part R's first step gives the stack check its own uniform read of each store whole; the one
     uniform call left is the sample's, already refused unless it is one array); and **part S's branch never
     answered a ragged store in the engine's words**: `_read_setting` reads the store's shape first and numpy's
     "inhomogeneous shape" is raised there, on part S and on part R alike (part S's C-3 case was a ragged
     direction, not a store). So keeping the branch would change nothing, and the docstring 154 asked for would be
     false. **Ruled: the branch stays dropped, as built; its docstring ("only one array reaches here") stands; the
     build notes say what is true** (a store given as a sequence is not refused: equal padded slices run because
     numpy stacks them; ragged cores get numpy's `ValueError`, unchanged from part S and the tree before); **a test
     pins that behaviour** (the type only for the ragged case, the words being numpy's; the padded slices bitwise
     the array's result); the refusal of a uniform frame's store by its container stays K7's, as in 154. The
     fourth reviewer checks the trace independently. My ruling in 154 took a claim about the built tree from a
     static read without having it traced: a reach claim is settled by a trace before it is ruled on.
156. **Part R on the working tree (2026-12-04, 06:17 CT): the suite green (2,033 passed, 7 skipped, 1 xfailed,
     95,183 subtests; 40 nodes differ from part S's log, all part R's), the gate, the slow tier on three files; the
     floor green but for one node, ruled.** The test added for entry 155 pinned a ragged store on a uniform frame as
     numpy's `ValueError`; on the local floor's numpy 1.22 a list of ragged cores silently becomes an object array
     and the engine's reader raises `IndexError` (numpy 1.24 and later raise the `ValueError`; CI's floor leg
     resolves to 1.26). **Ruled: the test accepts either exception** and says why: it pins that the call errors and
     is not yet refused by the library, not numpy's choice of type; K7's refusal of a store by its container makes
     the type the library's own (added to K7's list: the type varies by numpy generation today). **From the fourth
     reviewer's preparation, built as one more step (`R9`, tests and texts only):** a test that each twin refuses
     each of its per-mode arguments (18 rows: a mutant in which the probe Hessian twin converts a ragged `c`
     itself survived every test before it); `ut3_full_sum` given the junk like the other twins (the test's
     docstring had said it masks by a product: it is one engine call); the prose's "Unchanged" paragraph corrected
     (the words for `y`, the full weight and the block weight change on the ragged layout too, the rule being
     stated once). A slip found by reading the tally: a test class nested in another, moved. Row E7's second
     ending (it tells a probe kind's held `f` about "an apply or entries c") is the signed-off table's wording:
     left, named for K7 or P19. The closer being at the end of its context, a fresh agent writes the handover from
     its records.
157. **K5's part R signed off by its reviewer in round 1** (2026-12-04, 09:40 CT; no blocking or should-fix
     finding; "K5 can be squashed and pushed as it stands"). Its evidence, on the final tree: the suite with both
     witnesses (2,034 passed, 7 skipped, 1 xfailed, 95,202 subtests: the builders' count plus `R9`'s node); the
     tally against part S (every difference part R's; the two classes that lost subtests diffed: no assertion
     lost); **the dual-engine witness: 357,169 engine calls bitwise part S's, 45 newly refused and every one a row
     of the table**, no rounding or signed zero; the refusal table 150 of 150 rows (whole message, the named fix
     run, again under `jit`); a backend user's walk; the surface, the imports, the `typ.Any`s; the gate, the
     slow tier, the floor; the trace of entry 155 made independently (no uniform path reaches the dropped branch);
     106 of 110 mutants killed (the survivors a designed control and three gaps below), all 21 of the family "a
     twin converts one ragged argument itself" killed. **Ruled on its minors: four are fixed in K5, as one more
     step (`R10`) by a fresh fixer, with a full suite run after it:** the annotations of `y` and the full weight
     admit a number where a number runs (the maintainer's rule: the type written is exactly true); **two trailing
     comments in `optimizers.py` that a shortened name moved out of their column are put back** (comments are
     content: I looked at the diff myself; the fixer scans part R's diff for the same slip elsewhere); the store
     test also asserts the message is not the library's; three test rows that kill the reviewer's surviving
     mutants (scales of another `d` for `ut3_unscale_coordinates`; the twin's name and the named fixes asserted
     exactly; an E1 row with `y` given). **Carried:** the fixes of rows E8 and E9 name the converters without the
     widths (on a point padded wider than its default ranks the named fix meets E12 next) and E7's second ending:
     K7 or P19; a header slip in a record.
158. **K5's part R approved and committed on `k5-wip`** (2026-12-04, 10:34 CT), after the fix step `R10` and
     the reviewer's second look (SIGN OFF, no finding). `R10`: the annotations of `y`, the full weight and the
     values the steps pass on admit a number where a number runs (the fixer established by a script which functions
     do: apply and entries, not probe; the reviewer ran a number through each of the 12 annotated parameters); the
     two comments in `optimizers.py` back in their column; **by my ruling on a case the fixer raised, part R's
     new signature of `_check_data_space` gives its long type its own group** (the signature page's rule against a
     staircase; two body comments one column apart on separate statements left as they are); the store test
     asserts the message is not the library's; three test changes that kill the reviewer's three surviving mutants
     (the refusal class now asserts that a message ends with its fix, where it asserted containment). The library
     diff of `R10` is annotations, one import and spaces: the same AST with annotations stripped, the same comment
     texts. The suite on the tree with `R10`: 2,034 passed, 7 skipped, 1 xfailed, 95,204 subtests. Left for the
     `typ.Any` audit: `Jp_norm_sq_step`'s `Jp` also runs with a number.
159. **A third session of the maintainer's writes documentation in this working tree** (his message, 2026-12-04,
     10:51 CT: limited to `docs/` and `dev/howdoi`, additive only in `docs/`). Handled as the planning
     session's files are (entry 138), with what is particular to `docs/`: no folder-wide staging of `docs` or
     `dev`, in commits or in backups (part R's backups staged `docs` as a folder through a temporary index: no
     longer); its untracked pages are read by the gate's page doctests and by Sphinx, so a failure there is told to
     the maintainer and not fixed by this arc, and the docs steps run on a copy made from the commit when its pages
     are in the way. Written into the agents' brief and the resume file.
160. **K6's plan phase started** (2026-12-04): the reviewer's first look written before the note
     (`k6/REVIEWER_PRENOTES.md`), the design note revision 0 and its texts (`K6_DESIGN_NOTE.md`,
     `k6/prose_edits.md`), the review of the note under way (11:55 CT). Both found that the plan's few lines on K6
     predate K1 to K5: the six kind-switched helpers (none released) become thirteen functions; the examples' and
     two pages' call lines must be converted in K6 for the gate; "bitwise against the function it replaces" is a
     battery kept as a record. **Told to the maintainer:** the plan's ruling on the geometry member
     `aligned_padded_frame` (four elements always, `timing` always passed) withdraws a sentence of 2026.5.0's
     documentation ("a member without `timing` keeps working"); proceeding as the plan rules unless he says
     otherwise, with the change on P19's list. Three decisions the designer marks for the orchestrator (the member's
     refusal; the refusals beyond the plan's one; `apply_rescale_coordinates` passing `y` through) are ruled after
     the reviewer's view.
161. **K6's design, round 1 (12:02 CT): NOT YET, three should-fix findings; my rulings on the designer's three
     questions, after the reviewer's view.** The substance holds under the reviewer's own tools (425 old arrays
     paired with new: bitwise). **O1, the geometry member:** a member without the `timing` keyword is left to
     Python's `TypeError` (a wrapper would hide errors raised inside a member; reading the signature is what K6
     deletes); **a return of another length than four gets the library's own `ValueError` naming the protocol, by
     one helper at both call sites** (the reviewer found the public `padded_start` passing a two- or three-element
     return through silently). **A correction of what I told the maintainer (entry 160):** in 2026.5.0 the member
     returned two elements; P16 on this branch already added the centers, so every released custom member is
     already broken on the branch before K6: K6 does not withdraw the promise, it words the refusal; the upgrade
     note is P19's either way. **O2:** all the refusals beyond the plan's one accepted, the flagged one included
     (data at another jet shape than the `order` given); `order` stays in the coordinate rescalings for one
     signature across the family, their docstrings saying it is read only to check `y`. **O3:**
     `apply_rescale_coordinates` returns `y` as given: as designed. **The findings, all taken:** the backend
     refuses a count mismatch among per-mode objects paired by index (a `y` missing a mode was divided by another
     mode's scales, in both tiers); a page sentence about the member's return that the design had missed, and a scan
     for the rest; `t3_unscale_coordinates` given a uniform `x` refused naming its twin. Recorded as not closable:
     a sample with no jet axes has its `W` axis scaled as a jet axis (the function is not told `len(W)`).
162. **K6's design signed off in round 2 and approved** (2026-12-04, 12:19 CT; `K6_DESIGN_NOTE.md` revision 1,
     `k6/prose_edits.md`, `K6_DESIGN_REVIEW_r2.md`). The reviewer rebuilt both prototypes: 359 arrays bitwise on its
     own record; part A changes no verdict or word of the old names (352 rows); the table 149 of 149; its own
     `ast` walk agrees with the designer's scan of index pairings. A member returning a list of four is a
     `TypeError` (it can only come from K6's own protocol: every older member fails the count). Two minors for the
     builders: the member's refusal says "a tuple of four elements"; three test texts that state the member's old
     arity are rewritten with their tests in part R. **The build: three parts on the side branch `k6-wip`** (A, the
     new functions beside the old; T, the call forms converted on A's library, the examples' and two pages' call
     lines with them; R, the end state), each as step scripts, each reviewed by a fresh reviewer. What the reviewer
     named as taking the most care: part T's 34 call sites that pass the kind as a variable, and the new tests,
     which the note describes and does not write.
163. **From the K6 build reviewer's preparation** (2026-12-04, 12:34 CT; its tools on the designer's prototype of part
     A: 359 arrays bitwise, 5,620 battery cases, 94 of the table's 149 rows being part A's; a witness of the values
     at K6's functions per test, validated on planted wrong-kind conversions). Three points, ruled: **(1)** part
     T's bar is "the old names only in the nodes whose subject is today's `kind` argument" (part R's table), and
     none at R: not "no old name left at T". **(2)** The converters' test loops over kinds include `'entries'`,
     which gets no successor: at T those subtests keep the old call (they are part R's to remove with their
     subject); an identity stand-in that keeps a subtest's label and tests nothing is not acceptable. **(3)** Both
     frontend faces read the last axis of every sample member before any member is checked, so a number in the
     sample gets a raw `IndexError` (today's function does the same): the new faces are K6's own code, so **part R
     orders the checks (the members' form before their widths) with a row in the table**, marked as added after
     the design's sign-off, for the build reviewer to judge.
164. **K6's part A built and on the working tree** (2026-12-04, 13:35 CT; uncommitted; backed up on the remote). Four
     step scripts on the designer's prototype fragments verbatim (the prose's texts regenerate identically); the new
     tests written by the builder. The suite: 2,055 passed, 7 skipped, 1 xfailed, 95,790 subtests; 25 differences
     from K5's final log, all named (22 new nodes; one pinned-list test renamed, since a count in its name would be
     false at one of the parts; two tests that loop over a module's public names gain subtests). The battery 5,620
     cases bitwise; today's names unchanged in every verdict and word; 94 of the table's 149 rows (the rest part
     R's); 14 of 14 mutants. **Ruled:** part A's value tests of the new functions overlap today's tests once part T
     converts them: **part R folds them into the converted classes**, keeping every assertion that is not a
     duplicate. Noted: until part R, the frontend's new docstrings say a wrong container for the scales is a
     `TypeError` while `check_coordinate_scales` still raises today's `ValueError` (its change is part R's).
165. **K6's part T built on a scratch copy** (2026-12-04, 14:54 CT; twelve step scripts; light runs only, while part
     A is reviewed). The 93 test calls converted; the 34 sites that pass the kind as a variable tabulated (kinds per
     site, the function each maps to); each converted file run on part A's tree and on part T's with a witness of
     every call of an old or new K6 function (the arguments' and the result's hashes, per test): no node differs;
     the witness validated on three planted wrong conversions (one of which passes its test: entries norms sent to
     the apply face). The `ast` of the 11 converted test files equal to part A's once old and new calls are folded
     to one form. 17 old-name calls left in the tests, each in a node of part R's table or the converters' entries
     case (entry 163). **Ruled:** the examples' seven docstring and comment lines that name the old converter are
     renamed in part T, as the reviewed prose (§4) has them (my brief said "the call lines only": the prose governs:
     a comment naming a function that part R deletes would be false); the tests' docstrings and comments naming the
     old functions are part R's.
166. **K6's part A approved and committed on `k6-wip`** (2026-12-04, 15:23 CT; signed off in round 1, no blocking or
     should-fix finding). The reviewer's evidence: the library byte-identical to its own build of the designer's
     prototype; the suite on a frozen copy with its witness (the builder's counts; by label 2,039 nodes unchanged,
     22 new, 2 with more subtests, 1 renamed); the old names unchanged (360 rows in verdict and whole words, 644
     arrays bitwise); the new functions bitwise the old on the designer's 5,620 cases and on 3,688 more of its own
     (empty stacks, jet shapes with zeros, `d = 1`, float16, complex and integer data, mixed precisions, jax eager
     and under `jit`, float32 and x64); 29 of its own mutants and the designer's 14 killed; the floor, the
     dispatch file included. The new tests each against an independent reference. **Accepted with a condition on
     part R:** until part R the new frontend docstrings say a wrong container for the scales is a `TypeError`
     while it is today's `ValueError`: part R's frontend test adds the container rows with the designed words for
     both faces. **Noted for the machine:** during the reviewer's suite, free memory fell to about 2 GB (a light
     run of another agent of this arc and a Sphinx build of another session at the same time): an agent told
     "light runs only" checks free memory before each and keeps to one process; the maintainer is told that the
     documentation session's Sphinx builds share the machine with this arc's suites.
167. **K6's part R built and proven on a scratch copy by light runs** (2026-12-04, 16:28 CT; eleven step scripts: the
     library by the designer's prototype steps copied by `ast` into the step form; the pages; the tests). The table
     151 of 151 (the 149 rows and entry 163 (3)'s row for each frontend face); the battery 5,620 cases bitwise
     against the commit before part A; the three dead copies removed with the syntax tree otherwise equal; no call
     of a deleted name anywhere; every changed test file green alone; every difference of node and subtest label
     from part T in the design's table, in the fold of entry 164, or in a test that loops over a module's shrunk
     list of public names; 12 of 12 mutants. Part T's suite on the working tree meanwhile: identical to part A's
     node for node and label for label (2,055 passed, 95,790 subtests). **Ruled on the builder's point:** subtest
     labels and local names in `tests/test_dispatch.py` that still carry the old functions' names **are renamed in
     part R** to names that exist (a label naming a deleted function sends the reader of a failure looking for
     it), the label changes listed in the handover beside the design's table. **For the build reviewer to judge:**
     the words of the row added by entry 163 (3) (a number among the sample's members: a `ValueError` on its
     shape, by the ragged layer's rule that a number is read as a 0-d array (entry 89), where the uniform reader's
     rule (entry 152) made a Python float a `TypeError`); the pages' paragraphs re-wrapped where the prototype's
     replacements left lines over 120 columns. The builder being at the end of its context, a successor takes the
     tree after part T's commit.
168. **From part R's reviewer's preparation** (2026-12-04, 16:47 CT; its tools on its own remake of parts T and R: no
     value moves (the battery; 359 arrays; 41 rows on the member and the optimizers' results with a padded start
     and the cone); 151 of 151 rows, 146 of them again with the arrays traced under `jit`; the member's refusals
     through all three call sites; the surface, imports and `typ.Any`s exactly the design's; 20 of its own mutants
     as expected and the builder's 12). **Its two decisions on entry 167, accepted:** a number among the sample's
     members is a `ValueError` (on the ragged layer the sequence is the container and a number is read as a 0-d
     array, so only the shape is wrong; entry 152 was about a float standing where the whole one-array sample is
     due: the two rules do not pull apart); re-wrapping a page's paragraph is acceptable (a Markdown paragraph's
     line breaks carry no meaning; the words equal the prose token for token; the glossary's table row kept on one
     line), the rendering still to be read. **For part R's successor, before the tree:** one assertion lost in the
     fold is restored (the shape of probe norms given as a tuple); the label and local renames of entry 167, which
     are not yet in the steps, with their list. **Carried to K7:** `None` or a string among the sample's members
     gets the shape's `ValueError` where the layer's rule would make it a `TypeError`; a list or tuple member of
     the sample is accepted while the scales' are refused (the design leaves sample members unchecked: a question,
     not a finding).
169. **K6's part T approved and committed on `k6-wip`** (2026-12-04, 18:35 CT; signed off in round 1, no finding).
     The reviewer's evidence: no library line between its frozen trees of A and T; the suite with its witness
     (2,063 nodes the same by node and subtest label); **the witness per node: 13,530 calls of K6's functions on
     each side, 0 nodes differing** (184 with the same values through the new names; a call converted to the wrong
     kind's function would show as another kind or a raise); the old names called at run time only in the 8 nodes
     the handover lists; the converters' entries case an honest keep (the old function runs and its result is
     asserted as before); 11 mutants killed before and after the conversion, no kill lost; the two pages and the
     six examples on both trees; every dict keyed by the kind, and the subprocess scripts the witness cannot reach,
     read by hand.
170. **K6's part R on the working tree** (2026-12-04, 19:19 CT; steps `R1` to `R12`; 21 files; uncommitted; backed up
     on the remote). The suite: 2,047 passed, 7 skipped, 1 xfailed, 95,856 subtests. Against part T's log about 50
     nodes differ, each in the design's table, the fold, a loop over a shrunk list of public names, the closer's
     label list, or new tests and rows: **but for three, accepted:** two tests that loop over the library's literal
     `jet_contract` call sites, labelled by file and line, lose exactly the two sites inside the deleted dead
     copies (93 to 91 subtests; the module-level originals keep their sites and strings, so no string loses
     coverage); one label that carries a line number of `optimizers.py` moves by the three lines part R adds above
     it. No assertion changed in any of the three. (K5's part S had the same kind of difference: a label carrying a
     line number.)
171. **K6's part R closed** (2026-12-04, 21:28 CT; `K6_partR_HANDOVER.md`): the gate without its suite green (349
     module doctests, 48 pages, 14 examples with output equal to part T's but for timings); the slow tier on three
     files (81 passed, 28,795 subtests); the floor; the battery bitwise against the commit before part A; 151 of
     151 rows; 12 of 12 mutants. **Sphinx `-W` on the working tree gave one warning, in the documentation
     session's untracked page (`docs/howdoi/index.md:125`, a local id not found in `howdoi/orthogonalize`): not
     this arc's, not fixed, told to the maintainer; on a copy made from the commit and the steps: 0 warnings**
     (entry 159's rule, used for the first time). The built HTML has no role pointing at a deleted name.
172. **The maintainer's relay of the documentation session's caution** (2026-12-04, 22:16 CT): the warning of entry
     171 is fixed there; its pages are drafts in progress (seven writers), and a warning under `docs/howdoi/`
     during that time is likely transient and its own; building from a copy of the commit is the right approach.
     **Made the rule of this arc:** the gate's docs steps (the page doctests, Sphinx `-W`) are always run on a copy
     made from the commit plus the part's steps, never on the working tree. Written into the agents' brief and the
     resume file.
173. **K6's part R signed off by its reviewer in round 1** (2026-12-04, 23:14 CT; no blocking or should-fix finding;
     "K6 can be squashed and pushed as it stands"). Its evidence: the remake equal to the working tree; the suite
     with the value witness (the closer's numbers); the tally by label (52 nodes differ, each on the list it wrote
     from the design before seeing the build, or a renamed or folded destination of a listed node, or one of entry
     170's three, which it checked site by site); **no value moved** (the battery; 359 arrays; 41 rows on the member
     and the optimizers with a padded start and the cone; **of 13,048 calls of the helpers in the suite with an
     input part T also recorded, 13,030 identical, the other 18 the designed change of the scales' container from a
     `ValueError` to a `TypeError`**); 151 of 151 rows, 146 again under `jit`; the member through all three call
     sites; the fold assertion by assertion; its 20 mutants and the builder's 12; the static checks; Sphinx on a
     copy, the three changed passages rendered whole; the slow tier serially (81 passed, 28,795 subtests); the
     floor. **Its one minor is fixed in K6, as one more step (`R13`, texts only):** a docstring and a comment that
     still say "the frontend's two `rescale_coordinates` functions" in code font, naming a function that no
     longer exists (the signed-off prose's own words: changed after the sign-off, marked so); I read the step's
     diff myself in place of a second review round.
174. **K6's part R approved and committed on `k6-wip`** (2026-12-04, 23:16 CT; `816e8199`), with step `R13`: I read
     its diff on the tree (the docstring's and the comment's two lines each; no library text names a deleted
     function; the modules import; the frontend's public list holds the two new names and not the old). K6 is
     complete on the side branch: A `25b8ef96`, T `b066ec96`, R `816e8199`.
175. **K7's plan phase** (2026-12-05, 03:07 CT): the reviewer's first look written before the note
     (`k7/REVIEWER_PRENOTES.md`), the design note revision 0 (`K7_DESIGN_NOTE.md`, `k7/prose_edits.md`), the review
     under way. **Both measured, independently, that the maintainer's concern is real today:** of about 41,600
     uniform engine calls in the suite, 7% see junk in the padding and 0.4% non-finite junk; the optimizers see
     none. **No genuine leak in the sampling layer under hostile padding** (the reviewer: 19 failing nodes, the
     designer: 30 and 5; each a test of canonical output, a comparison of padding, a raw primitive under its
     precondition, a negative control, or the bug below). **A library bug found by the flip:** the frontend
     `LocalModel`'s same-frame guard compares uniform frames unmasked, so a tangent whose frame differs from the
     model's only in the padding is wrongly refused in safe mode: fixed in K7 (it refuses nothing that runs today).
     **The design departs from the plan's "test helpers":** the tests build uniform objects mostly by the library's
     constructors (hundreds of call sites), so it proposes a test-only plugin installed from `conftest.py` that
     (1) puts junk in the padding of what a test builds and (2) writes `inf`/`nan` into the padding of every input
     at the engine's, the oracle's and the unscaling's doors. **This is a decision about how every test runs: it
     goes to the maintainer with a recommendation, after the reviewer's view** (asked for both sides: what a
     wrapped library costs in trust, and the alternatives: helpers only, an explicit conversion of the call sites,
     the door alone, a plain and a hostile run in CI). The designer's three other questions (refusing a frame's
     stores by their container; the uniform corewise optimizers returning the start's padding junk, to the
     backlog; `None`, string or list members of a sample refused) are mine, after the reviewer's view.
176. **K7's design, round 1 (2026-12-05, 03:24 CT): NOT YET: one blocking finding, five should-fix; the substance
     holds under the reviewer's own tools** (its census of failures under hostile padding equal to the note's node
     for node; the bug in the frontend same-frame guard reproduced; the eight compile-once tests green under the
     prototype plugin). **Blocking:** the plugin's door passes a call through unread when its own code raises, so a
     broken plugin is silent (shown: a selection mutant killed 6 times with the door working, 0 times with it
     raising, nothing reported). **My rulings.** *O1, the mechanism:* **put to the maintainer** (a plugin that wraps
     the library in every test run), with the designer's, the reviewer's and my recommendation for it under the
     reviewer's conditions (the blocking finding and the bypass by a new import form fixed; a test file for the
     plugin itself; a switch, a line in the report header; the gate run with the plugin on and off, and one run
     without it kept in the release checklist; the note says what each layer does not reach); the revision of the
     note proceeds on that option, marked provisional; **nothing of the fixtures is built before his answer.**
     *O2:* a frame's stores are refused by their container, both layers (a `TypeError`), the public readers that
     reach the refusal named in the table and one test row through a reader; a jax array or a tracer as a store
     reads as one array. *O3:* the uniform corewise optimizers and projection passing the start's padding through:
     registered as KNOWN with its reason and the fix named (one selection in the corewise retraction), the audit of
     the uniform retractions being the backlog's; the KNOWN and BACKLOG entries each carry a reason, so that the
     buckets cannot grow silently. *O4:* `None`, a string or a list as a member of a sample is refused with a
     `TypeError` on the frontend rescalings, **and on the backend faces too** (a `None` member there returned an
     array of `nan` of the wrong shape, silently). **The refusal rows whose named fix is "its `.array`"** (true only
     of a zero-padded object): the words name `.unpack()` where the function takes a ragged object, or state the
     precondition; the fix is run on a hostile object. **`corewise_equal` with `nan` in the padding** (an object
     unequal to itself; a released method on the uniform tensor): no change of behaviour in K7; the two docstrings
     say that the stored arrays are compared, padding included, with numpy's rule for `nan`; whether equality of
     uniform objects should read the real parts only is kept for the discussion after the arc. The other
     should-fix findings and minors of the review are all taken (the meta-test classifying every module and
     failing on an unclassified one; its cases asserting that the junk landed, with a clean run that is clean and
     non-finite junk where a mask is held; an identity scan against a bypass of the door; the same-frame fix
     comparing the masks too; a transpose's padding judged by masks derived from the input frame).
177. **The maintainer on K7's mechanism** (2026-12-05, 03:55 CT; his words: "This feels like an overly complicated
     solution which arises when trying too hard to satisfy mis-specified constraints ... Automatically preventing
     drift in the uniform layer padding is a small goal in the grand scheme of the library, but the proposed
     solution involves a complete restructuring of the way testing is done."). **I agree and withdraw the
     recommendation of entry 176 for the plugin.** What went wrong in my judgement: I let a proxy become the goal
     (the share of the suite's engine calls that see junk) and passed on a number that flattered the plugin (six of
     eight selection mutants surviving) which was measured with the dedicated junk tests switched off: those tests
     exist, since K5, and are what pins the invariant. **From the goal:** after K5 the invariant lives at a few
     doors (the engine, the oracle's query, the unscaling), each selecting by its mask on entry and on exit, pinned
     by dedicated tests and their mutants. What is unguarded is narrow: a new public uniform function with no junk
     case; code outside the doors that reads padded data given by the caller (the same-frame guard's bug; the
     frontend methods, the local models and the optimizers see no junk in any test today); an edit on a path the
     dedicated tests do not run. **The lean design, recommended to him:** (A) one coverage test: a registry of the
     public uniform sampling surface (the plan's list, enumerated from the modules so that a new name without a
     case fails, and a short hand-written list of the frontend's entry points), each case run with hostile and
     with clean padding built by the test itself, real parts bitwise equal and output padding zero; (B) the plan's
     literal reading: the few shared test helpers hostile by default with a keyword to opt out; (C) the rule
     written once in the testing page; (D) what never depended on the mechanism (the guard's fix, the refusals,
     the carried tests). No plugin, nothing wrapped, no classification of every module (that ruling of 176 is
     withdrawn too: a new module is a stated residual). The second implementer is redirected: it writes the lean
     design as revision 1 with six measurements for his decision (among them the mutants with the dedicated tests
     left on, and what the lean design does not catch that the plugin did). His confirmation is pending; nothing
     is built.
178. **The maintainer confirms the lean design for K7** (2026-12-05, 04:20 CT: "This sounds about right."): one
     coverage test (the registry), the shared test helpers hostile by default with an opt-out, the rule in the
     testing page, and the items that never depended on the mechanism. No plugin. The design proceeds on it:
     revision 1 by the second implementer, round 2 by a fresh reviewer, my approval, the build.
179. **K7's design, revision 1, on the lean design** (2026-12-05, 04:26 CT; `K7_DESIGN_NOTE.md`, about 250 lines;
     `K7_DESIGN_RESPONSE_r1.md`). **The measurements the maintainer's question called for:** (1) today's suite, with
     its dedicated junk tests left on, kills all 18 mutants (each of the 13 inputs' entry selections, the exit
     selection, the oracle's and the unscaling's selections, a product mask): revision 0's "6 of 8 survive" was
     measured with those tests deselected; (2) the registry alone kills all 18 too (a product mask on one store
     only because its core junk is non-finite: with finite junk, 0 failures; a junk writer that writes nothing
     fails 34 rows); (3) the registry finds the same-frame bug on today's library; (4) the four shared helpers
     made hostile: 5 nodes fail, all negative controls that need finite junk written at their fixture; (5) the
     registry: 22 enumerated names and 34 hand-listed frontend entries, 63 rows of which 4 are known gaps, 2.0
     seconds; (6) what it misses that the plugin caught, stated. **Ruled on the implementer's two points:** a list
     as a member of a sample is refused on the rescalings (it runs today only there, where the arithmetic turns it
     into an array; nowhere a sample is sampled does it run); **the ragged engine, `t3_probe`, `t3_apply` and the
     oracle crash on a list or tuple member of a sample (an `AttributeError` deep in a contraction): the member
     rule is applied in the engine's stack check, in K7**, a crash becoming the library's `TypeError`, if the
     reviewer finds it as small as it is drafted. For P19: the same-frame guard has shipped unmasked since
     2026.2.0: a "Fixed" line. Round 2 goes to a fresh reviewer.
180. **K7's design, round 2 (2026-12-05, 04:41 CT): NOT YET, three small should-fix findings; "the lean design is the
     right size for its goal, and its measurements held"** (a sample of four mutants killed by today's suite, by
     the tests the note names, and by the registry alone; a new name without a case fails; the helpers' tests of
     the dispatch file green on the hostile-helper tree). **All taken:** the twins' junk test of K5 is kept, not
     absorbed (it compares all 19 twins against ragged on stacked inputs, which the registry does not; the note's
     reason named a test that does not exist); the member check goes in the reader that both the engine and the
     oracle's sums-only route call (not in the stack check, where a list member was refused for one query and ran
     for another); the helpers' junk is seeded by the test, not by a module-global counter. **Of the minors: the
     registry's precondition bucket is dropped** (nothing enforced it; the one piece larger than the goal), the two
     precondition sentences staying; the rest as the review has them. **The reviewer's judgement on the same-frame
     guard, accepted:** a difference of rank masks is structural (on the uniform layer the masks are the ranks),
     so the fix refuses it in safe mode, in unsafe mode and under `jit`; today's released guard both refuses
     wrongly (frames differing in the padding only, safe mode) and accepts wrongly (frames of other masks, unsafe
     mode and under `jit`): P19's "Fixed" line names both halves. The engine's member check is as small as
     drafted and refuses nothing that runs.
181. **K7's design signed off in round 3 and approved** (2026-12-05, 04:56 CT; `K7_DESIGN_NOTE.md` revision 2,
     `k7/prose_edits.md`, `K7_DESIGN_REVIEW_r3.md`). The reviewer remade the prototype: the registry 7 tests, 108
     subtests, about 2 seconds (22 enumerated names, 35 frontend entries, 64 rows, 4 known gaps); all 18 mutants
     killed, the controls behaving as they must; the helpers' junk the same forward and in reverse (and not, with
     the old counter put back: the check can fail); one verdict for a non-array member on every query; the tangent
     at other rank masks refused in every mode. One minor for the builder (the helpers' landing test also checks
     the Tucker supercore). **The build: two parts on the side branch `k7-wip`, as step scripts:** part D, the
     library changes and the tests that pin them (new refusals, the same-frame guard's fix: reviewed alone); then
     part ABC, the registry, the junk module, the shared helpers, the two controls and the page (tests and one
     page only). One part would not do: the registry fails on today's library, by the guard's bug.
182. **From the K7 build reviewer's preparation** (2026-12-05, 05:20 CT; its tools on the designer's draft: the
     guard's rows as designed, the refusal rows and their fixes, 1,396 malformed calls with none going from refused
     to running and every newly refused one under the designed rules, 550 and 384 arrays bitwise). Three points,
     ruled, the first two built in part D: **(1)** a trial tangent at the model's frame padded wider is refused,
     rightly, but with the new words "other rank masks", which are false there: the guard compares the masks only
     once the supercores' shapes agree, so that today's words ("different core shapes") stay for that case.
     **(2)** A number as a member of a sample still ran on the oracle's sums-only query while the engine refuses
     it: the reader refuses it there too (one check), so that the verdict is one whatever is asked. **(3)** The
     stores' refusal is by the rule "not a tuple or a list" on a ragged frame and "not one array" on a uniform one,
     so a generator as a store, which ran in four readers, is refused: P19's line states the rule, not an example.
     Not taken: masking both frames when they are the same object costs nothing measurable.
183. **The maintainer's instruction** (2026-12-05, 05:21 CT): "Once K7 is complete, please pause." When K7 is
     squashed, pushed, its CI read and the log's entry written, no further slice is started and no agent launched:
     I report that K7 and the packing sub-arc K0 to K7 are complete, and wait for his word.
184. **K7's part D signed off by its reviewer in round 1** (2026-12-05, 07:42 CT; no blocking or should-fix finding).
     Its evidence: the remake equal to the working tree; the suite on a frozen copy (2,066 passed, 96,054 subtests;
     by label 2,052 nodes the same, 20 new, K5's pinned store test replaced, 34 rows added to one test, one
     duplicate row dropped: checked a true duplicate); **the guard on a matrix of 834 rows, every row as designed**
     (junk in a frame's padding, a value copy and a stacked tangent accepted in all three modes with the model's
     own values; a moved real slot refused in safe mode only; other rank masks and other mode sizes refused in
     every mode; a frame padded wider keeping its old words; the ragged guard unchanged; no cost measurable);
     **388 refusal rows by their whole messages, all 38 named fixes run to their end**; 1,396 malformed calls
     (nothing that failed now runs; everything newly refused under the designed rules); no value moved (550 and
     384 arrays; the builder's 5,657 cases rerun); 28 of 28 mutants. **Its minor is fixed in K7 as one text step
     (`D12`):** two docstrings of `fitting.py` still call the same-frame guard numerical and skipped under
     `unsafe()` or a trace, which a user could rely on wrongly now that other shapes, mode sizes and rank masks are
     refused always. Not taken: masking both frames when they are one object (0.07 ms a call).
185. **K7's part D approved and committed on `k7-wip`** (2026-12-05, 07:44 CT; `8293413d`), with the text step `D12`: I
     read its diff on the tree (the two docstrings now say: other core shapes, mode sizes or rank masks refused
     always; other values on the real slots by the numerical check of safe mode). For P19, from the builder's scan:
     `docs/numerical_contracts.md`'s row on `fitting.LocalModel` ("checked numerically") and two decision-record
     sentences in the contributor catalog state the old behaviour.
186. **From part ABC's reviewer's preparation** (2026-12-05, 08:03 CT; on its own remake: all 60 rows that are not
     known gaps bitwise equal between their clean and junk runs; the junk landing in every padded slot by a check
     that derives the real regions independently; the registry mutated six ways still killing every one of 19
     library mutants, so it has no single point of vacuity; the page followed from a new function without a case
     to a green registry). **Three small points taken, as one more step of part ABC (tests and the page only):**
     a row for a frame supplied by the caller (`local_model(frame=)`, `newton_cg(start_frame=)`: the same kind of
     code as the guard part D fixed; it holds today; about two lines); an assertion that every row compares at
     least one array (a row returning a type the registry does not read would otherwise compare nothing); the
     page's sentence that every case asserts zero padding made exact (where a row names its padding). **Not
     taken** (observations): the junk generator's order under plain `unittest`; the helpers' landing test reading
     one member per helper; an unused counter. Recorded for the backlog with the corewise gap: `UT3Tangent.to_ut3`
     and the frontend batch's `take` pass padding through (real values equal).
187. **K7's part ABC approved and committed on `k7-wip`** (2026-12-05, 11:22 CT; `955290e5`; signed off in round 1,
     no finding). The reviewer's evidence: the remake equal to the frozen tree, no library line changed; the suite
     with the last step (2,073 passed, 96,165 subtests); the tally against part D's reviewed run (every node the
     same, the registry's 7 tests new; one test's labels carrying the junk kind: its real inputs unchanged, its
     padding now non-finite, so it tests more and loses nothing); the registry restoring the global random state
     exactly; **62 rows bitwise equal clean against junk, the 4 known rows differing in their padding only: no
     leak**; its own landing check; all 66 rows calling the function they name; the builder's 29 mutant rows at
     their counts; the registry mutated itself still killing every library mutant; the seed check; the page
     followed as a contributor would; the slow tier, the docs on a copy, the floor. **K7 is complete on the side
     branch: D `8293413d`, ABC `955290e5`. With it the packing sub-arc, slices K0 to K7, is complete.**
188. **K7's CI green on both legs, the examples and the docs; the arc is paused** (2026-12-05, 11:53 CT), as the
     maintainer asked (entry 183). State: `graded-messages` at K7's squash (`37415450` code, `a6895a2e` records, and
     this records commit); the side branches `k5-wip`, `k6-wip`, `k7-wip` kept as the records of the parts; no agent
     running; nothing uncommitted of this arc's. The packing sub-arc, slices K0 to K7, is complete.
189. **The maintainer lifts the pause for one mini-arc** (2026-12-05, 12:12 CT; his words: "Let's do a mini-arc where
     we add an optional mask argument to the corewise functions. This should be very simple light edits and not
     require sub-slices or extra machinery. I do not want to see this slice spill over into anything complicated.
     ... (a) We survey the corewise functions and see which ones could benefit from a mask. (b) We add optional
     mask= kwargs to these functions, which compares entries inside the mask only. mask=None means compare
     everything as we do today. (c) We wire in the mask= kwargs where appropriate. We can do this slice with an
     implementer/reviewer pair of Opus agents on medium effort. They do not need to do the required reading of
     TuckerTensorTrain methods. I want to see their plan before they start implementing."). It answers the question
     kept for the discussion (equality of uniform objects reading the padding). **Run light:** one implementer and
     one reviewer, Opus, medium effort; a plan of a page or two (`corewise_mask/PLAN.md`), reviewed once, **shown
     to the maintainer before any edit**; then direct edits on a short side branch, one review, the gate; no step
     scripts, no parts. **His rule for padding, for the list of known gaps (his second item):** a function that
     returns something returns it with zero padding in the junk slots; an object that only holds what the user
     gave keeps it with whatever junk it came with. His third item (process) after these two.
190. **The maintainer on the corewise mask plan** (2026-12-05, 12:35 CT): "J1: Yes, compare real slots only. J2:
     Option B." So: uniform `corewise_equal` compares the real slots only (a change of behaviour released in
     2026.5.0, for P19's list; bitwise comparison including padding stays available on the supercores); the uniform
     tangent's inner product (`utv_corewise_inner`) selects where it multiplied, keeping its reduction (bitwise
     unchanged on finite padding, so no optimizer number moves; the tangent's `allclose`, `corewise_inner` and
     `corewise_norm` then agree with the variations'). The plan is approved with its reviewer's four changes (the
     helper renamed; one call site with a single masked call; no per-leaf `None`; one test assertion rewritten so
     that it still checks the padding). Implementation: direct edits on the short side branch `corewise-mask`, by
     the plan's implementer; one review by the plan's reviewer; the gate once.
191. **The maintainer refines the rule for padding in what a function returns** (2026-12-05, 12:45 CT; on the list
     of known gaps): what is NEW in an output has zero padding; **what is carried through from the input is
     returned untouched.** A frame bundled with a tangent is carried, not returned: "A user who asks for their
     tangent vector to be projected does not intend to get a new frame. The projected tangent vector would then be
     useless for downstream tasks in their tangent space" (equality of frames is sometimes determined exactly). So:
     `project` on a uniform tangent zeroes the padding of the VARIATIONS it returns and returns the frame it was
     given, the same object; `retract` returns a new point, everything about it new: zero padding throughout.
     Measured today: both uniform geometries' `project` return the same frame object (the corewise one returns
     the very same tangent). **This corrects the fix named in the registry's known-gap rows** ("one selection of
     the result ... in retract / project"), which read plainly would have selected the frame too: when the fix is
     ordered, `project` selects the variations only, and its registry row checks the variations' padding and
     that the frame is the given object. No fix is ordered yet.
192. **The doubled `allclose`: its history, looked into at the maintainer's request** (2026-12-05, 12:51 CT). Three
     classes define `allclose` twice: `T3Frame`, `T3Variations` (ragged) and `UT3Variations`. **The older
     definitions** (`T3Variations` and `UT3Variations`: `bbe0f483`, 2026-06-29, the uniform slice "2c-G2,
     uniform-native per-element checkers + allclose"; `T3Frame`: `7f9788d5`, 2026-07-10) have a fixed
     `rtol=1e-9` and the reference `||other||`. **The newer** (`707653d8`, 2026-08-24, cluster 3a-1 of the
     whole-library review, the explicit-equality ruling: "ONE name, ONE ... semantic with the symmetric
     atol + rtol*max(norms) reference, safety-aware default rtol") were added ABOVE the older ones in each class.
     That commit's message lists only three pre-existing `allclose` methods (`T3Tangent`, `UT3Tangent`,
     `UT3Frame`), which it edited in place, and says "T3Frame gains the ragged twin": its author did not know the
     other three existed, so it added new ones and left the old. **In Python the later definition in a class body
     wins: the three OLD ones are live and the three NEW ones are dead code**, in every release since 2026.2.0,
     whose changelog describes the new semantics for all twelve classes. An `ast` scan of every class in the
     library finds no other method defined twice. No test tells the two apart. **What differs for a user:** the
     default tolerance is fixed at 1e-9 where the ruling made it follow the array type (looser for jax's float32),
     and the reference is one-sided, so `a.allclose(b)` and `b.allclose(a)` can disagree near zero.
     Recommended to the maintainer: delete the three older definitions (the ruling's intent and the changelog's
     claim), as a small fix of its own right after the corewise mask mini-arc, which then wires its mask into the
     surviving `UT3Variations.allclose`; a test that no class defines a method twice; a "Fixed" line for P19.
193. **The maintainer on the doubled `allclose`** (2026-12-05, 12:53 CT): "Yes, do it as a small fix after the
     mini-arc." After the corewise mask mini-arc lands: one small fix of its own: the three older definitions
     deleted (`T3Frame`, `T3Variations`, `UT3Variations`), the mask wiring of `UT3Variations.allclose` on the
     surviving definition, tests for the symmetric reference and the default tolerance, a test that no class
     defines a method twice, a "Fixed" line for P19. Light: one implementer, one review, the gate once.
194. **A survey ordered by the maintainer** (2026-12-05, 12:55 CT): "Please have an agent survey the library looking
     for cases where a blind reading of the junk-in clean-out rule may have led to unintended or undesirable
     consequences, similar to the narrowly avoided idea of zeroing a frame that is just carried along." One agent,
     read-only, on the committed state (the working tree holds the mask mini-arc's uncommitted edits); it measures
     each finding; report: `JUNK_RULE_SURVEY.md`. Candidates given to it, not conclusions: the engine's `'w'`
     echo selected on exit; `ut3_unscale_coordinates`' TT supercore (an `assertIs` on it was converted in K5); a
     frame given by the caller to the local model or the optimizers; the batch's operations; every test whose
     identity or bitwise assertion was weakened during K2 to K7; the sentences that state the rule.
195. **The maintainer on process** (2026-12-05, 14:06 CT; the discussion after the arc, begun). His observations: the
     arc, and above all the K slices, became over-complicated: K7's first design out of proportion; a rule of good
     hygiene ("generous in what a function accepts, strict in what it returns") codified and then taken too far (a
     carried frame nearly modified); functions of forty lines of comment and ten of checks around a one-line
     operation; a task he expected to take "a few slices of a few hours each" taking a week; plan documents so many
     and scattered that he could not follow the points put to him and is sure he decided some things suboptimally.
     His diagnosis: "trying too hard to satisfy mis-specified constraints, rather than taking a look at the
     constraints themselves ... where the constraints came from; their spirit and limitations"; worst after a new
     agent or a compaction; compounded by his tentative agreements being recorded as hard decisions, and by the
     required reading that agents copy literally. He has no fixed remedy and warns that a process fix can itself
     become dogma. **This log is itself part of what he describes: its entries record what was decided and rarely
     the purpose and the limit; an entry is not thereby a hard constraint.** The orchestrator's reply and what was
     agreed follow in the conversation; nothing in the process is changed by this entry.
196. **The corewise mask mini-arc is done on its side branch** (2026-12-05, 14:41 CT; `ecdf0ad4`): the plan, one review of
     it, the maintainer's two decisions (entry 190), direct edits, the gate once (the suite 2,083 passed, 96,223
     subtests; the slow tier; the docs on a copy; the floor), one review of the diff (sign off, nothing that had to
     change), two trims for size (a sentence the orchestrator's brief had put into six docstrings kept in one page
     only; two redundant assertions). The library diff: about 170 lines added and 90 removed in six files, against
     a plan's estimate of about 70: the difference is seven signatures rewritten one argument per line and the
     docstrings that J1 and J2 made false. Left as they are: a `None` leaf in a mask tree is accepted silently;
     numpy's warning for `inf` in the padding is not silenced. About three hours from the maintainer's word to the
     commit, most of it the gate's runs. For P19: uniform `corewise_equal` reads the real slots (a change of
     released behaviour).
197. **The doubled `allclose` is fixed** (2026-12-05, 15:21 CT; `fb85c74b` on the short branch; entries 192, 193): the three
     older definitions deleted (39 lines); the mask wiring on the surviving `UT3Variations.allclose`; tests, and a
     scan test that no class defines a method twice. One fix beyond the order, reported by the implementer and
     judged minimal by the reviewer: the newer `T3Variations.allclose`, which had never run, did not raise on
     operands of different stack shapes as its docstring says: three lines. One implementer, one review (sign off,
     nothing to change; it also ran the three methods under `jit`), the suite once: about forty minutes. For P19:
     a "Fixed" line (the three methods now behave as the 2026.2.0 notes said).
198. **The maintainer rules on the unscaling's TT supercore, with his reasoning** (2026-12-05, 16:15 CT; the survey's
     finding 3; a firm decision): **zeroing the junk entries of the TT cores in `ut3_unscale_coordinates` is right;
     it stays as K5 built it.** His two tests, which are the way to read entry 191's rule: **(1) the contract:**
     "the tt cores and tucker cores are considered as one unit, representing a single t3, and the expectation of
     the function is that this t3 will come back modified. The contract of the function is that the returned T3
     represents a scaled version of the input T3. There is no contract on what that representation is ... In
     contrast, the expectation of a returned tangent vector is that [it] is represented with respect to the same
     frame as was given. Since equality of frames is considered by identity in many places, returning numerically
     different frame supercores would mean that it is a different frame, as far as the library is concerned."
     **(2) the practical analysis:** "nothing I can see would break if the tt cores are zeroed out (it seems safe),
     while I can envision many workflows breaking if the frame cores are modified in a tangent vector (unsafe)."
     So "carried" is not "any array that passes through unchanged": it is what the function's contract promises
     to hand back as the same thing, and what downstream use depends on being the same. The survey's
     recommendation on this finding is not taken; my ruling of entry 142 on it stands.
199. **The maintainer on the survey's other findings, with how firmly he holds each** (2026-12-05, 16:38 CT). **Leave
     as they are (the engine's `'w'` echo on the uniform layout a zeroed copy, its three docstrings corrected in
     the documentation slice; a held variable returned as a cleaned copy): TENTATIVE.** His words: "it seems the
     best to me at this moment, but the preference is weak, and the decision may be reversed later with little
     fanfare if it causes undue complications." **Change (a frame given to the local model is kept as the caller's
     object; the registry's known-gap rows name the fix by his rule): MEDIUM CONFIDENCE.** "These definitely seem
     like the right approach here. However, I am not so confident in it as to make it a hard rule or constraint
     that should bind future decisions going forward." Neither is to be quoted to an agent or a later slice as a
     binding rule. Done as one light piece: the smallest change for the local model looked into first (why P16
     derives the model's frame from the backend's tuple), then direct edits, one review, the gate once.
200. **The maintainer orders the padding gaps fixed** (2026-12-05, 16:40 CT): "Yes, fix the padding gaps now as a small
     fix." By his rule (entries 191, 198): the uniform corewise `retract` returns a new point with zero padding
     (and so the corewise optimizers' results); the uniform corewise `project` returns the variations with zero
     padding and the frame it was given, the same object; `UT3Tangent.to_ut3` returns a new tensor with zero
     padding. The registry's four known-gap rows then become ordinary rows (so the rewording of their fix text,
     planned to ride with the carried-frame piece, is dropped there and done here). The frontend batch's `take`
     holds what the caller gave and is left. Light: look first, direct edits, one review, the gate once (with the
     slow tier: the corewise retraction is on the optimizers' path), after the carried-frame piece lands.
201. **The two small pieces, looked into before any edit** (2026-12-05, 16:53 CT). *The local model keeping the
     caller's frame:* three lines in `fitting.local_model`: when a frame is given, the model's cached `frame`
     property is seeded with the caller's object (no field added; P16 had rejected a stored frame because it would
     be held and traced twice); after a pytree round trip the frame is derived again, as today. It went ahead
     without going back to the maintainer, being three lines and adding no field; he was told the idiom (a write
     into the instance's `__dict__`). `model.batch`, also rebuilt on every access, is left: a separate decision.
     *The padding gaps:* about twenty library lines: a shared selection helper; the corewise retraction selected
     (backend and `utv_corewise_retract`); the corewise `project` returning the given frame object with selected
     variations, on the frontend and (for a backend user) in the backend; `utv_to_ut3` selected (it concatenates:
     the brief's "multiplies" was wrong). With clean padding in, the corewise optimizers' iterates are bitwise the
     same on a prototype, numpy and jax under `jit`. One existing test changes on purpose
     (`test_project_is_identity`: the result is no longer the very tangent given; its frame is). **Found and not
     touched, for the maintainer:** `UNIFORM_COREWISE.randn` leaves random values in the variations' padding.
202. **The local model keeps the caller's frame: done** (2026-12-05, 17:18 CT; entries 199, 201): three lines in
     `fitting.local_model`, a clause in two texts, four tests on both layers. The suite once (2,092 passed, 96,237
     subtests: the last run plus the four tests); the changed test file on the floor. **Reviewed by the
     orchestrator reading the diff and the tests, without a reviewing agent**: a change of three lines whose
     prototype had been measured did not need one. For P19: one sentence for the release notes
     (`carried_frame/LOOK.md`).
203. **The padding gaps are fixed** (2026-12-05, 18:24 CT; entries 191, 198, 200, 201): about thirty code lines in
     four library files and the registry's rows. `retract` and `to_ut3` return zero padding; `project` returns
     the given frame object with zeroed variations. With clean padding in, the corewise and manifold optimizers'
     iterates are bitwise unchanged (numpy; jax under `jit`). The suite once (2,092 passed, 96,239 subtests: the
     two new rows), the slow tier, the floor. **Reviewed by the orchestrator reading the diff** (it is as the
     accepted look described, and its gate included the slow tier and the before-and-after comparison); no
     reviewing agent. Noted, not touched: `utv_to_ut3`'s docstring says the appended boundary mask slots are
     "FULL ones" where the code appends zeros (for P19); `UNIFORM_COREWISE.randn`'s padding (asked of the
     maintainer). For P19: `UNIFORM_COREWISE.project(v)` no longer returns the object `v` itself.
204. **The maintainer's answers to four open points** (2026-12-05, 18:39 CT). (1) "Please update UNIFORM_COREWISE.randn
     to zero out junk slots at the next available convenience": started at once as a few-line fix on the short
     branch `randn-padding`. (2) "In the remainder of this session, you can use judgement about when to use a
     reviewer and when not to." (3) `model.batch` carrying the caller's batch object: he is not sure and asked
     for the pros and cons; given to him with a recommendation to leave it (nothing compares batches by identity,
     so neither of his two tests calls for it). (4) The process discussion moves to a new session, "to develop new
     process there, then test it out on the remaining Part 1 slices"; a handoff for that session is written:
     `dev/PROCESS_HANDOFF.md` (his statement in his words, the orchestrator's account with numbers, what the last
     day's light pieces showed, open questions; observations, not rules). His intention for this session: "to
     finish our current slices, then do some cleanup."
205. **`model.batch` is left as it is** (2026-12-05, 19:10 CT). The maintainer asked whether the local model is
     better understood as a container that holds the batch or as something that computes or transforms it, his
     lean being to leave it if it is a holder. It is a holder: the model keeps the caller's arrays as given and
     computes from them; `model.batch` hands back those same arrays in a rebuilt wrapper (measured by the survey).
     So nothing new is returned and nothing carried is altered; no change. A lean, not a rule.
206. **`UNIFORM_COREWISE.randn` returns zero padding** (2026-12-05, 19:12 CT; entry 204): one line (it goes through
     `project`, as the manifold twin does); the real slots unchanged for the same seed; a new test, and the test
     of `project` repaired (its input had become clean, so its check of the padding tested nothing: found by the
     implementer). The suite once (2,093 passed, 96,243 subtests). Read by the orchestrator; no reviewing agent
     (entry 204, his second answer). With this, the pieces the maintainer ordered after K7 are done: the corewise
     mask, the doubled `allclose`, the local model's frame, the padding gaps, `randn`. Next, in his words: "some
     cleanup", to be defined by him; the process discussion goes to another session (`dev/PROCESS_HANDOFF.md`).
207. **The maintainer on `randn` and the tests** (2026-12-05, 19:18 CT): "Do any of the tests rely on randn to
     *create* junk, for the purposes of verifying that the junk is handled appropriately? In this case, by zeroing
     it out, we negate the value of those tests. I would like to do two things. First, give the uniform randns an
     option to *not* zero out the junk, but set the option to zero it by default. Second, have an agent survey the
     tests which use the randn function and find any which rely on the junk not being zero." A real gap in today's
     `randn` fix: the suite stayed green, but a test whose junk came from `randn` would pass without testing
     anything (one was found by chance and repaired, entry 206). One agent surveys first, read-only
     (`padding_gaps/RANDN_SURVEY.md`): every uniform random constructor and what its padding holds; every test
     that relied on that junk, above all those that lost it today; and a proposal for the keyword (which
     functions, its name, the default zero). The keyword's name goes to him before it is built.
208. **The maintainer asks for "zeroing guidelines"** (2026-12-05, 19:36 CT): a brief page, to live in the contributor
     guide, of "a few core principles and questions to consider, along with some exemplars showing those principles
     at work, rather than a hard set of rules", for agents and human developers deciding when to zero the junk and
     when to keep it. His principles: generous to inputs and strict to outputs, as a principle and not a rule; a
     holder hands back what it holds as is, a transformer hands back a zeroed result, decided per argument (in a
     tangent's projection the variations are transformed and the frame only held); the contract, explicit or
     implied; the practical question of what zeroing would break downstream. He will read it; once agreed, it is
     validated by an agent without context making decisions from it. **A draft is written:
     `dev/ZEROING_GUIDELINES_DRAFT.md`** (in `dev/` until agreed, since a page under `docs/` is built and tested
     by CI and needs its place in the table of contents). Added by the orchestrator to his principles: reading is
     not returning (no real value may depend on the padding: that one is near absolute; zeroing what is returned is
     the judgement call); what is carried comes back as the same object, not an equal copy; when the questions
     disagree the contract and the practical question outweigh "made or carried" (the unscaling's TT cores); a
     tentative answer where nothing depends on it; what to check when a function's zeroing changes (tests that
     took their junk from it).
209. **The maintainer adds cost to the zeroing considerations** (2026-12-05, 19:40 CT): "The cost of zeroing is small,
     but it is not nothing. If the cost of zeroing is substantial compared to the function itself (e.g., some small
     helper which doesn't compute much), that is evidence weighing against zeroing. If the function is costly so
     that zeroing is negligible in cost, that is evidence weighing for zeroing." Added to the draft as a question of
     its own, as evidence to weigh and not a verdict (it tips a case the others leave open; it does not override a
     contract), with a worked case (a small helper that reshapes or slices) and a note that cost never excuses a
     real value depending on the padding (there the answer is a stated precondition).
210. **The maintainer adds a further point to the zeroing guidelines** (2026-12-05, 19:49 CT): "If it is uncertain
     which to choose, or if some situations seem to call for one vs the other, add a kwarg to allow the caller to
     decide (like we are doing for randn)". Added to the draft as its sixth question, the default being the answer
     the other questions favour and the keyword's name the same wherever it is used; the `randn` row rewritten as
     its worked case. The draft writes the keyword as `zero_padding=`, the name proposed to him and not yet
     confirmed.
211. **The maintainer confirms the keyword's name, `zero_padding`, and corrects the draft** (2026-12-05, 19:54 CT):
     its fifth question ("unsure: leave it, tentatively") and sixth ("unsure: add a keyword") read as contradicting
     each other. His distinction: "adding a kwarg is for a case where you are confused and think there is a genuine
     possibility of a problem if you make the wrong decision. Leaving it is for when you are confused but there are
     not really any bad consequences of choosing the wrong one." The two are merged into one question about what a
     wrong choice would cost, with those two cases; the echo row points at the first case and the `randn` row at
     the second.
212. **The maintainer on the `randn` keyword's scope** (2026-12-05, 19:57 CT): "I agree with both recommendations for
     the randn keyword. Medium confidence. Not precedent." So: `zero_padding: bool = True` on all the uniform
     random constructors of tangents and variations (the corewise, manifold and shared uniform geometries' `randn`
     and `randn_like`; `UT3Variations.randn` and `randn_like`, which return junk today and zero by default
     after); with `False` the padding keeps the raw draw. The ragged geometries do not take the keyword; a test
     that loops over both layers passes it only when the geometry is uniform. Then the three test groups weakened
     today get their junk back through it, and the four tests that take junk from `UT3Variations.randn` pass
     `False`. Light: one implementer, the suite once.
213. **The zeroing guidelines move into the contributor guide, and their validation is set up** (2026-12-05, 20:01 CT;
     the maintainer: "Move the guidelines to docs/contributor and set up the validation"). The page:
     `docs/contributor/padding_zeroing_guidelines.md`, listed in `docs/contributor_guide.rst` under "Conventions
     for new code" (moved by the orchestrator at his word: its text is the draft he read and corrected; a Sphinx
     build with warnings as errors on a copy made from the commit checks it). The validation
     (`dev/zeroing_validation/`): nine cases that are not among the page's worked cases, described in plain words
     (`CASES.md`); our answers, proposed by the orchestrator before any agent saw the cases, for him to confirm or
     change (`OUR_ANSWERS.md`); the prompt for an agent with no other context, which reads only the page and the
     cases and writes its decisions and where the page was not enough (`PROMPT.md`). Not yet run: his word and his
     view of our answers first. The page's `randn` row describes the keyword being built on this same branch.
214. **The maintainer confirms our answers to the nine validation cases** (2026-12-05, 20:10 CT): "These are the same
     as my answers. I can see myself going either way for 1 and 7, which tends towards leaving it as it came under
     the cost criterion. Go ahead with the agent". One agent with no other context is given the page and the cases
     (the prompt of `dev/zeroing_validation/PROMPT.md`, word for word) and writes
     `dev/zeroing_validation/AGENT_ANSWERS.md`.
215. **The zeroing guidelines validated once** (2026-12-05, 20:13 CT; `dev/zeroing_validation/AGENT_ANSWERS.md`). An
     agent that read only the page and the nine cases agreed with our answers on seven (the manifold frame, the
     transport, the unstacking, the recompression, the residual, the stacking; the Euclidean frame too, though
     unsure of it) and differed on the two that the maintainer and I had both marked as able to go either way:
     adding two tangents and adding two tensors, where it zeroes (a lean) and we leave. **Its reasons are findings
     about the page:** the page's ordering ("cost tips a case that the others leave open") made cost lose to "made"
     and to "junk carried from step to step" in both; the list of small helpers does not say whether an entrywise
     sum or a concatenation counts; "assembled" (zeroed, as in `to_ut3`) and "re-bundled" (left) are not told
     apart; and our answer for adding two tensors sits badly beside the `to_ut3` case, which is also a
     concatenation and is zeroed. Two smaller gaps: which object to hand back when two operands' frames are equal
     but distinct; slots that were real in the input and become padding in an output of lower rank. Put to the
     maintainer with a proposed principle that would settle the two cases (an operation that only combines
     entries position by position cannot create junk: zero where junk can enter something new, not at every
     arithmetic step; what is made from a carried object, which may hold junk for ever, is zeroed when made).
216. **The maintainer on the validation's two differences** (2026-12-05, 20:17 CT). **Adding two tensors: zero** ("I
     can see the agent's point and it was borderline anyways ... even though the concatenation is cheap, any
     downstream use of the tensor will be costly ... If T3s were added that way without rank control, the ranks
     would blow up, and the rank control is far costlier than the zeroing"). **Adding two tangents: the agent's
     answer is fine as it is**, and the page is not to be tuned until an agent reproduces ours: "If we try too
     hard to make the agents match our decisions in borderline cases, we are trading lower variance for higher
     bias." The principle I had proposed to force our answer on both is not added. Changed in the page, from his
     points and from the gaps the agent named: cost is weighed against what will be done with the result as well
     as against the function; one input's arrays rearranged are carried, entries of several inputs combined into
     a new structure are made, as are slots that were real in an input and are padding in a smaller result; a
     worked case for adding two tensors; a closing paragraph that borderline cases may be decided either way.
     **Measured: the library's `x + y` on uniform tensors does not zero today** (junk in the operands' padding
     passes into the sum's): put to the maintainer; not changed.
217. **The maintainer puts the guidelines to use** (2026-12-05, 20:23 CT): "Have an opus agent read the zeroing
     guidelines and survey the library for situations where it would make a different call. Then we will look at
     those cases, and for ones where we agree we do a mini-slice to update them." One agent, read-only, on the
     committed state; its decisions from the page alone (it is told not to read `dev/`, which holds the earlier
     rulings); three kinds of finding: a real value that depends on the padding (measured, clean against junk); a
     made result that returns junk; a carried object that comes back altered; each with how sure, in the page's
     terms (borderline said as such), and where the page was not enough. Report:
     `dev/zeroing_validation/LIBRARY_SURVEY.md`. Nothing is changed before he has looked at the cases. Known
     going in: adding two uniform tensors passes the operands' padding through (entry 216).
218. **The maintainer on discipline with the guidance page** (2026-12-05, 20:28 CT; firm): "Whatever comes back, it is
     important that we be disciplined and not change the guidance document or create more precedent, unless there
     is a strong reason to do so. So, if they find an example and we agree, we fix it but it does not go into the
     document as more evidence. That would add length, which is a premium for things read by many agents, and it
     would adjust the bias/variance tradeoff we have just validated." So: cases found by the survey are fixed where
     he agrees, and are not added to `docs/contributor/padding_zeroing_guidelines.md`, nor quoted afterwards as
     precedent. A change to the page needs a strong reason, stated.
219. **The library surveyed from the guidelines page; the maintainer's answers** (2026-12-05, 20:56 CT;
     `dev/zeroing_validation/LIBRARY_SURVEY.md`). The survey, measured on the committed library: with clean inputs
     every made result already has zero padding; six findings of a real value depending on the padding (two with
     finite junk: `UT3Variations.sum_stack` when the stack's masks vary; `ut3svd_supercores` reading the TT
     supercore's padding; four only with `inf` or `nan`, through the three functions that apply masks by a
     product, behind about forty public calls); ten of a made result returning junk (five sure: tensor `+`, `-`,
     `sum_stack`, the TT orthogonalization sweeps; five leans); all 22 checks that a frame comes back as the same
     object hold. **He orders: "Fix A, B"**: the two finite-junk reads, and the sure cases of a result returning
     junk. The leans are left. **On the mechanism of masking he decides nothing yet: "This requires further
     thought."** His account: masking by multiplication is the way it was done for a long time and selection was
     avoided; it comes from a research version years ago whose masks were float arrays, which gave one mechanism
     for masking and weighting and let masks be traced device arrays, so that ranks could change without
     recompiling while the supercores' shapes stayed fixed; after going back and forth the library went to host
     boolean masks this year; rank changes without recompiles may be resurrected, perhaps in a limited sense, in
     the performance arc (Part 2). "The selection rule from K5 cuts against the main way masking has been done
     for a long time. That said, it does deal with nans correctly." **So:** the fixes of A and B use the masking
     functions their modules already use (a product; finite junk only) and introduce no selection, so that they
     hold whichever way the mechanism goes; the question (product with a finite-padding contract, as
     `docs/uniform_equivalence_contract.md` documents outside the sampling layer; or selection everywhere, as the
     guidelines page words it) is open and his. Noted for him: selection does not need host masks (a `where` takes
     a traced boolean or a float mask), so it does not by itself close off traced masks; the page's words "never a
     multiply" run ahead of his decision.
220. **The page made mechanism-neutral; the masking mechanism listed as an open question** (2026-12-05, 21:03 CT; the
     maintainer: "Update the page to mechanism-neutral words, don't say what mechanisms should be used where, and
     list this as an open issue in dev"). `docs/contributor/padding_zeroing_guidelines.md`: the padding "must be
     masked out first" (the words on `where` and "never a multiply" removed; "selection" as a word for the cost of
     zeroing replaced). A change to the page for a strong reason, stated (entry 218): it told readers that the
     product masks were wrong, ahead of his decision. **`dev/OPEN_QUESTION_masking_mechanism.md`**, a standing
     question in the project guide's sense (not archived until answered): where the library multiplies and where
     it selects, his account of the history, what is known (the same real values on finite padding but for the
     sign of a zero; about forty calls failing on `nan` or `inf` in a core's padding; selection does not need host
     masks; multiplication unifies with weighting; the gradient trap), what it touches (Part 2), and that nothing
     is converted meanwhile. The project guide's own list of open questions is not edited (it is brought in line
     in the documentation slice).
221. **The `zero_padding` keyword accepted on the orchestrator's reading** (2026-12-05, 21:12 CT; entries 207, 211,
     212; `padding_gaps/RANDN_KEYWORD.md`). `zero_padding: bool = True` on `UT3Variations.randn` / `randn_like`
     (whose padding is now zero by default: a change of released behaviour, for P19), on the uniform manifold and
     corewise geometries' `randn` / `randn_like`, and on the shared wrapper's (over a uniform base; with a ragged
     base `False` raises `TypeError`, the ragged `randn` having no such keyword). `False` gives the raw draw in
     the padding and the same real slots; the frame is the given object in every case. About 30 net library
     lines, one private helper (`uniform_manifold._keep_raw_padding`, which puts the raw padding back with a
     `where`: test support in a module that already selects; it converts nothing, so the open question on the
     mechanism is not touched). The three weakened test groups and the tests that took junk from
     `UT3Variations.randn_like` have their junk back (measured: all padded slots non-zero); the uniform manifold
     and shared rows of those groups now get junk they never had, and pass. No reviewer (entry 205): the diff is
     small, read in full, and measured before and after. Gate: suite 2,095 passed, 7 skipped, 1 xfailed, 96,254
     subtests (the recorded run plus the 2 new tests); the oracle sweep's slow tier 7 passed; the floor on the
     four changed test files. Not run: the slow tier of `tests/backend/test_uniform_curvature.py` (it runs with
     the next piece's gate).
222. **Fixes A and B accepted on the orchestrator's reading** (2026-12-05, 22:24 CT; entry 219;
     `dev/zeroing_validation/AB_LOOK.md`). Six lines of code and a docstring, through the mask functions the
     modules already call (a product; no selection, no helper): `ufv_variations_sum_stack` masks its input before
     summing (when a stack's masks vary, one element's padding was summed into a real slot of the result: off by
     2.1e3 on values of size 8 in the measurement); `ut3_squash_tails` returns the masked Tucker supercore it
     already computed (so tensor `+`, `-`, `sum_stack` and `squash_tails` return zero Tucker padding); the
     uniform left and right TT orthogonalization likewise; `ut3svd_supercores` (and the private shared twin)
     states its precondition for both supercores in the docstring (a raw primitive that is not given the input's
     rank masks; its callers mask both). Clean padding in: every output bitwise as before, numpy and jax, a
     `newton_cg` run included. Finite junk in: the output of the clean call. Tests: one with 72 subtests on the
     tensor operations, one on `sum_stack` over varying masks, four rows in the junk registry; each fails
     before and passes after. No reviewer (entry 205): small, read in full, measured both ways. Gate: suite 2,097
     passed, 7 skipped, 1 xfailed, 96,330 subtests; the slow tier with the release command on both files 52
     passed; the floor on the three changed test files. Left as decided: the survey's lean cases; `nan` and `inf`
     in core padding (the open question on the mechanism).
