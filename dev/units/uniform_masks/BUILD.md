# Building U25: the playbook and the log

For whoever orchestrates the build: most likely a later session with none of the conversation in which the plan was
made. Read `PLAN.html` first (it stands on its own), then this page, then `steps/S<n>.md` for the step at hand.
Keep this page current: it is what carries the work across sessions.

## How the build is run

The maintainer's instructions when he approved the plan (2026-12-25):

| Instruction | What it means here |
|---|---|
| "Please orchestrate using Opus agents so you can preserve your context as long as possible." | The orchestrator briefs, verifies and decides. Implementers are agents on the Opus model, one at a time (one heavy run at a time on this machine: 4 cores, 13 GB). The orchestrator does not read large diffs or files; it verifies by running checks, reading `git show --stat`, the implementer's report, and a few spot checks. |
| "The test suite takes a long time to run. You have permission to use judgement about how much of the suite needs to be run in each piece. Running the whole thing is always ok." | A piece runs the tests its change can reach (below). The whole gate runs before a step is called done. |
| "This is a big arc ... try to help your future self with less context." | This page, the unit's `README.md` table, and `dev/HANDOFF.md` are updated after every piece. |
| "I want to make sure the target is right, but I don't want to micromanage the implementation." | Decisions inside a step are the builder's. What changes the target (the six sentences, a rule, what a user sees beyond the plan) goes back to him. |

**A piece.** One logical change, small enough that its diff could be read. The orchestrator writes a brief; an
implementer builds it, tests it, commits it on the branch, and reports. The orchestrator verifies and pushes.

**The brief of an implementer contains:** the goal in terms of the plan's rules and pieces (R-numbers, P-numbers);
what to read (`PLAN.html`, `STATEMENT.md`, the step page, the prototype file that is the working model); exactly what
is in and out of the piece; the decisions already taken (names, behaviours); what to run; that it commits on
`uniform-masks` with the two trailer lines below and does not push; and what its report must say (what changed, what
it ran with results, what it found that disagrees with the plan, what it left undone).

**Tests for a piece** (the handoff's standing facts apply):
- `tools/run_gate.sh -n 4 affected` (tests chosen by coverage), with `docs-check` when a docstring or a doc changed.
- By hand, because the coverage step cannot see them, after a change to a signature or a docstring:
  `tests/test_sampling_functions.py`, `tests/test_signature_comment_ratchet.py`, `tests/test_import_graph.py`,
  `tests/test_howdoi.py`, and `python tools/check_signature_columns.py`.
- The test files of every module touched.
- **Test mode, which only CI runs.** CI runs the suite with `T3TOOLBOX_TYPE_TEST_MODE=<folder>` (the returns of every
  function are checked against its signature) and then `python tools/signature_comments.py check-findings <folder>`; a
  finding that is not listed in `tests/comment_test_mode_findings.json` fails the run, although every test passed. The local
  gate does not do this. After a piece that changes a signature's `Spec`, run the tests of the functions it changed with
  that variable set, then `check-findings` on the folder (with a part of the suite, findings "listed and did not occur in
  this run" are only notes). Correct the signature or the code; list a finding only if it truly waits for a later step.
- Before a step is called done: the whole gate, and CI on both environments (CI runs on a push of any branch, unless
  the push changes only `dev/`). A push cancels the CI run in progress on that branch.
- Two tests fail now and then for reasons of their own: `tests/test_t3m.py::test_wide_legs` and
  `tests/test_augmented_frame.py::TestStepInvariances::test_float32`. Rerun before reading anything into them.

**Commits.** On the branch `uniform-masks`, off `graded-messages`. One logical change each. A message says what
changed for a reader of the library, and ends with

    Co-Authored-By: <the model that did the work> <noreply@anthropic.com>
    Claude-Session: <the session's link>

The branch is pushed after each verified piece. It is merged back into `graded-messages` when a step closes.

**The orchestrator's check of a piece:** the implementer's reported test results rerun where cheap; `git show --stat`
is what the brief asked for and nothing else; the new behaviour seen once directly (a few lines of Python); the
changelog has its entry; this page and the unit's table are updated.

## State

| Step | Piece | State | Commits | Notes |
|---|---|---|---|---|
| plan | the design documents | done 2026-12-25 | `bc95b2a78` (on `graded-messages`) | |
| 1 widths | 1a: the T3-SVD family, the retraction and `uniform_minimal` keep their widths; `widened` and `narrowed` | done 2026-12-26, pushed | `86e863886`, `8552e4940` | Verified by the orchestrator: new behaviour seen directly, `tests/test_uniform_widths.py` passes. The implementer ran the gate's `affected` step, `docs-check` and the hand-run tests; the whole suite and the older environment are left to CI and the step's close. |
| 1 widths | 1b: the widths of the augmented frame and of `augmented_start` are given, not computed from ranks | done 2026-12-26, pushed | `3aa4b11a5` | Verified by the orchestrator: 81 tests of the widths, the augmented start and the uniform augmented frame pass; the refusal names the exact `x_old.widened(n=, r=)` call. The implementer's sweep for rule R4 found nothing left to fix (constructors given integer ranks and packing from ragged are allowed). |
| 1 widths | close | done 2026-12-26 | merged into `graded-messages` at `30e3c57ea` | CI at `3aa4b11a5`: the whole suite in both environments, the examples and the docs passed. The report: `reports/STEP1.html`. |
| 2 legs | 2a: no function moves a leg's slots (rule R6): the T3-SVD, the rank-adjustment sweep, `uniform_minimal`, the compaction of a frame; the retraction takes the result's legs by two fixed slices of the doubled chain | done 2026-12-26, pushed | `56720d2fe`, `9d2409460` | Verified by the orchestrator: `tests/test_uniform_legs.py` and `test_uniform_widths.py` pass. The implementer's gate run had two failures, both tests of the old behaviour, which it changed; one of those changes is undone by 2a2. |
| 2 legs | 2a2: a fit does not depend on where the one real slot of a leg is: `prefix masks` speaks of interior edges; the optimization layer made independent of the leg's slot; `test_a_fit_does_not_depend_on_where_the_real_slots_are` restored | done 2026-12-26 | `7e5e2c607`, and the orchestrator's fix after it | Two places assumed slot 0, `ufv_zero_point_frame` and `ufv_empty_frame`; both now read the end masks (`ufv_empty_frame(legs=)`). The implementer's gate run passed (1,683 tests). The orchestrator then removed a width read from mask values that the piece had introduced (the empty frame cut its legs after their last real slot), and reran the 172 tests that reach it. | First, because it is consistent with today's closing vectors of real length (they depend only on the ORDER of real slots, which not moving keeps). `steps/S2.md` is the function-level page for all of step 2. |
| 2 legs | 2b: closing vectors, open legs and messages are `r` wide (no leg of real length; the engine's leg code with it) | done 2026-12-26, pushed | `052832c41`, `b23bc499f`, `b60fca14f` | Verified by the orchestrator: on gappy wide legs, closing with `r`-wide vectors equals the ragged closing at the real slots exactly; junk at slots that are not real changes nothing; open legs are `r` wide and zero off the real slots; a real-length vector is refused. 35 files; the implementer's second gate run passed but for one test it then fixed. | After 2a: slot-tied closing vectors are wrong while any function still moves a leg. |
| 2 legs | 2c: the T3 of a tangent (`utv_to_ut3`, `to_ut3`) and `pushforward` are T3s ON THE POINT'S LEGS: the point's leg slots, in place, at the doubled width; the two-block chain stays inside | done 2026-12-26 (local; pushed with the next push) | `c0a5c118f`, `e6f1a3092` | Verified by the orchestrator: with gappy wide legs the tangent's T3 has the point's end masks followed by False, and its open-leg tensor at the real slots is the ragged tangent's T3 (2e-15); 134 tests of legs and of the uniform manifold pass. `_on_the_points_legs` is gone: `utv_to_ut3` builds the end cores on the frame's legs directly. Seen by a user: the tangent's T3 is `rR + rL` wide, so `inner` with the point on an open leg needs the point `widened` first; projection does not. |
| 2 legs | 2d: the shared-leg sum removed (`ut3_add`, `ut3_sum_stack`, `sum_stack`); `+` and `-` stay as refusals naming `direct_sum` and `squash_tails`; `sum_stack` becomes a direct sum over stack axes; `allclose` no longer forms `x - y` (a private helper may merge the legs slot for slot for the difference's norm) | done 2026-12-26, pushed | `c82f30b70` | Verified by the orchestrator: the direct sum closed by `(a, a)`, `(b, b)` is the ragged `x + y` closed by `a`, `b` (9e-14); then `squash_tails` gives one-slot legs and the same tensor; 36 tests pass. New: `direct_sum_stack`, the private `_ut3_difference_norm`. **To undo in 2e:** the brief said `allclose` compares "with legs open", and the implementer made the uniform default `'open'` where the ragged one is `'ones'`. That was the orchestrator's mistake: a value closes with ones by default on both layers (the project guide). |
| 2 legs | 2e: the uniform `allclose` closes with ones by default again; `__radd__`/`__rsub__` refuse like `+`; seam masks combine (the slots real in both) where `concatenate` refused; the table-driven tests of cutting and of legs untouched completed; `docs/boundary_legs.md`, the uniform part, read through as one page; CI's test-mode findings cleared; the whole suite once in test mode | done 2026-12-26, pushed | `99d6c3269`, `f9b5c3f5e`, `098074941`, `ef68d3047`, `97affa3d0`, `d91490798`, `d938c2664` | The whole run in test mode at `d91490798`: 3,063 passed, 3 failed (tests left over from 2d, then fixed and rerun alone); doctests, pages and docs check clean; `check-findings` clean. The `ut3_probe` finding was the matcher's fault (it knew an open right leg by the size name `r[d]`) and had also refused a valid `c` in the uniform probe transposes: fixed in `type_patterns.py` with no change to the language. **`098074941` (seams combine) goes against a recorded ruling of the maintainer and is undone in 2f: see the decisions.** | CI at `b60fca14f` (piece 2b): every test passed in both environments, and the run failed on three test-mode findings: `ut3_probe`'s return `Spec` with an open right leg (the matcher reads `real=(N[i],)` against the leg's axis); `ufv_empty_frame` ("the tool cannot ask a stated property", from `squashed if not legs`); `manifold._uniform_tensor` (deleted by 2c). |
| 2 legs | 2f: the T3 of a tangent and `pushforward` are the two-block chain `[[L, H], [0, R]]` at every site, the left leg in the first block and the right leg in the second (end masks `mrL[0]⊕False`, `False⊕mrR[d]`); beside each producer, the same T3 on the point's legs and the chain's closing vectors; a seam whose masks differ is refused again (T3s, frames, base points, tangents, cotangents), and the maintainer's entry in `deferred_and_rejected.md` is back | done 2026-12-26, pushed | `db037392d`, `c43ad91c9`, `5cade83ed` | Verified by the orchestrator: 172 tests of legs, direct sums, widths and the uniform manifold pass; on a point with gappy legs 6 wide the chain is 12 wide with end masks as derived, an interior bond has both blocks real, the chain closed by `(a, 0)`, `(0, b)` and the T3 on the point's legs closed by padded `a`, `b` both equal `v.to_dense(a, b)` exactly, the default closing (ones on real slots) is `v.to_dense()`, and it is the tensor of `v`, not of `x + v`. The implementer's last `affected` run, `docs-check`, the hand-run tests and test mode on 11 files passed. The orchestrator's push of notes carried these commits to the remote before this check (a slip; nothing was wrong with them); CI on them: see the close. | The closing vectors are returned masked by the leg's mask (zeros at slots that are not real). |
| 2 legs | 2g: pins and plugs wherever two masked legs meet: the open legs of an inner product (`ut3_zipper_boundary` and what it serves, `allclose` with open legs), an ambient T3 and a frame in a projection, transport, and the seams of `concatenate`: equal widths and equal real slots, or a refusal (concrete masks) | with an implementer since 2026-12-26 (launched after 2f was verified) | | Rule R9 of the plan as rewritten on 2026-12-26. |
| 2 legs | close: CI, the report, merge back | not started | | |
| 3 to 8 | | not started | | |

## Decisions during the build

| When | Decision | Why | Open to change |
|---|---|---|---|
| 2026-12-25 | Wider and narrower arrays are `widened(n=, r=)` and `narrowed(n=, r=)`: `ut3_widened`, `ut3_narrowed` in the backend (the first replaces `ut3_pad_ranks`), methods of the same names on `UniformTuckerTensorTrain`. `narrowed` refuses to drop a real slot. | The plan's own placeholder, and the step page's recommendation; `padded` is taken (`UT3BasePoint.padded` raises ranks). | Yes: names are settled with the maintainer in step 7's naming pass. |
| 2026-12-25 | `x + y` and `x - y` on uniform T3s will stay as refusals that name `direct_sum` and `squash_tails` (step 2). | A default that would give a wrong answer raises and names the choices. | |
| 2026-12-26, later | **Two legs that meet have equal widths (the maintainer): "we should outlaw unequal widths. I let your suggestion slide on this when first raised, but probably I should have ruled against it at the time."** So the row below is withdrawn, and so is "widths may differ" in rule R9 as the orchestrator had rewritten it. A leg of width `r` is a leg of size `r`; the caller widens the narrower object first. What follows: `inner` and `allclose` with open legs keep refusing two widths; a seam of `concatenate` between pieces of two TT widths is refused (it used to pad to the wider); a projection of an ambient T3 wider than the frame is refused, the T3 of a tangent against its own frame included (`transport` brings the two to one width inside); and a frame, a base point and a tangent need a `widened` of their own, which did not exist (asked of the maintainer as a next piece, 2h). | His ruling. Before it, the orchestrator had told him of "widths may differ" only in passing: a relaxation of what is refused is put to him as a question. | No. |
| 2026-12-26 | **WITHDRAWN (see the row above).** Projections and transport do not refuse operands of different widths: the legs meet slot for slot, and slots past either width add nothing. (`inner` with an OPEN leg of two widths is refused, naming `widened`, because the result's axis would have no one width.) | A chain widened is the same chain (R7): a leg of width `r` and the same leg with unreal slots appended are one leg. A tangent's T3 is always wider than its frame, and a frame has no `widened`. | |
| 2026-12-26 | **Names from piece 2f, provisional until step 7's naming pass.** The same T3 on the point's legs: `UT3Tangent.to_ut3_on_point_legs()`, `UniformTuckerTensorTrain.pushforward_on_point_legs(v)`, backend `utv_to_ut3_on_point_legs(frame_data, coordinates, shared_data=None)`, `ut3_pushforward_on_point_legs(x, directions)`. The chain's closing vectors from the point's: `UT3Tangent.to_ut3_boundaries(left_boundary='ones', right_boundary='ones')`, `UniformTuckerTensorTrain.pushforward_boundaries(v, left_boundary, right_boundary)`, backend `utv_to_ut3_boundaries`, `ut3_pushforward_boundaries`. | The maintainer asked for functions that do the convention for the user. | Yes: the naming pass. |
| 2026-12-26 | **WITHDRAWN: the plan's choice M3 ("joining chains at a bond whose masks differ is not refused: the slots real in both").** `docs/contributor/deferred_and_rejected.md` recorded the maintainer's rejection of exactly this on 2026-12-22: "like trying to plug in a cord to a plug that doesn't match because the pins are in the wrong locations". The plan put M3 to him as a choice of the builder without saying it reversed that ruling, and piece 2e's implementer, following the plan, removed the quote. With slot `k` meaning component `k`, masks that differ at a seam are pins in the wrong places: it is the uniform layer's form of the ragged layer's shape error. **A seam whose masks differ is refused** (checked when the masks are concrete, rule R12). Restored in piece 2f, the record included. **His answer (2026-12-26): "The pin and plug mental model applies whenever masks are involved."** So wherever two masked legs meet (the open legs of an inner product, an ambient T3 and a frame in a projection, transport), a mismatch of real slots is refused too; that is piece 2g. He adds that re-basing an interior edge in an SVD or an orthogonalization is not a violation (both sides of the edge are inside the function), and that he had read M3 as being about padded widths. | Before a refusal is removed, read `docs/contributor/deferred_and_rejected.md` and `docs/contributor/numerical_contract_catalog.md` for a ruling on it. | |
| 2026-12-26, later the same day | **WITHDRAWN: the row below.** The maintainer objected (his message of 2026-12-26): for `v = [a, 0] [L, H; 0, R] ... [L, H; 0, R] [0; b]` the left leg is the FIRST block and the right leg the SECOND ("mixed"); putting both legs in the leading slots needs a swap matrix at one end, and then a piece of the chain is not the same kind of object as the whole: `([a,0] M)(M M [0;b])` is right, while the swapped form applied to both pieces is not. With `rL[d] != rR[d]` an unmixed block form would plug R pins into L slots. **The T3 of a tangent (`utv_to_ut3`, `to_ut3()`, and `pushforward`) is the two-block chain with end masks `mrL[0]⊕False` on the left and `False⊕mrR[d]` on the right; a caller's closing vectors become `(a, 0)` and `(0, b)`.** Also his: these functions return the T3 of the tangent `v`, never of `x + v` (the code always did; "the shifted point" in the row below was the orchestrator's wrong wording; the retraction adds the point's centers to the coordinates before calling). The orchestrator's supporting reason: the block `[L, H; 0, R]` is the matrix of the dual number `L + eps H`, and the tangent is the `eps` coefficient of the product, its (first row, second column) block; equivalently the block index is the state "the varied core not yet passed / already passed", a chain starts in the first and ends in the second, and a cut bond can be in either, which is why both blocks are real at a seam. **Block order, settled by his rule (2026-12-26): "pick one and use it consistently. If ragged consistently uses one convention, we should use that. If ragged uses different conventions ad-hoc, then we should pick one for uniform, and make a note to update ragged later."** The ragged layer is ad hoc: `tv_to_t3` builds `[[R, 0], [H, L]]` (the after-state first, lower triangular) and `t3_pushforward` builds `[[G, dG], [0, G]]` (`_jet_cores`, the before-state first, upper triangular). So the uniform layer uses ONE: **`[[L, H], [0, R]]`, the before-state first**, for `utv_to_ut3` and `ut3_pushforward` alike; left leg = first block, right leg = second block. Note for later: bring the ragged `tv_to_t3` to the same order (a gauge of the bond there; nothing depends on it). **Also his (2026-12-26): a public function that puts such a chain on the point's legs is wanted: "The user has no idea which convention we are using. It would be more useful to have a function that actually does it, than requiring the user to read the documentation to learn it."** So piece 2f adds, beside each producer, the same T3 on the point's legs, and a function giving the chain's closing vectors from the point's. To be built as piece 2f. | Supersedes the row below. | |
| 2026-12-26 | **The T3 of a tangent is a T3 on the point's legs.** `utv_to_ut3` / `UT3Tangent.to_ut3()` and `pushforward` return the shifted point with the POINT's leg slots, in place, at the doubled width (the slots past the point's width are not real). The two-block chain `[[L, H], [0, R]]`, whose legs are two blocks wide and which needs the closing `(a, 0)`, `(0, b)`, is an internal intermediate; it gets no public function and no closing helper. | Found in 2b: a raw two-block chain handed to a projection met the frame's legs slot for slot and gave a silent zero. Every caller (the dense tensor, transport, the projections, the retraction) needs the tensor on the point's legs. This is the block selection contracted into the legs, which is the environment's own algebra (R7), followed by widening; no slot of the point's legs moves (R6). It makes rule R9's "no default closing" a fact about an internal object: the public T3 of a tangent closes by default as the point does. | The maintainer agreed (2026-12-25) that the tangent's chain has no default closing; this replaces that arrangement by one with no special closing at all. To be put to him in the step's report. |
| 2026-12-25, **reversed 2026-12-26** | ~~The optimizers go on asking for one real slot at each end, in slot 0.~~ The optimizers ask for one real slot at each end, **in any slot**. | Piece 2a showed what the first form cost: `uniform_minimal` used to move the leg's slot, so a fit from a start with its leg slot elsewhere ran, and an existing test (`test_a_fit_does_not_depend_on_where_the_real_slots_are`) asserted it. With legs no longer moved, "slot 0" became a new limitation, added to make a downstream caller work: what the maintainer has refused many times, and what CLAUDE.md says needs his agreement. Nothing in a fit needs slot 0: the leg is closed by ones on its real slot wherever it is. | No: this follows rule R6. |

## What was learned while building

**Two models to reason from, before any decision on legs or masks** (the maintainer, 2026-12-26: "two other models which
may be helpful for your future self: the pin and plug model, and the chain in an environment model"):

| Model | What it says | Its test |
|---|---|---|
| The chain in an environment | A T3, a frame, a tangent is a segment of a larger network. Its two legs are its interface to an environment that the caller holds. A value is told the environment; a chain takes none and keeps its legs exactly. An operation that changes the leg space does so by its own algebra, the same on legs as on bonds, and the closing vectors change by the same rule. | Cut the chain in two and treat one piece as the environment of the other: the operation on the pieces, joined, is the operation on the whole, and a piece is the same kind of object as the whole. |
| Pins and plugs | A masked leg is a plug of `r` slots; the mask says which hold pins; slot `k` is component `k`. Wherever two masked legs meet, the widths must be equal and the pins in the same slots, or it is refused. Nothing is matched by order. **For frames and tangents the legs are also oriented** (the maintainer, 2026-12-26): each core's legs point in or out by a convention, and an out-leg can only meet an in-leg. A left-orthogonal core is `->L->`, so `->L-L->` joins; `->L-><-R<-` does not (two out-legs meeting), nor does `<-R<-->L->` (two in-legs). For plain T3s there is no orientation: pins meet pins and must line up. | Ask of every place two legs meet: do the pins match, and for frame cores, does an out-leg meet an in-leg? Re-basing an INTERIOR edge by an SVD is not a violation: both sides of that edge are inside the function. |

**The orientation of frame legs is already declared and checked in the library, for the sampling engine** (found
2026-12-26, after the maintainer asked). `t3toolbox/backend/sampling/sampling_variables.py` declares the legs of every
core and variable as `(edge, offset, basis, sign)` (`_CORE_LEGS`, `_leg`, `_block_legs`): the edge is a bond, a Tucker
edge or a mode edge; the basis is `L` or `R` on a bond, `D` or `U` on a Tucker edge; the sign is `-` where the arrow
leaves the array and `+` where it enters. `docs/sampling_variables.md`, "Types", is the page. `tests/_step_typing.py`
with `tests/test_sampling_step_typing.py` checks every contraction of the engine's graphs statically (a summed letter
joins a `-` leg with a `+` leg of one edge in one basis; 226 of 352 rows; seeded mistakes must be caught), and
`tests/test_sampling_typed.py` (`TestTheLegs`) checks the declarations against the numbers. Not covered: the algebra
layer's contractions on frames and tangents, joins of two objects, and masks. **What it gives this arc:** a uniform
frame has exactly one mask per (edge, basis): `left` for a bond in `L`, `right` for a bond in `R`, `down` for a Tucker
edge in `D`, `up` for one in `U`, `shape` for a mode edge. So inside one object "the same edge in the same basis" is the
same mask row, and the pins line up by construction; a pattern can differ only where two OBJECTS meet, and that is a
comparison of the mask rows of the matching (edge, basis), made at run time on concrete masks (piece 2g). Use this
vocabulary (edge, basis, arrow) in 2g's messages and in the library write-up of the two models; link to that page, do
not restate it.

Both of the orchestrator's design errors of 2026-12-26 (the tangent's T3 "on the point's legs"; seam masks that combine)
were decisions taken without these.

**Read this first after a compaction:** the three rules that implementers (and the orchestrator) have broken by well-meant
shortcuts, each caught only afterwards: a width read from a mask's values (R4); a leg's slots moved, or a refusal added so
that a caller works (R6, and the project guide's rule on limitations); a fix made by hand and checked only against
hand-picked test files (the orchestrator's fix `9b03e01c5` broke `test_frame_twins`, found by the next implementer and by
CI). After any fix of your own, run `tools/run_gate.sh -n 4 affected`.

(Add here what a later step needs to know and the plan does not say.)

| From | What | Matters for |
|---|---|---|
| 1a | A point padded past its mode sizes (`n > N`): the Tucker down-orthogonalization returns width `min(n, N)`, so the retraction came back narrower than the point and the uniform geometry refused the next step. `UniformManifoldGeometryOps.retract` now widens back to its masks' widths, and the rank-adjustment sweep widens back too. | Steps 3 and 4: `min(n, N)` and `min(n, r*r)` are widths the sweeps produce from shapes; a function that promises its input's widths has to widen back. |
| 1a | The grouped (shared-factor) T3-SVD pass still needs the bond caps, because it rounds bonds before the Tucker truncation; the completion columns outside the output mask are fixed on both paths, checked by hand on eight structures and not asserted by a test. | Step 4's test "the output is zero outside its mask" will assert it. |
| 1a | Existing, both layers, untouched: with shared factors at full Tucker rank, `geometry.randn` gives a Tucker part of pure rounding, which safe mode's `retract` refuses as untied. | U15 (shared factors). |
| 1a | Seen by a user and not in the plan: `UT3FrameWeights.from_ut3weights(UT3Weights.from_ut3svd(x))` fits `x`'s frame only if `x.n <= min(N, x.r**2)`; otherwise narrow `x` first (documented). A fit from a start of wasted rank runs at the start's widths. `stack`'s error names `widened`. | The step's report to the maintainer. |
| 1b | `ufv_augmented_frame` and `UT3BasePoint.augmented` take `tucker_block=None`, `tt_block=None` (default: the old block's widths). The aligned loop has no block arguments: it computes its blocks from integers, `min(max(WD, WU) + oversampling, N)` and `max(WL, WR) + oversampling`, because the default block cannot hold the loop's oversampled ranks. So the plan's "smaller static integer" for the aligned start is not offered. | Step 6, which assembles the aligned loop with masks as data. |
| 2a2 | The property `prefix masks` now speaks of interior edges only (a T3's `tt_edge_mask` rows 0 and `d`, and a frame's `left[0]` and `right[d]`, are skipped), so any function asking for it accepts gaps in a leg. `ut3_corewise_frame` no longer states it: its `right[0]` and `left[d]` are the point's legs. | Steps 4 and 7 (the type language; what the frontend states). |
| 2a2 | An implementer, asked to keep costs down, will read a width from a mask (here: "as far as the last real slot"). Rule R4 has to be named in every brief that creates arrays, and the orchestrator has to look for it. | Every later brief. |
| 1b | Seen by a user: a uniform `x_old` packed at its own ranks (the zero tensor included) must be widened, or packed with `n=`, `r=`, before `augmented_start` raises its largest rank; `UT3BasePoint.augmented` refuses an increase larger than the old width unless a block is given; `ufv_augmented_frame` from `ufv_empty_frame` needs both blocks given. Not measured: the extra run time of the wider loop. From reading only: a direct backend call with non-minimal target ranks and `level_widths` below them could raise "tt_block" from inside the loop. | The step's report; step 6. |
| 2f | `utv_to_ut3` puts the full block core at the end sites too, so the end cores hold `R[0]` and `L[d-1]` at slots the end masks do not mark (junk outside the mask, allowed today). | Step 4: a function that takes a mask returns zeros outside its output mask (R3), so these end blocks are to be zeroed there; a test that compares whole arrays must read through the masks. |
| 2f | The coordinates' size `s` stays as it was: `V/s` and `H/s` in the blocks, the last core times `s`. The frame with `rL != rR` in the tests is hand-built and not orthonormal: it covers `to_dense`, the two new functions and cutting, not projection or retraction. `docs/naming_conventions.md` (line 245) still says the uniform `to_dense()` takes no boundary arguments: to correct in 2g. | 2g; the step's report. |
| 2f | **A silent zero that 2g must turn into a refusal:** `MANIFOLD.project_ambient(frame, v.to_ut3())` returns zero coordinates with no error (the chain's right leg is in the second block, past the frame's slots; checked by the orchestrator: norm 0.0 against 11.36 for `v.to_ut3_on_point_legs()`). With the pins-and-plugs check the real slots of the two right legs differ, so it is refused; the message should name `to_ut3_on_point_legs()`. | 2g. |
| 2f | One Opus implementer took 91 minutes and about 380 thousand tokens. A push made while an implementer is committing carries its commits: before pushing notes, look at `git log origin/uniform-masks..HEAD`. | Sizing; the orchestrator's habits. |
| 1a | One Opus implementer took 69 minutes and about 330 thousand tokens for this piece, the gate's `affected` step included. | Sizing later pieces. |

## Next action

**Written for a session that starts after a compaction (2026-12-26, evening): this section is complete on its own.**

1. **Piece 2f is done and verified** (the state table). CI on its commits (`08218a1b5`) was running when this was written: read it with `gh run list --branch uniform-masks`.
2. **Piece 2g is PAUSED, and the working tree holds its uncommitted changes (2026-12-26). Do not commit, revert or
   push them, and do not start the implementer again, until the maintainer has answered the question on widths.**
   - What happened: the piece was briefed with "widths may differ"; the maintainer then ruled "we should outlaw unequal
     widths"; the implementer was corrected (two messages) and rewrote the code for equal widths; the orchestrator
     reported what that costs (a tangent's T3, twice as wide, cannot meet its own frame) and the maintainer said "we need
     to pause right now and sort this out". The implementer was stopped and reported.
   - The question put to him: **is a width the size of a leg ("width is size": equal widths required, the caller widens),
     or storage ("width is storage": a slot that is not stored holds no pin; two legs fit when their pins are at the same
     slot numbers; with no mask every slot is real, so bare chains of two widths still do not fit)?** The orchestrator
     recommended storage. No answer yet.
   - The tree: uncommitted edits in `t3toolbox/backend/algebra/` (`ut3_masking.py`, `ut3_linalg.py`, `ut3_operations.py`,
     `ufv_operations.py`, `utv_operations.py`, `uniform_augmented_frames.py`), `t3toolbox/manifold.py`,
     `uniform_tangent_vectors.py`, `uniform_tucker_tensor_train.py`, four test files, `CHANGELOG.md`, three docs pages and
     `steps/S2.md`. The CODE is for equal widths; the TESTS and DOCS are still for "widths may differ", so
     `tests/test_uniform_legs.py` fails in the tree (90 failures with subtests in the files that project, transport, join
     or take inner products). Under the first rule the file passed (42 tests); that version of the code was never
     committed. The comparison is `ut3_masking.ut3_require_same_slots` (internal): widths first, then real slots.
   - What equal widths cost, found by the implementer: (1) a tangent's own T3 cannot be projected at its own frame, in
     either form; (2) a T3 wider than the frame cannot be projected there (way round: remake the frame from the point
     widened); (3) a frame with `rL != rR` in width accepts no uniform T3; (4) `ufv_aligned_augmented_frame` can no longer
     be given `MANIFOLD.project_ambient` as its projection, as the docs show, and a hint wider than the loop's frame has
     no public way (the library's own tests use such hints); (5) a user of raw `.data` has no public transport: the
     documented recipe `utv_project_ut3_onto_tangent_space(new_frame, utv_to_ut3_on_point_legs(...))` is refused. Four
     how-do-I programs fail under it. `transport` itself was kept working through a private projection that drops the
     unreal slots of the tangent's T3.
   - When he answers: resume the same implementer (a message to it resumes it from its transcript) with the settled
     rule; then verify as 2f was verified, push, read CI.
   - Unpushed, held so as not to cancel the CI run on 2f: `148f0b78f` (the project guide's new section, the
     maintainer's text) and `5b81c83e2` (notes). CI on 2f (`08218a1b5`): the older environment, the examples and the docs
     passed; the newer environment was still running.
3. **The two models into the library** (the maintainer, 2026-12-26: "these mental models may be broadly useful to record
   in the library itself and not just your memories. Perhaps CLAUDE.md in the architecture section, or perhaps in
   docs/contributor?"). **State 2026-12-26: the wording is with him.** He asked for it in `CLAUDE.md`, framed around boundaries and how cores or subnetworks connect, short, as ideas to reason with and not rules, without the environment paragraph (already there). The orchestrator wrote it into the file before showing him, was stopped, and undid it: **nothing goes into `CLAUDE.md` until he approves the wording.** The second draft he has not yet answered is a section "Connecting cores and subnetworks" with two parts, "Do these two legs fit?" (arrows; pins) and "What should an operation do at the end of a chain?" (cut in two). The first note was: propose to him, before writing: one short paragraph in `CLAUDE.md` beside "A chain is a segment in
   an environment" naming the two models and their tests, and a page in `docs/contributor/` (or a section of
   `docs/boundary_legs.md`) with the tests, the oriented pins of frames, and the worked examples (the direct sum against
   the shared-leg sum; the tangent's `[a, 0] [L, H; 0, R] ... [0; b]`; the re-based interior edge). CLAUDE.md is guidance
   read by every agent: keep it to aims with reasons, and show him the wording.
4. **Close step 2** as step 1 was closed: CI green on `uniform-masks` (tests in both environments AND the findings
   check); `reports/STEP2.html` (model: `reports/STEP1.html`) with what was built piece by piece, what a user sees
   (closing vectors `r` wide; `+`/`-`/`sum_stack` gone, `direct_sum` then `squash_tails`; the T3-SVD and retraction keep a
   gappy leg in place; a fit works with a leg's slot anywhere; the tangent's chain and its two helper functions; seams and
   meeting legs refused on a mask mismatch), the decisions the maintainer might have made differently, and the
   orchestrator's three reversals (slot 0; the tangent's T3 on the point's legs; M3); then
   `git branch -f graded-messages <the step's last commit> && git push origin graded-messages`; mark the step in this
   page's table, in the unit's `README.md` and in `dev/HANDOFF.md`.
5. **Then step 3** (functions of the chain, without masks): cut it into pieces from `steps/S3.md`; it is large and
   mechanical; the engine losing its masks (P6 of the plan) is its one design piece.

Standing: commits on `uniform-masks` end with the two trailer lines of "Commits" above (the Claude-Session line of the
session doing the work); implementers do not push; after any fix of your own run `tools/run_gate.sh -n 4 affected`.
