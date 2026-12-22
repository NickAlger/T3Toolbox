# Where "junk in, clean out" was read blindly: a survey

2026-12-05. Read-only survey of the committed library at `b0e533cb` (the library is identical at `graded-messages`
`899e0aa5` and at `bc733c46`, which adds only decision 194), against the refined rule of `K_ARC_DECISIONS.md` 191:
**what is new in an output has zero padding; what is carried through from the input is returned untouched.** Every
claim below was measured on a copy of the commit; the scripts are in
`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/junk_rule_survey/scripts/`
(`s1` to `s7`; `common_setup.py` builds the inputs: shape (4, 5, 3), padded to N = 7, ranks 4).

## Summary

- Two places in the committed code apply "clean out" to something carried: the engine's `'w'` echo on the uniform
  layout (planned in `PACKING_PLAN.md` §3.2, built in K5) and the TT supercore of `ut3_unscale_coordinates` (K5, by a
  review ruling that overturned the design's own "returned as given"). Neither changes a real value. Both break
  "returned as given", and the ragged layout still keeps it. The engine's docstrings now disagree with each other about `'w'`.
- The K7 registry has a bigger effect. It compares every output it reads bitwise between a clean run and a junk run,
  so it requires that any carried output it reads be cleaned. Returning the echo as given makes its row fail. Its
  known-gap row also aims to zero the output of `UNIFORM_COREWISE.project`, which is the identity. It never reads a
  returned frame, so it would neither require nor catch a frame being zeroed.
- `PACKING_PLAN.md` argues that a later option to skip the engine's entry masking is safe because outputs are
  "canonical everywhere". Under the refined rule that is no longer true.
- What was nearly done is right today. All 15 frontend operations that return a uniform tangent hand back the given
  frame object with its arrays untouched. The manifold `project` already zeroes the variations it computes.
- Not caused by the rule, but found on the way: `local_model(frame=)` wraps the caller's frame in a new object (P16).
  The model's tangents are therefore not at the caller's frame object. The identity fast path is lost, and with
  non-finite padding the model refuses tangents built at the caller's own frame.
- 14 groups of sentences state the plain rule. They are listed below.

## Findings, most serious first

### 1. The engine's `'w'` echo is cleaned on the uniform layout (a carried object rewritten)

- **Given and returned:** probe and apply return `'w'` as an echo of the sample, which the engine never computes. On
  the ragged layout the engine returns the given object. On the uniform layout it returns `where(mask, sample, 0)`: a
  new array with its padding zeroed.
- **Evidence:** `backend/sampling_variables.py:2330-2333` (the exit loop sends `'w'` through `_mask_variable`), and
  `:1600-1601`. Measured by `s1_engine_echo_and_held.py`:
  - ragged: `w is sample` is True;
  - uniform, clean padding: `w is sample` is False, bytes equal;
  - uniform, `nan` in the padding: not the given object, padding now 0, real slots bitwise the given.

  Before K5 (`9bf45937^`, line 2186) the uniform echo was `value if (name == 'w' and w_given)`, the given object.
- **When:** `PACKING_PLAN.md:400-401`: "On exit: every output, the `'w'` echo included (today it is returned as given)".
  Built in K5 part S (`K5_partS_HANDOVER.md` S-4; decision 147, "`'w'` is selected on exit for every kind"). The K5
  design note (line 319) says so too: "it was 'returned as given', padding included".
- **What pins it:** `test_sampling_uniform.py:260` checks that the echo's padding is zero (72 subtests added to the
  covering design in K5). `TestKpAtTTSlack`'s layered control kills a mutant that skips the selection for `'w'`. The K7
  registry row `sampling_variables` 0 wants `'w'`: `s7_registry_demands.py` shows the row fails if the echo is
  returned as given ("a value differs"). Meanwhile `test_sampling_variables.py:151-160` and
  `test_sampling_entries.py:202` pin `assertIs(w, sample)` on the ragged layout.
- **Refined rule:** the echo is carried. The uniform echo should be the sample as given, as on ragged. The entries
  kind's `'w'` is the one-hot vectors, which the engine computes, so zeroing it stays right.
- **How much:** small for users. No library caller wants `'w'` of probe or apply. A user who asks for it on uniform
  gets a copy (one `where` of the sample's size) where ragged gives the object. The engine's own texts contradict each
  other (sentences 5 to 8 below). Sure.

### 2. The K7 registry requires carried outputs to be cleaned (a meaning changed)

- **What it does:** `run_case` (`tests/test_junk_coverage.py:351-354`) asserts that every leaf of every output is
  bitwise equal between the clean run and the junk run. A carried input returned untouched holds junk in the junk run
  and zeros in the clean run, so any carried output it reads must be cleaned for the row to pass.
- **Three consequences, measured or read at `HEAD`:**
  - The `'w'` row (finding 1) fails under the refined rule (`s7`).
  - `KNOWN_G2` (`:146-150`) sets this row's target: "one selection of the result with the geometry's masks in
    `UniformCorewiseGeometryOps.retract / project`". The frontend row `UNIFORM_COREWISE.project` (`:277-278`) is known
    until the variations it returns have zero padding. That `project` is the identity: `s2_tangent_frames.py` shows it
    returns the very tangent it was given. Its output is wholly carried. Under the refined rule it should stay the
    given object, and the corewise leak should be fixed in the retraction alone, which builds a new point. The
    gradient that reaches the corewise `project` in an optimizer comes from the engine and already has zero padding.
    Selecting in the backend `project` would add a `where` on every Hessian product and gradient for nothing.
  - `leaves()` (`:312-321`) reads only the variations of a returned `UT3Tangent`. No row checks the returned frame, so
    a change that zeroed a carried frame would pass every row unseen. The local-model row "a user's frame" (`:245-247`)
    reads the gradient's variations only.
- **When:** K7 part ABC (`955290e5`). Its design followed G2 literally: "real parts bitwise equal and output padding
  zero" (decision 177).
- **Refined rule:** a row should compare new outputs only, and check a carried output by `is` (or bitwise against the
  junk input). Decision 191 already says this for the future `project` row.
- **How much:** the registry is what keeps new code to the rule, so as written it pushes the plain rule onto new code.
  Medium. Sure about the mechanism. Whether the corewise `project` counts as carried is the maintainer's call.

### 3. `ut3_unscale_coordinates` cleans its TT supercore (a carried object rewritten; a judgement call)

- **Given and returned:** `(B, G, shape, masks)` in; `(B * scales, G', shape, masks)` out. The function never
  computes on `G`. Since K5 `G'` is `where(mask, G, 0)`. `shape` and `masks` are returned as the given objects.
- **Evidence:** `backend/data_preparation.py:1015-1018`; the docstring at `:904` and `:917-921`. Measured by
  `s4_unscale.py`:
  - `G'` is not the given array, even with clean padding;
  - its real slots are bitwise the given ones, and its padding (given 1e3) is now 0;
  - `shape` and `masks` are the given objects;
  - the frontend method returns a new tensor whose `tt_supercore` is not `ux.tt_supercore`.
- **When:** K5. The design note first had "The TT supercore, the shape and the masks are returned as given."
  `K5_DESIGN_REVIEW_r1.md` F3 objected on the grounds of "G2 ... canonical output, the echoes of inputs included".
  Decision 142(a) ruled: "`ut3_unscale_coordinates` selects its TT supercore's padding too ('exact zero in every
  output's padding' has no exception)". Part S then converted `assertIs(out[1], given[1])` to "real slots equal,
  padding zero" (`9bf45937`, `tests/test_data_preparation.py`).
- **Refined rule:** two readings.
  - The returned point is a new tensor, as in `retract`, so it gets zero padding.
  - The TT supercore is carried exactly like the masks and the shape beside it, which the function returns as given.
    The K5 design note itself called it "the input's echo".

  The second reading is the one decision 191 describes ("a carried object is returned untouched"). I recommend it: it
  restores the test's `assertIs` and the design's first sentence.
- **How much:** small. The function is called once per fit, and no value changes. A copy of the largest supercore is
  made per call, and the identity is lost. Sure about the facts; the classification is the maintainer's.

### 4. The plan's premise for skipping entry masking (a meaning changed)

- **The text:** `PACKING_PLAN.md:407-408`: the option to skip the engine's entry masking "moves to Part 2 ... This
  sub-arc delivers what makes it safe: canonical outputs everywhere." §10 (`:912`) puts "an audit of the rest of the
  uniform library for G2" on the backlog.
- **The problem:** under the refined rule, outputs are not canonical everywhere. A tangent from `project`,
  `project_oblique`, `transport`, `+` or `randn` keeps the caller's frame with whatever padding the caller gave it
  (`s2`: the given frame object, bytes untouched). So do `local_model(frame=)` and `newton_cg(start_frame=)`, which
  keep the caller's frame arrays (`s3`; `tests/test_optimizers_frontend.py:1183` pins it), and so does a batch's
  `take`. If the engine skipped its entry selection, the junk in such a frame would reach the contractions. Frames the
  library builds itself (`geom.frame`, through the pad-safe SVD) are clean. Frames handed in are not.
- **Refined rule:** an option to skip entry masking needs its own precondition ("every input made by the library"),
  not "canonical outputs everywhere". The G2 audit on the backlog should audit new outputs only.
- **How much:** no code today. It is a design premise for Part 2 that no longer holds, so it should be fixed before
  that option or that audit is planned. Sure.

### 5. `local_model(frame=)` hands back tangents at a new frame object (identity lost; not caused by the rule)

- **Given and returned:** a `UT3Frame` (or `T3Frame`) from the caller. `model.frame` is a new frontend object built
  from the backend's tuple, with the same four arrays and a new masks holder. `model.gradient`, `hessian(p)` and the
  rest are tangents at `model.frame`, not at the caller's frame. `model.batch` is likewise a new frontend batch whose
  `PackedVectors` are new objects over the same arrays.
- **Evidence:** `fitting.py:925-930` (`frame` derived by `_frontend_frame`), `:1016-1029` and `:912-919` (`batch`
  rebuilt). Measured by `s3_local_model_frame_batch.py`:
  - `model.frame is the given frame` is False, its stores are the given arrays, and the junk is kept;
  - `model.gradient.frame is model.frame` is True;
  - for ragged: `model.frame is rf` is False, and the cores are identical;
  - `model.batch is batch` is False, and `model.batch.y is batch.y` is False, with the same array.

  A tangent the caller builds at the frame they gave passes `_require_at_frame` only through the numerical compare:
  0.37 ms per call against 0.15 ms for one at `model.frame`, on a loaded machine. Under `unsafe()` or a trace, only
  structural checks run. `s5_guard_nonfinite.py` shows that with `inf` in the frame's padding (outside the stated
  contract for cores), a model built with `frame=` (under `unsafe()`, since `check_given_frame` refuses such a frame in
  safe mode) refuses `gn_hessian` of a tangent at the caller's own frame. `model.gradient + v` is refused too: the
  identity path is gone, and the masked compare multiplies `inf` by 0.
- **When:** P16 (`eb4d5732`, "the frontend frame derived from the backend", D6). This is not the junk rule.
- **Refined rule:** the frame is carried. When the caller gives one, the model's tangents should be at that object.
  Keeping the given frontend frame when `frame=` is given would restore the fast path and the caller's own `is` checks.
- **How much:** no wrong value. With finite padding everything passes, a little slower. A caller who tests
  `g.frame is my_frame` gets False. Sure.

### 6. `PackedVectors` promises zero padding on every object the library returns (a sentence; behaviour right)

- **The text:** `uniform_tucker_tensor_train.py:81-82`: "every `PackedVectors` the library returns has zeros there"
  (also `PACKING_PLAN.md:479-480`).
- **The behaviour:** false for carried members. `s3` shows that `model.batch.y` and `batch.take(...).y` keep a given
  padding of 7.0. Both are right under the refined rule; `take` already says so (`fitting.py:438-439`). The sentence
  needs "new" in it. Sure.

### 7. The K7 backlog lists a carried `take` beside a new `to_ut3` (a meaning; low)

- **The text:** `LOG.md` "K7 complete", Carried: "`UT3Tangent.to_ut3` and the frontend batch's `take` pass padding
  through" (from decision 186).
- **Refined rule:** `to_ut3` builds a new tensor, so it stays a gap. A draw is a gather of carried data, so its padding
  is the batch's own, as its docstring says. Fixing `take` would add a `where` per draw in the stochastic optimizers.
  Drop `take` from the gap list. Sure.

### 8. A held variable that is also wanted comes back as a cleaned copy (a carried object rewritten; niche)

- **Evidence:** `s1`:
  - uniform: `held mu returned is mu` is False, bytes equal;
  - ragged: a new tuple of the same arrays.

  The entry selection is needed, because the engine reads the value. The exit copy is the question. It was masked by
  a product on exit before K5, so this does not come from the arc.
- **How much:** negligible. No library caller wants a name it holds (the oracle's `held_out` carries the given slots
  as the same arrays: `s1`). Listed so the list is complete.

### 9. The local model's guard masks both frames even when they are one object (a cost; known and ruled)

- **The code:** `_require_at_frame` (`fitting.py:695-702`) computes `ufv_apply_frame_masks` on both frames before
  testing `p.frame is frame`. That cleans copies of a carried frame for a comparison the identity already decides.
- **Measured:** 0.15 ms per call on the identity path (`s3`).
- **Status:** decisions 182 and 184 recorded this and did not take it (0.07 ms). `UT3Tangent._check_same_tangent_space`
  and `stack_tangents` short-circuit correctly.

## Tests whose identity or bitwise assertion was weakened, K2 to K7

From `git show` of each squash, `8771fe33` to `37415450`, every removed `assertIs` or `array_equal` in `tests/`:

| Change | Slice | Why | Right under the refined rule? |
| --- | --- | --- | --- |
| `assertIs(out[1], given[1])` became "real slots equal, padding zero" (`ut3_unscale_coordinates`' TT supercore) | K5 | the selection | No, or at best debatable (finding 3) |
| `assertIs(again.y / .full_weight, packed...)` and `assertIs(pack_batch(packed).sample, packed.sample)` became a `TypeError` | K5 | a new refusal: a batch is packed once | Yes: not a cleaning. The block weight and apply's `y` are still `assertIs` |
| `assertIs(uf.pack_sample(...), packed)` removed | K5 | the function was deleted | Yes |
| `assertIs(packing.pack_vectors, ut3_operations.pack_vectors)` removed | K5 | the re-export was removed | Yes |
| `assertIs(fitting.LeastSquaresBatch, LeastSquaresBatch)` became `assertIsNot` | K4 | each tier has its own class | Yes: not a carried object |
| `assertIs(y_rescaled, y)`, `assertIs(out[1], y)` | K6 | moved, kept | Yes |

K5 also **added** assertions that pin the cleaned echo (finding 1), and K7 added the registry row that requires it
(finding 2). K7 weakened nothing: its replaced store test became a refusal.

## Checked and right

| What | Measured |
| --- | --- |
| Frontend operations that return a uniform tangent: `UNIFORM_MANIFOLD.randn`, `project`, `project_oblique`, `project_ambient`, `transport`, `randn_like`, `UT3Tangent.zeros`, `+`, `-`, scalar `*`, `-v`, `normalized`, `stack_tangents`, `sum_tangents` (and by reading: `unit`, the three transposes, `absorb_weights`) | the given frame object, the four store arrays identical, bytes unchanged, with finite junk in the frame's padding (`s2`) |
| `UNIFORM_MANIFOLD.project` and `project_oblique` with junk in the variations' padding | the new variations have zero padding (`s2`): already what decision 191 asks |
| `UNIFORM_COREWISE.project` | returns the very tangent (`s2`) |
| The oracle's `held_out` given a `held` | the given slots are the same arrays (`s1`) |
| The ragged engine's `'w'` echo | the given object, not cast (`s1`; pinned by the tests above) |
| `ut3_unscale_coordinates`: `shape`, `masks` | the given objects (`s4`) |
| The frontend batch: `pack`, `unpack`, `take`, `.data` | the block weight is the given object; `.data` hands the same arrays; `unpack` gives views; `take` keeps the batch's padding (`s3`); `data_metric` (new) zeroes its padding (read) |
| The backend local model and `newton_cg(start_frame=)` | hold the caller's frame arrays as given (`s3`; `test_optimizers_frontend.py:1183`); the optimizer's `stats` hold strings, not frames (read) |
| The corewise frame `(B, G, G, G)` | holds the point's arrays as given (`ufv_conversions.py:122-140`) |
| New outputs: the engine's outputs, the 19 twins, `data_metric`, the unscaled Tucker supercore, the manifold retraction | zero padding (K5 and K7 evidence; `s1`, `s4`) |
| The jit cache keys | rewrapped objects (finding 5) carry value-hashed masks holders and static mode sizes, so no new key comes from any finding |
| New outputs that are not yet zero (gaps under either reading) | the corewise retraction (the optimizers' `KNOWN_G2` rows) and `UT3Tangent.to_ut3`: on the backlog, rightly |

## Sentences that state the plain rule

Each would lead a reader to zero a carried object. The refinement is the same everywhere: "every **new** output has
zero padding; what is carried through is returned as given."

1. `docs/contributor/testing_strategy.md:96-97`: "every output's padding is exactly zero."
2. `docs/contributor/testing_strategy.md:98-99`: "which select every input on entry and every output on exit."
3. `docs/contributor/testing_strategy.md:112-113`: "asserts the outputs bitwise equal" between the clean and the junk
   run. This holds for new outputs only; a carried output is checked by `is` (finding 2).
4. `docs/contributor/testing_strategy.md:125`: "Its outputs' padding is zero."
5. `backend/sampling_variables.py:343`: "every output is what it is with zero padding".
6. `backend/sampling_variables.py:352-354`: "the `'w'` of probe and apply included (the sample as read, its padding
   zero): every output's padding is exactly `0`."
7. `backend/sampling_variables.py:1597-1599` (`_mask_variable`): "`'w'` (the sample as read ...)".
8. These contradict sentences 5 to 7 today: `backend/sampling_variables.py:208`, `:903-904` (`_names`) and
   `:2114-2115` (the `want` parameter) say "for probe and apply `'w'` is the sample as given". That is true on the
   ragged layout only.
9. `backend/data_preparation.py:904`: "tt_supercore: its real slots as given, its padding zero". Also `:919-921`:
   "every padded slot of the output is zero" (finding 3).
10. `uniform_tucker_tensor_train.py:81-82`: "every `PackedVectors` the library returns has zeros there" (finding 6).
11. `backend/fitting.py:597-598`: "junk in either padding ... reaches no output". The `held` record it returns carries
    the caller's held arrays as given. This is minor.
12. `tests/test_junk_coverage.py:18-20` (the module docstring: "the same outputs, bitwise"), and `:148-149`
    (`KNOWN_G2`'s fix: "one selection of the result ... in ... retract / project").
13. `dev/graded_messages/PACKING_PLAN.md`:
    - `:40`: "G2, liberal in, canonical out";
    - `:111-113` (§1.3): "the padding of every output is exactly zero ... 'Every public function returns zero padding
      whenever its stated preconditions hold'";
    - `:400-401`: the `'w'` echo;
    - `:408`: "canonical outputs everywhere";
    - `:479-480`: "Every `PackedVectors` the library returns is canonical";
    - `:680`: K5's row, "exact zero padding out";
    - `:912`: "an audit of the rest of the uniform library for G2".
14. Records, superseded by 191 and not to be edited: decision 142(a) ("'exact zero in every output's padding' has no
    exception"); `LOG.md` "K5 complete" ("every output's padding is exactly zero"); `K5_DESIGN_NOTE.md:447`; decision
    177's "output padding zero".

`docs/glossary.md` ("mask-once ... re-mask on exit") and the twins' module docstrings (`ut3_sampling.py:16`, `:110`;
`utv_sampling.py:12-13`) speak of computed outputs only and are right as they stand.

## The in-progress change on `corewise-mask` (uncommitted, read with `git diff`)

- It rewrites no carried object. It touches comparisons and reductions only: `corewise_equal` on the real slots
  (decision 190, J1), the `allclose` methods, and `utv_corewise_inner` by selection. None of these returns an input.
- It helps the refined rule. After J1, a carried frame holding junk and a cleaned copy of it are `corewise_equal`, so
  bitwise comparison no longer depends on padding. `is` stays the only test of "the very object", which is what
  decision 191 relies on. The same-frame guards (`frames_equal` on product-masked frames) are untouched, so the
  non-finite case of finding 5 is unchanged.
- The cost of the new `utv_corewise_inner`, by `s6_wip_inner_cost.py` (HEAD copy against a copy with the diff applied;
  about 25,000 elements per operand; loaded machine):
  - eager: 0.53 ms against 0.64 ms per call;
  - under `jit`: the same constants, 4 bool constants of 49,920 elements in both.

  Not a junk-rule concern. The geometries' `inner` is on the CG path, so it is worth knowing.
- Its two new registry rows (`UT3Tangent.corewise_norm`, `allclose`) return numbers, so they are fine.

## Not covered

- The rest of the uniform library outside sampling, fitting and the tangent operations: `ut3_operations`
  arithmetic, `ut3svd`, the `ufv_*` conversions, the weights' `absorb`, the padded frames' `align_padded`, and `sharing`.
  G2's scope was sampling and downstream. A carried part inside those (for example the frame in
  `UT3Tangent.align_padded`'s result) was not checked.
- The shared geometries (`SharedGeometry` over a uniform base) were not measured, only read through the backend `project`.
- Stacked `C` and `K` cases, float32, and runs under `jit` (identity does not survive a `jit` boundary anyway).
- The optimizers' internal per-step objects (only what they return was checked).
- The per-call cost of the engine re-selecting a frame held fixed through a CG loop. That is "junk in", not
  "clean out", and the Part 2 option of finding 4 is its remedy.
