NOT YET

# K7 design review, round 1

Reviewer (Claude), 2026-12-05, of `K7_DESIGN_NOTE.md` revision 0 and `k7/prose_edits.md`, on `126b2b90` (the library
is K6's `e2dbba9b`). I wrote `k7/REVIEWER_PRENOTES.md` before I read the note, with tools of my own
(`k7/reviewer_tools/`). Scratch: `scratchpad/k7_reviewer/` (`base/` = `git archive HEAD`; `hp/` = `base/` with the
design's prototype `k7/proto/_hostile_padding.py` installed from `conftest.py`; `out/` the records).

**Verdict.** The substance holds under my own tools. The diagnosis is right: most builds are inline, and "the helpers"
would miss them. The two layers are the right mechanism (O1 below gives both sides). The failure census matches mine
class for class, and the mutant table is convincing. G-1 is real: I reproduced it independently with a script. One
blocking finding and five should-fix findings remain. The blocking one is the guard's own failure mode: **the door
turns itself off silently when its own code fails, and I measured a mutant surviving because of it.** Each finding
below stands on its own, for a fresh implementer.

## What I checked, independently

- **The census of failures under hostile builds**, by my own plugin (`k7_hostile.py`: library builders return junk
  when called from `tests/`; 52 files; records `out/off`, `out/finite`, `out/inf`, `out/helpers`).
  - Control: 1,656 passed.
  - Finite junk: 19 nodes fail. My classes A to D, G and H match the note's rows 14 to 30 node for node: the 10
    canonical-output tests, the 2 precondition tests, the padding comparisons and references, and the `== 0` helper.
  - The note's 13 G-1 nodes did not fail under my tool, because I did not wrap `UNIFORM_MANIFOLD.randn`.
  - Mine has 2 nodes the note lacks (`backend/test_uniform_fitting.py::TestUniformGeometryOps`, corewise rows). They
    come from wrapping the direct `UT3Tangent(...)` constructor, which the design does not wrap (m1).
  - **No real value moved in any run.**
- **G-1 reproduced** (a script): a frontend uniform `LocalModel` refuses `model.hessian(t)` for a tangent whose frame
  is the model's frame with `1e3` written into its padding. It reports "at a different frame", and accepts the same
  tangent at the model's own frame object.
- **The prototype plugin, installed** (`hp/`):
  - It is active: `test_packing.py::TestPackVectors` gives 9 failures under it and 0 with
    `T3TOOLBOX_HOSTILE_PADDING=off`.
  - **The eight compile-once / jit tests of `tests/test_dispatch.py` pass under it**: `test_jit_curvature_lift`,
    `test_jit_derivative_kind_two_holes`, `test_jit_inner_product_two_hole`, `test_jit_optimizer_wholestep`,
    `test_jit_pad_safe_svd`, `test_jit_plain_kind_two_holes`, `test_jit_uniform_local_model`,
    `test_jit_uniform_optimizer_wholestep` (8 passed, 68 s, run by `-k`, never the whole file).
- **The door's wrapper failing** (B1 below): measured on three files.
- **Every other binding of the wrapped functions**: none today. No `t3toolbox` namespace binds `pack_vectors`,
  `pack_batch`, `t3_to_ut3`, `t3frame_to_ut3frame`, the engine or `ut3_unscale_coordinates` under another name.
- **`frame_form`'s callers, by a trace** (`k7_frame_form_trace.py`, 8 files, 274 passed):
  - The callers: the engine (`_closure_facts`), `_require_layout` (every twin and ragged sampling function), the
    public readers **`frame_shape`, `frame_stack_shape`, `frame_padded_width`**, the oracle (`query`,
    `_y_metric_y_terms`), the geometry (`_require_frame_form`) and the frontend's `fitting._frontend_frame`.
  - **A frame with a store in the other form reaches it only from the one pinned test**:
    `test_a_store_given_as_a_sequence_of_cores`, 2 calls, each through `_closure_facts`, `frame_padded_width` and
    `frame_stack_shape`.

## Findings

### B1 (blocking). The door passes any call through unread when its own code raises, so a bug in the plugin hides itself and the mutants it should kill

**Where.** `k7/proto/_hostile_padding.py`, `_door`: `except Exception: return function(*args, **kwargs)`. The note's
§3.1 says "whatever the wrapper cannot read (a malformed call, a ragged frame) it passes on unchanged, so every
refusal is the library's".

**Evidence** (`hp/`, three files, the dedicated junk tests deselected with `-k 'not junk and not garbage and not
hostile and not dirty and not corrupt'`):
- The setup: in the engine, the direction `V`'s entry selection is removed (the note's M1 for `V`).
  `test_frontend_sampling.py`, `test_transposes_typed.py` and `test_fitting.py` are run with the door working, then
  with `_engine_door` made to raise on every call.
- **The mutant's kills drop from 6 nodes to 0, and nothing in the run reports that the door was off.** (The 52
  failures common to both runs are layer 1's G-1 nodes, since the library has no G-1 fix.)
- The note's own census adds 38 engine calls, 25 queries and 10 unscalings passed through unread. Today these are
  refusal tests; tomorrow they could be a broken door, and no one could tell the difference.

**Why it matters.** Layer 2 is the only layer that kills the stores' and the directions' mutants (note §2.5: `V` 41
and `D_dot` 101 reports under layer 2, 0 under layer 1). A door that is silently off leaves the slice's main claim
untested, in the green suite the maintainer reads.

**What would resolve it.**
- A pass-through is legal only when the library then refuses the call. If the wrapped function returns normally
  after the door could not read its arguments, the plugin raises (or fails the test, naming the wrapper's exception).
- The plugin's own test (note §5.1 item 1) gains two rows: a reference engine call is junked (the spy on `_masked`
  sees junk), and an adapter that raises on a well-formed call fails.
- The same rule applies to layer 1's `post` functions: a `post` that fails must not return the clean object
  silently. The prototype's `_made` has no `try` today, which is correct; keep it so.

### S1 (should fix). The meta-test's enumeration is a fixed list, so a public function in a new module escapes it

**Where.** Note §3.2 (`SOURCES`); `k7/proto/test_junk_coverage.py:47-52`: seven modules and two classes in the
prototype; the note lists more classes.

**Evidence.** A function added to a new `t3toolbox/backend/ut3_something.py` and its `__all__` appears in no source.
The meta-test passes, and so does the note's M6, which only adds to `ut3_sampling`. The orchestrator has ruled that
classifying every backend module is wanted, provided an unclassified new module fails.

**What would resolve it.** A module-level classification of every `t3toolbox.backend.*` module and of the frontend
modules, walked by `pkgutil`, each in exactly one class:
- enumerated: its names go into the buckets;
- outside G2's scope, with one reason per module (for example `ut3_linalg`, `ut3_svd`, the weights: the backlog);
- ragged only / reads no padded data.

A new module in no class fails. A mutant adds a module with a public function and must be caught.

### S2 (should fix). The meta-test's junk cases can pass vacuously, and under the plugin their "clean" run is not clean

**Where.** `k7/proto/test_junk_coverage.py`, `Env` and `TestJunkCases.test_each_case`.

**Evidence.**
1. Nothing asserts that `Env(s, 'hostile')` put junk where it says it did. If the junk writer returned its input
   (for example `dirty` with an empty mask), every case would compare clean with clean and pass.
2. `Env` builds its objects by calling `from_t3`, `pack_vectors`, `from_t3frame` and `from_t3variations` from a file
   of `tests/`. Under the design's own layer 1, the "clean" `Env(s, None)` therefore gets junk, with draws different
   from the hostile one's. The comparison is then hostile against hostile, not clean against hostile.
3. With `T3TOOLBOX_HOSTILE_PADDING=off`, the cases' strength depends on `Env` alone.
4. `Env`'s cores get **finite** junk (`core = 'finite'`). So the meta-test, which is the per-name guarantee, cannot by
   itself see a store or direction masked by a product rather than a selection. Finite junk cannot tell the two
   apart; the note's own D2 makes this argument for the door.

**What would resolve it.**
- `Env` is built and the cases are called under `canonical_padding` (both layers off), so the meta-test makes all
  its own junk and is independent of the plugin's switch.
- For every paddable input it builds, `Env` asserts that each padded slot differs from the clean one, `inf` and `nan`
  both present.
- The cores of the mask-holders' cases (the twins, the engine, the oracle, unscale) get hostile junk. Finite junk is
  kept only for the cases that also run non-sampling uniform code (the frontend `LocalModel`, the optimizers), whose
  user contract is finite cores.
- A mutant in which `dirty` returns its input must fail the meta-test.

### S3 (should fix). The plugin patches module attributes; nothing stops a future library import from bypassing the door

**Where.** `_hostile_padding.install()`, for example `sv.sampling_variables = _door(...)` and
`packing.pack_vectors = _made(...)`.

**Evidence.** It works today, because no library module binds these functions by name (my scan: none). A later
`from t3toolbox.backend.sampling_variables import sampling_variables` in a library module would send every internal
call from that module around the door, silently, the same failure mode as B1.

**What would resolve it.** The plugin's own test asserts that no loaded `t3toolbox` namespace holds an unwrapped
original of any wrapped function (an identity scan over `sys.modules`; `k7_hostile._replace_everywhere` is a model).
Alternatively, `install()` rebinds by identity in every namespace.

### S4 (should fix). Rows C3, C4 and C8's named fix, "its `.array`", is true only of a canonical `PackedVectors`; the note opts the test out instead of fixing the words

**Where.** `tests/test_jets.py::TestTheCarriedRefusals` rows C3, C4 (packed) and C8 (a `PackedVectors` given to
`probe_data_metric` or `affine_jet`); the note's §2.2 row 24 ("opt-out around the three fixes, `precondition`").

**Evidence.**
- Under layer 1 the fix runs, and its output's padding holds the `PackedVectors`' junk. My finite run and the note's
  layer-1 run agree on this.
- Both functions hold no masks and have zero padding in as their precondition (G-3 states it). A user holding a
  `PackedVectors` they built themselves, or one whose padding a computation dirtied (a relative weight `1/|y|`), is
  sent by the library's own message into a call outside that precondition.
- The arc's rule is that a refusal names its fix and the fix is run to its end. Here the end is non-canonical output.

**What would resolve it.** The words name `.unpack()`: both functions take the ragged form, which has no padding and
so no precondition. Or the words keep `.array` and add "(its padding must be zero: this function holds no masks)".
Either way the test runs the fix on a hostile `PackedVectors` and asserts what the words promise, rather than opting
out.

### S5 (should fix). O2's refusal reaches three public readers and the frontend that the note does not name

**Where.** Note §3.4 (a) and prose §0, F1 to F4's "where" column: "the engine, every twin, the oracle, the
geometries".

**Evidence** (the trace above). `frame_form` is also called by the public `sampling_variables.frame_shape`,
`frame_stack_shape` and `frame_padded_width`, and by the frontend's `fitting._frontend_frame`. The pinned test's 2
mixed-frame calls went through `frame_padded_width` and `frame_stack_shape` before the engine. With F1 to F4 these
public readers start refusing too. That is correct, since a mixed frame is structural, but it is behaviour on public
names that the table does not list.

**What would resolve it.** The "where" column names them, and the store-refusal tests (note §5.1 item 3) run one row
through `frame_shape` or `frame_stack_shape` as well as through the engine, a twin and the oracle.

### Minor

- **m1. Layer 1's list leaves out the direct constructors and a few builders.** These are
  `UniformTuckerTensorTrain(...)`, `UT3Frame(...)`, `UT3Variations(...)`, `UT3Tangent(...)`, `PackedVectors(...)`,
  `UT3Variations.from_t3variations`, `UT3Frame.from_ut3` and `ufv_conversions.ut3_corewise_frame`. My finite run
  wrapped them: 641 `UT3Tangent(...)`, 396 `UniformTuckerTensorTrain(...)`, 387 `UT3Variations(...)`, 203
  `UT3Frame(...)` and 94 `PackedVectors(...)` builds from test code. They cost 3 nodes in all: the 2 corewise-geometry
  nodes of m4's family, and 1 artefact of an identity comparison (`v.data == (B, V)`). The note should either include
  them or state the rule that excludes them. My question 11 asks what counts as a builder: `from_ut3` and
  `ut3_orthogonal_representations` are operations whose determinism is a test's subject
  (`TestPadSafeFrame::test_deterministic` failed under my tool for exactly that reason).
- **m2. G-1's fix masks each frame with its own masks and does not compare the masks.** The sibling it mirrors,
  `UT3Tangent._check_same_tangent_space` (`uniform_manifold.py`, just above `:262`), refuses different rank masks
  structurally first. With the fix alone, two frames of different masks whose masked values coincide would pass.
  This is improbable for orthonormal frames, but add the mask comparison, as the sibling does.
- **m3. `corewise_equal` is not reflexive on `nan` padding.** `PackedVectors.corewise_equal(q, q)` is `False` when
  `q`'s padding holds `nan`, and `UniformTuckerTensorTrain.corewise_equal(y, y)` likewise (measured). Both docstrings
  say "bitwise". A packed array's padding "may hold anything", and the design's own layer 1 puts `nan` there. The note
  does not mention it; under layer 1 it shows as `test_packed_frontend.py::TestPackedVectors::test_pickle`, which the
  note does not table: in my `inf` run it failed, and the note's prototype may not reach it. The cheapest honest fix
  is a byte comparison (`array_equal(..., equal_nan=True)`, or comparing `.tobytes()` after a dtype check), one line
  per class. It is a library change outside the guards: for the orchestrator.
- **m4. `UNIFORM_COREWISE.project` is the identity and returns its input's padding** (measured: `1e3` in, `1e3` out;
  `UNIFORM_MANIFOLD.project` returns `0.0`). It belongs to G-2's family. The KNOWN / backlog reason should name the
  corewise geometry's `project` together with its retraction.
- **m5. The backend `data_preparation.probe_rescale_coordinates` given `None` as a sample member returns a `(N_i,)`
  array of `nan` for that mode, with no error** (`None` is cast to `nan` and broadcast against the scales). F5 covers
  only the frontend faces. Either give the backend faces the same `_is_member` read (cheap), or record it as the
  backend's "checkers, not guarantees".
- **m6. The padding of a transpose's output is judged by its own attached masks** (the meta-test's `pad_variations`
  reads the output `UT3Variations`' masks). A too-permissive attached mask would weaken the check silently. Judge it
  by the gauge masks derived in the test from the input frame, as `TestTheTwinsWithJunk` judges by the ragged
  reference.
- **m7. BACKLOG and KNOWN should not grow silently.** In the prototype `BACKLOG = set()`; the note has about 150
  names. Give each BACKLOG module or class one reason, and each KNOWN entry a reason and an owning slice, so that a new
  name dropped there is visibly a decision in the diff.
- **m8. Runs that bypass the plugin, and seeding at collection.** Builds made at module level (at collection) are
  seeded by a stale node id. `python -m unittest` runs the tests with no plugin. Say both in `conftest.py`'s
  docstring, and add a `pytest_report_header` line ("hostile padding: on") so that a reader of any CI log knows the
  mode.

## O1, the mechanism: both sides, then my recommendation

**For the plugin, measured:**
- *Exposure.* Today 7.0 % of the suite's 41,585 uniform engine calls see any junk, 0.4 % non-finite. The optimizers
  see none: `newton_cg` 0 of 3,327 calls, `mc_sgd`, `adam`, `padded_start` and both `LocalModel.gradient`s 0. With
  layer 1 alone (my tool) the share is 59 % of calls and 213 of 236 tests; the door adds every input of every
  mask-holder call.
- *Mutants.* With the dedicated junk tests deselected, 6 of the note's 8 input mutants survive with no default. Layer
  2 kills all 8; layer 1 kills 6.
- *G-1*, a bug no test had found, was found by layer 1.
- *Coverage.* It reaches the tests not yet written. And it is cheap: 3 to 8 % of an engine call at the door, nothing
  measurable for layer 1.

**Against, in trust:**
- *Every test runs a wrapped library.*
  - A wrapper bug can hide: B1, demonstrated.
  - A wrapper can fake a failure, by an identity broken (my m1 artefact) or by an exception from its own code.
- *"Called from test code" is decided by `sys._getframe(2)`.* This is reliable in CPython. It misses objects made by
  a helper outside `tests/`, and it reads a call through `functools.partial` or `map` correctly.
- *jit, vmap and grad.* Tracers pass through both layers. So the door never junks inside a compiled program; layer 1's
  junk enters a jitted function only as data, which is enough. The eight compile-once tests pass under it (measured).
- *xdist.* The context variable and the node-id seed are per worker, so a failing test reproduces alone.
- *What a contributor sees.* A failure under the plugin alone surfaces as the library's own message: G-1 read "at a
  different frame". It is diagnosed with the switch, which works (measured).
- *Doctests and examples run without the plugin.* They are the users' mode, on canonical inputs; the suite becomes
  the only place junk is exercised.

**The alternatives, measured against it:**
- *Helpers only.* 57 % of engine calls and 185 tests (my `helpers` run), 4 failing nodes, cheap. It would not have
  found G-1 (`test_fitting.py` builds inline), and every new inline test is clean: the erosion the maintainer fears.
- *An explicit conversion of the ~750 call sites to hostile builders.* Nothing is wrapped, and every test says what it
  gets. But a new test with `from_t3` is clean again. **The meta-test does not cover that**: it enumerates library
  names, not test call sites. It would hold only with a scan test that forbids direct builder calls in `tests/`
  outside the hostile module or an opt-out. That makes "remember" enforced, at the price of a large diff and tests
  that no longer read like user code.
- *The door alone.* No stack inspection, nothing a test builds is changed, and it covers the library's internal calls
  and kills every input mutant. But it sees only the three mask-holders' inputs: **it would not have found G-1** (a
  guard on frames) nor any non-mask-holder code that reads a packed array's padding before the engine (a frontend
  method, an optimizer's norm). Those are exactly the new code the concern is about.
- *The suite twice in CI, plain and hostile.* A plugin-only failure becomes visible as such, at double CI time (about
  40 min a leg). The part T gate already runs it both ways once.

**Recommendation: the plugin with both layers, on these conditions** (what must be true for me to sign it):
1. B1 fixed. The door never passes silently a call that the library accepts.
2. S3 done: no unwrapped binding left anywhere.
3. A test file of the plugin itself (note §5.1 item 1, plus B1's two rows and S3's scan). The plugin stays one module
   of about 400 lines, with its own table and no import of the engine's private names (its M8).
4. The switch, a report-header line, and `conftest.py`'s docstring saying what runs and how to turn it off.
5. Part T's gate runs on and off (planned), and the release checklist keeps one `off` run of the suite. CI can stay
   default-only.
6. The note says what each layer does not reach: tracers, and objects made outside `tests/`.

## O2 to O4

- **O2 (stores by container): refuse, as the note proposes.** It is structural. Both forms run today, neither is
  released, and K5 carried it here.
  - F1 to F4 are `TypeError`s for a wrong container, by the arc's rule.
  - The words name runnable fixes: `np.stack(<S>)` for padded slices, `tuple(<S>)` for equal cores, and a whole
    conversion for the rest.
  - The trace finds no caller passing a mixed frame but the pinned test.
  - Add S5: the public readers are reached too.
  - One check for the build: a jax array or a tracer as a store must read as "one array", since `frame_form` runs
    under `jit`. A `PackedVectors` as a store gets its `<given>`, as the note says.
- **O3 (G-2): accept KNOWN, with m4 and m7.** The KNOWN check is right: the case runs, its real slots must be equal
  and finite, and its padding must still hold junk, so a fix turns it red and moves it. Growth is visible only if each
  entry carries a reason and an owner (m7).
  - **The better answer** is one selection of the result in `UniformCorewiseGeometryOps.retract`, and in
    `utv_corewise_retract` for the frontend, with the masks the geometry already holds as host constants. That is one
    `where` per supercore per step, which jit constant-folds. It makes every corewise optimizer result canonical, and
    `project` could take the same selection.
  - It is small and cheap, but it is the backlog's function under the scope ruling. I would accept either; I lean to
    KNOWN in K7, with the one-line fix named in the reason, so that the maintainer can pull it forward.
- **O4 (rescaling members): accept.** It uses the layer's own `_is_member` and matches `x.probe` and the checkers.
  Consider m5 for the backend faces at the same time.

## For the revision

B1 and S1 to S5 are to be fixed in the note and the prototypes; m1 to m8 are to be answered.

A note for the implementer: the prototypes' strength is their reach, and their risk is that the guard can be green
while off. Every fix above is a check that the guard ran.
