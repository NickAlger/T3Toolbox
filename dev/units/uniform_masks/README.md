# U25. The uniform layer: masks apart from supercores

## The idea

A uniform T3 is stored in padded arrays, the supercores. Masks say which rank slots of the padding are in use; the other slots hold junk. The library used to keep
the two in one object. We are taking them apart: the arrays are one object, the masks another, and the caller holds both.

Why bother: during a fit the ranks change and the array sizes need not. If the masks are ordinary data beside the arrays, one compiled program serves every
rank pattern, and a derivative is a derivative of the arrays alone.

That is the whole project. It is a rearrangement of a working library, and nearly all of it is mechanical.

## Start from the code

**`t3toolbox/uniform/` is the uniform T3 done this way, and we like how it came out.** Read the opening example in `__init__.py`; in `tucker_tensor_train.py` the class `UT3Supercores` and a handful of functions (`norm`,
`squash_tails`, `t3svd`); `pushforward` in `corewise_vectors.py`; then `UT3Masks` in `masks.py` and a test or two in `tests/test_ut3.py`. That explains the design better than a description could.
There is no list of design decisions here, on purpose: see "How this project fails".

What to notice while reading is that one question does most of the work: **would junk reach the answer?**

- Reversing the modes moves junk around but never mixes it with anything. So it can be done to the arrays alone, and separately to the masks.
- A norm adds up slots. Junk would be added too, so it has to see the masks.
- `squash_tails` looks like the first kind and is the second: it sums over the slots of a leg.

And one worry shapes the calls: with arrays and masks apart, it is easy to forget the masks, and the result is a wrong number with no error. That is why a function asks for
them outright, and `None` has to be written by hand.

These are ways of seeing, and they explain what was built for a T3. They are not tests that new code must pass. Many smaller things there (a name, an
argument order, what is a method) were quick, reasonable choices. If frames suggest something better, change them there too.

The files stand in a line, as on the ragged layer: the T3 at the base, what builds on it in files of its own that import from the ones before, and `uniform/__init__.py`, which only gathers the public
names so that a user writes `ut3.norm`. That keeps each file to one kind of object, and readable. Frames and tangents are `uniform/tangent_vectors.py`, and the geometries `uniform/manifold.py`.

`STATEMENT.md` has the longer version of the ideas, with reasons: good background, in the same spirit.

## How this project fails

It has failed twice, the same way each time, and `obsolete/` and `obsolete2/` are what was left. A session talks a design through, writes down the conclusions, and builds well while it remembers the
conversation. Then its context is compacted. The next session has the conclusions without the conversation, so it cannot think with them, only obey them. It applies a remark made about one
function to another where it makes no sense. The results conflict, so it asks the maintainer to settle questions that only its own rules created, and writes down the answers as more rules.
In the end nothing satisfies them all.

If you notice yourself doing one of these, stop and step back to the idea at the top:

- **Writing "by your decision X, we should do Y".** Say why Y is right for this function, from the mathematics or from what a user would write. If you cannot, X does not matter here.
- **Asking a third question with no new code between.** Write one function the simplest way, run it, and show it. A working example gets a better answer than any question, and often there is no question left.
- **Asking about a corner case or a clash between two rules.** Take the simplest thing, mention it in a line, go on. Almost everything here is cheap to change.
- **Adding a conclusion to this page.** Put the reason in the docstring or the commit, where the code is. This page holds the idea, the state, and practical notes.

## Where it stands (2026-12-27, branch `uniform-masks`)

- **The backend is done**: the functions of `backend/algebra` and `backend/sampling` take arrays and masks as separate arguments. When you write a new one, write it like its neighbours.
- **The uniform T3 is done**: `uniform/`, with the vectors and covectors of its core space. The old bundled `UniformTuckerTensorTrain` still exists beside it, and everything else in the library still uses it.
- **Frames, points, tangent vectors and covectors are done**: `uniform/tangent_vectors.py`, and sampling them in `uniform/tangent_sampling.py`. The old bundled classes of `uniform_tangent_vectors.py` still exist beside them, and everything else
  uses those. Not there yet: the augmented frames (`augmented`, `align_augmented`), which belong with fitting, and saving to a file.
- **`safety.check_numerical_properties` finds masks that are another argument**, by the names in the signature. So a function states what it needs of the numbers beside its argument, and checks it in one line.
- **The geometries are done**: `uniform/manifold.py`, with `MANIFOLD`, `COREWISE` and `shared(...)`. `tests/test_ut3_manifold.py` has a trust-region Newton-CG and gradient descent, each written once and run on all four; a good place to see how it
  all is used. The flagship optimizer is the manifold trust-region Newton-CG, so what serves its inner loop matters most: many products and inner products at one frame, through one set of masks.
- **The new package was compared with the old modules** (`audit_2026-12-27/README.md`), and its types, checks and docstrings were put right. It had been written beside the old modules and not made from them, so what nobody thought to carry over was lost
  without anyone deciding it. That is the thing to avoid from here on: **start from the old function**, its signature, checks, docstring and tests, and let each departure from it have a reason.

## The state of the work (2026-12-28)

**Since then (2026-12-30).** The tests are written, their findings were gone through with the maintainer one by one, and the repairs are built: `tests/report_2026-12-30.html` says what was decided and what changed, and `tests/findings.md` has every row with its present state. `tests/status.html` is the state before the repairs. The tests of the uniform layer also cover each stack and the jet block empty and nonempty, checked by a survey by reading and held by a census in CI (`docs/contributor/test_guidelines.md`, "Stacks", "Jets"). The report's open questions are answered and built too (its table says how): among them, every join refuses pieces stored at different padded widths, with `widened` for every kind of piece, and the type language states a property of a return on condition of another. Of the table below, what is left, in the order agreed on 2026-12-30: the ledger of what the older tests hold (by reading, test by test); the conversion of the examples and how-do-I pages that run the old classes, which has to come before the removal since CI runs them; the removal of the old code, with the maintainer's yes (the edge weights stay in `experimental/`; only their branch for the old bundled classes goes); the rewrite of the docs pages on the uniform layer, which belongs to this arc, with a new page on cutting and joining (`docs/segments.md`); then every open finding gets an end, release notes are written, the unit is archived and the branch is merged into `graded-messages`, not into `main`.

The new package does what the old uniform classes do, but for the names that the maintainer agreed to drop. Fitting is built on it (`report_2026-12-27.html`), and the names are decided (`names_to_decide_2026-12-28.html`; what was
kept is built, `tests/test_ut3_kept_names.py`, `tests/test_saving.py`). `t3toolbox/uniform/` imports nothing from the old uniform modules any more. What is left, in the order agreed with the maintainer:

| # | What | Needs the maintainer |
|---|---|---|
| done | **The uniform edge weights**: the functions of `experimental/weights.py` take a T3 or a tangent of `t3toolbox.uniform` with `masks=` beside it, and the old classes still. The weights keep their masks; taking those apart is a unit of its own, `dev/units/uniform_weights/` | |
| **now** | **Tests**, written anew family by family, by agents: a writer, one checker who plants faults before seeing the tests and reads them cold, one revision. Not the adapter, and not a port of the old files. `tests/status.html` beside this page says which of the 46 families are done and lists every issue found, sorted by kind; `tests/` also has a page for each round and the findings in full; `tests_trial_2026-12-28.html` is the trial. All 46 families are in `tests/uniform/` (2026-12-29, after round 11); the report of the run is `tests/report_2026-12-29.html` | his answers to the questions on that report, and the order of what comes next: the repairs, the ledger, the removal of the old modules |
| then | **Remove the old code**: `uniform_tucker_tensor_train.py`, `uniform_tangent_vectors.py`, the uniform halves of `manifold.py` and `corewise_vectors.py`, the branches for the old classes in `fitting.py` and `optimizers.py`, `UniformManifoldGeometryOps` and `UniformCorewiseGeometryOps`, and the old half of `experimental/weights.py` (`_apart`, `_coordinate_masks`; `masks` is then required, as in the package). `t3toolbox/__init__.py` loads `t3toolbox.uniform` first only because of them | a yes, when the tests are good |
| last | **Examples and docs** (56 and 49 files name an old class; the main text on the uniform layer needs rewriting), and **what `import t3toolbox` offers directly** for the uniform layer | the main pages, the names |

Outside the arc: T3Polynomial builds a `UniformTuckerTensorTrain` for its fits, and will need a small change. A schedule for the padding, big jumps early and small ones later, waits for tests on GPUs. U27, on what it means for two objects to be equal (`dev/units/equality/`).

**Where to start next time (2026-12-28, evening).** The tests. Read `tests_trial_2026-12-28.html`, then `docs/contributor/test_guidelines.md` and one file of `tests/uniform/`. What a test is checked
against is the mathematics: a definition on dense tensors, a property, or a bound, with inputs from `tests/_uniform_reference.py`. The uniform layer is no longer required to equal the ragged one on the real
entries; `CLAUDE.md`, `docs/contributor/testing_strategy.md` and the package docstring still say so, and their new wording is the maintainer's to agree. Next: draft the list of families (the package and the
uniform backend, about fifty), show it, and run the first batch, the T3 module. `tests/findings.md` has what the first families turned up in the library, three wrong numbers among it, to be repaired
after the tests. The older test files stay until the old modules go; the writers read them as a checklist, and their reports say what they left out and why.

The last full run was CI's, on `7b4894c05`: passed. After it, on 2026-12-28 and not pushed when this was written: an open leg of `ut3.to_dense` and `ut3.tangent_to_dense` is an axis over its real slots, and a stack with one is refused
(`f7350c1cc`, `d9e88128e`); `map_over_stack` for both layers (`bf135a171`); the page, the reference module, the fault script and the three families of tests. Each was run with the tests it touches, the guards that scan the source, and CI's signature mode on the new files.

**Practical, learnt the hard way.** CI runs the suite in a mode that compares signatures with values, and with jax's disk cache off: run it so before a push that matters, `T3TOOLBOX_TYPE_TEST_MODE=<empty folder> pytest tests -n 4`, then `python tools/signature_comments.py check-findings <folder>`
(38 minutes; on a copy of the tree). A push cancels the CI run before it, except one that only touches `dev/`.

**How it works.** The loops are generic over the geometry, so there are no copies for the new package. A host mask is a constant of a compiled program and a jax mask is data: `partition_static` in `backend/base/common.py` decides by that alone, and
`use_jit=True` moves a start with its masks to jax. The old geometries hold the masks in the key of the program, the new ones do not. What depends on the ranks and cannot be traced is worked out on the host first and handed in as arrays whose shapes are the widths: the
frame at the zero tensor, the random completion of a frame, the structure of an alignment step (`_step_structure`).

**To know when changing it.** On jax an operation outside a program is compiled for each new shape, so a stray one whose shape is a rank compiles at every level; the tests that count programs catch it. `jax_log_compiles` names it.

**Open.** The settings of the driver (passes, widths) need large problems on GPUs. The fitting functions take a ragged T3 or a pair with masks, and the matcher cannot choose between two tuples (a pair alone it reads in full), so the signatures of `fitting.py` and `optimizers.py`, frontend and backend, name the arrays where the pair is meant. The maintainer is content with that for now.

## The plan

1. **The smaller questions**: settled (`audit_2026-12-27/README.md`). Item 3 comes next.
2. **What to move and what to drop.** In progress with the maintainer: `names_to_decide_2026-12-28.html` has the 37 names and one option still without a counterpart, in six groups. `audit_2026-12-27/old_against_new.md`, part 1, has every old name. Nothing is dropped, neither a function nor an option nor a test, without the maintainer's yes to that item. For each, it helps to say what it does, who uses it,
   and what you would do.
3. **The rest of the implementation**: the augmented frames, fitting, the optimizers, the weights. The flagship is the manifold trust-region Newton-CG. This is where masks held apart should pay: one compiled program for every rank pattern. That needs masks that jax can trace, which today
   it cannot: they can be closed over or be static arguments. So this part is less mechanical than what came before; begin with an example of a fit whose ranks grow, as a user would write it.
   Part of this arc is a **driver for rank continuation in `t3toolbox/experimental/`**: fit, propose larger ranks from the edges' condition numbers, warm start, fit again, all with one compiled program as long as the ranks fit the padded widths. It stays experimental until it has been used
   enough to know when to raise the widths and by how much; then it moves into the library. What there is to start from:
   - the proposal, `ranks.compute_continuation_ranks` and `TuckerTensorTrain.continuation_ranks`; both ragged, by design until now. It reads a rank from the length of a spectrum, so spectra padded to a width give wrong ranks: a uniform one has to take them with the masks;
   - the loop: `examples/fit_varied_rank_tensor_newton_cg.py` (written out), `docs/rank_continuation.md` ("On the uniform layer": through ragged between levels), and `fit_rank_continuation_adaptive` in T3Polynomial, a downstream project that uses the recipe a lot: what it needs (selection by validation, options for each level, `padded_from=`,
     sharing) is a good test of the driver;
   - the start of each level: the old frame augmented by a Haar-random basis, then some number of alignment passes, or passes to a tolerance, that turn the new directions towards the gradient. Zero passes mean the Haar frame as it is. That is what `augmented_start` does
     (`max_passes=0`, `tol`). How many passes, and what tolerance, is one of the things to find out with the driver: on the Darcy ladders every alignment stopped on the cap of 10 passes and never on `tol=0.05`, and 4 passes gave no gain where 10 did (`docs/aligned_augmented_frame.md`). Its loop is compiled
     with the masks in the key, so it has to be converted too, or every level compiles again. The trial in `traced_masks_trial/` padded with zeros and used neither;
   - the reference `|g0|` of the stop and of CG's tolerance, at every level anew: the gradient norm at the zero tensor of that level's ranks, on a Haar-random frame, as `newton_cg` does by default (`g0_reference='zero'`). Not the warm start's, which is small already, and not that of a lower rank, since what a frame captures
     grows with the ranks (20-fold from rank 1 to 23 on the Darcy ladder). An option: the same after alignment passes, the "cone" reference, which is much larger, so it needs a tolerance of its own. Zeros completed by whatever the SVD gives are often a decent frame, but a biased one; Haar is the unbiased pick. The frame is drawn on the
     host for each level and passed to the compiled program as data. (`traced_masks_trial/` kept the reference of rank 1: only its compile counts mean something.)
   - when to raise the widths: `dev/archive/performance_2026-12-25/IDEA_traced_masks_for_part2.md`, an analysis not yet measured: steps that shrink as the ranks grow, chosen so that the time wasted on padding is about the time spent compiling. The maintainer's idea: big jumps early, while compiling dominates, small ones later, when the operations do, adapted to measured times. For a later arc; until then steps of 8 (`width_step`).
   - wide boundary legs: the proposal keeps them, and does not compare the other edges with them.
4. **The tests**, once the new code is all there. Today's tests of the new package are weak where nobody looked: of 24 faults planted where a gap was expected they saw one, and the old tests saw all that they were tried on. So until then "the tests pass" says less than it sounds:
   check new work against the old code and against dense tensors. `audit_2026-12-27/tests.md` has the gaps and a proposal, an adapter that runs the old test files on the new code; look at it critically before relying on it, since a fault in it can hide one in the code.
5. **Remove the old modules**, when all of this is good; the docs pages, which describe the old classes, with it.

The way that has worked: take one operation, write how a user would call it, talk about it with the maintainer, go to the next; after a few, the pattern is plain. Draft and run code early. Where the maintainer asks for thinking and not for building, do not build.

## Practical

- The wider check: `tools/run_gate.sh --detach -n 4 -l DIR affected docs-check`, then `wait`; about 45 minutes. The working tree must not change while it runs: to go on
  meanwhile, work in a copy (`rsync` without `.git`) and bring the files over afterwards. CI runs everything on a push, in about an hour, and a new push cancels the run before it.
- What the wider check does not choose, to run by hand: `tests/test_what_functions_ask.py` (run as a script it rewrites its list), `test_comment_checks.py` (`python tools/signature_comments.py write-check-findings`, then give the new entries
  a reason), `test_signature_comment_ratchet.py`, `test_ragged_twins.py`, `test_howdoi.py`, `tools/check_signature_columns.py`.
- Whether the signatures are true: `T3TOOLBOX_TYPE_TEST_MODE=<empty folder> pytest <files>`, then `python tools/signature_comments.py check-findings <folder>`.
- Before changing a helper, look for its callers in the whole library, private ones too: `safety._require_tied` is called by `fitting.py`, and a change to it broke fits that the tests chosen by hand did not run. For a change in `safety.py`, `type_patterns.py` or `backend/`, run
  `tests/test_fitting.py` and `tests/test_oracle_sweep.py` (8 minutes) as well, or the wider check.
- The package is imported as `ut3`: `import t3toolbox.uniform as ut3`. Its tests are `tests/test_ut3.py` and `tests/test_ut3_manifold.py`. `UT3Masks` and `UT3FrameMasks` are in `uniform/masks.py`, `PackedVectors` in `uniform/packed_vectors.py`; the old modules import them from there.
- `scripts/`: `rep.py` replaces exact strings and counts them, `gen.py` writes signature tables with straight columns, `codemod.py` rewrites calls by parsing the code.
- `tests/_masking_caller.py` and `tests/_frames_as_data.py` help tests that hold a frame as one tuple.
- `obsolete/`, `obsolete2/`: good derivations and measurements, for looking up one thing. They do not say what to do.
