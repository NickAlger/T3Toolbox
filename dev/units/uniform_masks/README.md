# U25. The uniform layer: masks apart from supercores

## The idea

A uniform T3 is stored in padded arrays, the supercores. Masks say which rank slots of the padding are in use; the other slots hold junk. The library used to keep
the two in one object. We are taking them apart: the arrays are one object, the masks another, and the caller holds both.

Why bother: during a fit the ranks change and the array sizes need not. If the masks are ordinary data beside the arrays, one compiled program serves every
rank pattern, and a derivative is a derivative of the arrays alone.

That is the whole project. It is a rearrangement of a working library, and nearly all of it is mechanical.

## Start from the code

**`t3toolbox/uniform/` is the uniform T3 done this way, and we like how it came out.** Read the opening example in `__init__.py`; in `tucker_tensor_train.py` the class `UT3Supercores` and a handful of functions (`norm`,
`squash_tails`, `t3svd`); `pushforward` in `corewise_vectors.py`; then `UT3Masks` in `uniform_tucker_tensor_train.py` and a test or two in `tests/test_ut3.py`. That explains the design better than a description could.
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
- **The new package was compared with the old modules** (`audit_2026-12-27/README.md`): its types, checks and docstrings were put right. Two things are open, and come before the old modules can go: which functions to move and which to
  drop, each with the maintainer's yes, and the tests, which today protect the new code much less than the old. The old modules stay until then.
- **After that: fitting and the optimizers**, with the augmented frames, which only they use; then moving the callers and removing the old classes; letting jax trace the masks; the docs pages, which describe the old classes. The way that worked so far: take one
  operation, write how a user would call it, talk about it with the maintainer, go to the next; after a few, the pattern is plain. Draft and run code early.

## Practical

- The wider check: `tools/run_gate.sh --detach -n 4 -l DIR affected docs-check`, then `wait`; about 45 minutes. The working tree must not change while it runs: to go on
  meanwhile, work in a copy (`rsync` without `.git`) and bring the files over afterwards. CI runs everything on a push, in about an hour, and a new push cancels the run before it.
- What the wider check does not choose, to run by hand: `tests/test_what_functions_ask.py` (run as a script it rewrites its list), `test_comment_checks.py` (`python tools/signature_comments.py write-check-findings`, then give the new entries
  a reason), `test_signature_comment_ratchet.py`, `test_ragged_twins.py`, `test_howdoi.py`, `tools/check_signature_columns.py`.
- Whether the signatures are true: `T3TOOLBOX_TYPE_TEST_MODE=<empty folder> pytest <files>`, then `python tools/signature_comments.py check-findings <folder>`.
- `scripts/`: `rep.py` replaces exact strings and counts them, `gen.py` writes signature tables with straight columns, `codemod.py` rewrites calls by parsing the code.
- `tests/_masking_caller.py` and `tests/_frames_as_data.py` help tests that hold a frame as one tuple.
- `obsolete/`, `obsolete2/`: good derivations and measurements, for looking up one thing. They do not say what to do.
