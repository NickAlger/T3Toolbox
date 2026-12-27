# U25. The uniform layer: masks unbundled from supercores

**The whole idea.** Today a uniform T3 bundles its arrays with its masks. We are taking them apart: supercores hold the tensor's data, masks say which
rank slots are in use, and the caller holds the masks and passes them to the functions that need them. Move arguments around in signatures, split a few
classes, turn some methods into functions. It is mostly mechanical. If it starts to feel like a web of constraints, something has gone wrong: go
back to this paragraph, and ask the maintainer.

Two earlier attempts drowned in plans, step pages and hypothetical edge cases. Their pages are in `obsolete/` and `obsolete2/`. There is good material in them (derivations,
measurements, prototypes, the reasons behind a choice), for looking up one question when it comes up. They do not say what to do, and many of their decisions were reversed. What counts: the project's `CLAUDE.md`, the seven principles (`STATEMENT.md`), this page, and the maintainer.
Where they and the code disagree, look at the code and at the mathematics, and say so.

## How we work

In conversation with the maintainer, directly: no agents, no step pages, no orchestration. One piece at a time, each with its tests, committed when the
wider check passes. A design question goes to him with a recommendation. An argument with the mathematics in it settles more than a rule does.

## The form of a backend function

- One argument for one mathematical object: `cores = (tucker, tt)`, a frame `(D, U, L, R)`, coordinates `(V, H)`, `shape`, masks as one tuple.
- Order: arrays, then `shape`, then masks, then options.
- It takes only what it uses and returns only what it makes. Shape and masks included. A mask that is used stays, without asking whether the function
  could do without it; an unused one goes.

```python
cores = ut3_apply_masks(cores, shape, masks)
ut3_inner(x, y, shape)                                       # ut3_scale(x, s), ut3_direct_sum(x, y): no shape, they do not read it
y, y_masks, ss_tucker, ss_tt = ut3svd(cores, shape, masks, max_tt_ranks=3)
utv_project_ut3_onto_tangent_space(frame, x, shape, frame_masks, x_masks)
```

- A signature says what is orthogonal on which masks: a property is about the slots that `real=` names (`docs/type_patterns.md`).
- Legs: a point is attached to its environment `a`, `b` directly, a tangent's chain by `(I, 0)` and `(0, I)` (`docs/howdoi/closing_tangents.md`).

## Where it stands (2026-12-27, branch `uniform-masks`)

Done: the backend. `CHANGELOG.md` has the tables of the new forms, `git log` a readable commit for each piece.

- A function returns a shape only where it finds it out (`t3_to_ut3`, `t3frame_to_ut3frame`, the loaders), and masks only where it makes them.
- On signatures: what is about ranks stands on the masks (`squashed`, `prefix masks`, `minimal ranks(N[i])`, the last naming the mode sizes); what is about the numbers
  (orthogonality, `tied`, `gauged`) on the arrays. A property states the design's intent, a limitation where the implementation falls short of it.

**Next,** in this order: the frontend split, showing the maintainer a few functions of `UniformTuckerTensorTrain` before converting the rest (principle 4; the
first thing he will *see*); masks that may be traced by jax, one function at a time, and out of the optimizers' compilation keys; the docs that still
describe bundled masks. `uniform_minimal` and the optimization layer (`frame_data` of six parts in `geometry.py`, `fitting.py`) go with the optimizers.
Rank continuation is another job.

## The frontend, as agreed with the maintainer so far (2026-12-27)

- **Classes.** `UT3Supercores` (two supercores and the shape) and `UT3Masks`; `UT3FrameSupercores` and `UT3FrameMasks`. The suffix means "needs masks before it is a tensor", and goes on the others too (a lean):
  `UT3BasePointSupercores`, `UT3TangentSupercores`, `UT3CotangentSupercores`, read through the frame's masks, and the two corewise ones, read through the point's.
- **Where a method of the bundled class goes.** Can it be done to the arrays alone, the matching thing to the masks, and the two still belong together? Then it is a method of both, of one name
  (`reverse`, `segment`, `concatenate`, `direct_sum`, `stack`, `unstack`, `widened`, `narrowed`); of the supercores alone if the masks do not change (`2.5 * x`, `-x`). It is a function if junk would reach the result
  (`inner`, `norm`, `allclose`, `to_dense`, `squash_tails`, `t3svd`, the orthogonalizations, sampling), or if one half has to be told something about the other (`pushforward`, `minimal_ranks`, `has_minimal_ranks`, `oversampled_ranks`).
  What reads only the masks is on the masks (`tucker_ranks`, `tt_ranks`). In doubt, a function. Whether real slots fit is for the masks' method to refuse, as in `concatenate` and `narrowed`.
- **The masks of a function are a required argument,** after all the objects: `ut3.inner(x, y, x_masks, y_masks)`. `None`, every slot in use, has to be written out: left out by accident, the
  answer would be wrong without an error. A function that makes a new object returns it and its masks, `ut3.t3svd(x, masks, ...) -> x, masks, ss_tucker, ss_tt`.
- **Namespaces.** A function of one layer is never at the top level, which has the classes and what serves both layers. `from t3toolbox import t3, ut3`: small modules that gather the public functions of a layer, with
  plain names, `ut3.inner`, `t3.orthogonal_representations`, `ut3.orthogonal_representations`. The ragged half of this is a commit of its own.
- **Built:** `t3toolbox/ut3.py`, with `tests/test_ut3.py`: the uniform T3, whole, and the vectors and covectors of its core space. `UniformTuckerTensorTrain` stays beside it until its callers have moved:
  the corewise vectors' files, the tangent layer, the geometries, fitting, the optimizers, the examples and tests. Then the top level gets `ut3`.
- **The masks come after every array:** `ut3.apply_corewise_hessian(x, ww, c, v, masks, ...)`. A vector at a point is read through the point's masks, so there is one set.
- **Open:** where the functions of frames and tangents live (`to_dense`, `norm` are names of both); how the geometries, which serve both layers, take masks; how safe mode checks orthogonality when arrays and masks come apart.

## Practical

- `scripts/codemod.py` rewrites calls by parsing the code, not by text patterns; it converted about 250 of the last piece's calls and listed 22 it could not. Its tables are for
  that piece: adapt them. `scripts/rep.py` replaces exact strings and reports any that does not occur exactly as often as expected.
- The wider check: `tools/run_gate.sh --detach -n 4 -l DIR affected docs-check`, then `wait`; about half an hour. **The working tree must not change while it runs**: to go on
  meanwhile, work in a copy (`rsync` without `.git`) and bring the files over afterwards.
- Before it, by hand, what it cannot choose: `tests/test_what_functions_ask.py` (run as a script it rewrites its list), `test_comment_checks.py`
  (`python tools/signature_comments.py write-check-findings`), `test_signature_comment_ratchet.py`, `test_ragged_twins.py`, `test_howdoi.py`, `tools/check_signature_columns.py`.
- Test mode, which only CI runs otherwise: `T3TOOLBOX_TYPE_TEST_MODE=<empty folder> pytest ...`, then `python tools/signature_comments.py check-findings <folder>`.
- `tests/_masking_caller.py` has the helpers of a caller with masks.
- A push cancels the CI run in progress, which takes an hour.
