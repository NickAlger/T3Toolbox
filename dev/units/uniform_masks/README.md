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

**First:** the CI failures and the uncommitted piece listed in `dev/HANDOFF.md`, "In progress".

Done: every `ut3_*` function but the few below; the T3 of a tangent and the retraction; every function that *reads* a frame.
`git log` has one readable commit for each. `dev/HANDOFF.md` says what was in flight when this was written.

**Next, the second half of the frames piece: the functions that make a frame or a uniform T3.** Their returns change, so the callers are changed more by hand.

| Function | Takes | Returns |
|---|---|---|
| `ut3_orthogonal_representations` | `cores, shape, masks` | `frame, frame_masks, centers` |
| `ut3_corewise_frame`, `ufv_frame_reverse`, `ufv_squash_tails`, `ufv_segment`, `ufv_concatenate`, and `utv_squash_tails`, `utv_segment`, `utv_concatenate`, `utv_stack_frame_stack`, `utv_unstack_frame_stack` | what each uses | what each makes; where the masks need no arrays and the arrays no masks, two functions, as with `ut3_reverse` and `ut3_reverse_masks` |
| `t3frame_to_ut3frame`, `t3tangent_to_ut3tangent`, `ufv_empty_frame`, `ufv_zero_point_frame`, `ufv_save`, `ufv_load` | | |
| the augmented frames (`uniform_augmented_frames.py`), with the `project` callback of the aligned loop | | |
| `t3_to_ut3`, `ut3_zeros`, `ut3_ones`, `ut3_corewise_randn`, `ut3_load` | as now | `cores, shape, masks` |
| `ut3_corewise_from_t3`, `ut3_save` | `cores, shape, masks`, and the directions | |

The how-do-I examples and their pages get their final form in the same pass.

**Then,** in this order: the frontend split, showing the maintainer a few functions of `UniformTuckerTensorTrain` before converting the rest (principle 4; the
first thing he will *see*); masks that may be traced by jax, one function at a time, and out of the optimizers' compilation keys; the docs that still
describe bundled masks. `uniform_minimal` and the optimization layer (`frame_data` of six parts in `geometry.py`, `fitting.py`) go with the optimizers.
Rank continuation is another job.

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
