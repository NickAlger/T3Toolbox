# Stage B7: optimization states and parses its types

_2026-12-19, by the orchestrator. Read first: `CLAUDE.md` ("Types in signatures"; the row on `optimization` in "Where code lives": an optimizer
knows nothing of what is fitted, it speaks to a geometry and an oracle, frozen classes whose parameters are fields;
`docs/contributor/parameters_not_closures.md`, `precompute_and_caching.md`, `scan_body_principles.md`); `docs/fitting_and_optimization.md`;
`docs/contributor/signature_style.md`, `docs/type_patterns.md`; then in `dev/validator/`: `PLAN.md` sections 7 and 10, `ANNOTATED_C_BRIEF.md`
("What is done to a file", "What holds it", "Working"), `RETURNS_BRIEF.md`, `OVERLOADS_BRIEF.md`, the four classes of inputs in `B3_BRIEF.md` rule
1, `B6_BRIEF.md` ("Settled by the maintainer"). Models: `backend/sampling/packing.py`, `jets.py`, `probing.py`; `uniform_tucker_tensor_train.py`;
`manifold.py` (methods serving both layers)._

## Goal

`t3toolbox/backend/optimization/` (`geometry.py`, `fitting.py`, `uniform_fitting.py`, `regularization.py`, `optimizers.py`,
`optimizer_display.py`) and the frontends `t3toolbox/fitting.py`, `t3toolbox/optimizers.py` state their types in annotations, and every
function and method with implicit type constraints opens with a parse. The numbers do not change (rounding aside, if a cleaner way changes one:
report its size).

## What this stage does not settle

**Arguments known only by what they can do stay as they are** (`PLAN.md` section 10): a geometry, an oracle, a regularizer, a batch passed as
`typ.Any` and used through its methods. Settling what such an object must provide is a session with the maintainer
(`dev/OPEN_QUESTION_extension_surface.md`). So: where a parameter is one of the library's own classes and is annotated so, it is read as its class;
where it is `Any` by design, it stays `Any`, with words. Do not invent protocols or new classes. List the `Any`s that remain, by kind.

## Parts, one implementer each, each committed before the next

| Part | Files |
|---|---|
| **B7a** | `backend/optimization/geometry.py`, `regularization.py`, `fitting.py`, `uniform_fitting.py`; the frontend `t3toolbox/fitting.py` |
| **B7b** | `backend/optimization/optimizers.py`, `optimizer_display.py`; the frontend `t3toolbox/optimizers.py` |

## Known in these files

- The frozen classes (`LeastSquaresBatch`, the oracles, the backend geometries with their held masks and precomputed data) are compilation
  keys under `jit`: stating a type on a field must not change equality, hashing, or what is a pytree leaf. A `validate` through the parser runs
  when jax rebuilds an object from a pytree too: it must not read a traced value, and its cost shows in a hot loop (about 15 microseconds for a
  uniform object). Measure a fit step, eager and jitted, both layers, and the first-call compile, before and after.
- `t3toolbox/fitting.py`: the ratchet counts 22 unreadable comments, since `LeastSquaresBatch`'s fields and signatures name `ut3.PackedVectors` in a
  `Union` beside unannotated types; converting the file brings it down. `check_given_base_point` is one of the user's checking tools: its
  messages need the most care.
- `t3toolbox/optimizers.py`: the alias `Point = Union[TuckerTensorTrain, UniformTuckerTensorTrain]` reads as "the letters of `x0`", which is false of
  a result with other ranks (`x_opt` of `adam`, `gradient_descent`, `newton_cg`; `x_old`, `padded_from`): five keys on test mode's list. Write the
  union out where it stands (no alias), with ranks of their own where they differ. `_Setup` (private) has a field of that alias and reads as a class
  with stated fields, unreadably: state it properly or keep it out of the parser's sight.
- `backend/optimization/geometry.py` still calls `common.require_concrete_masks` and annotates frames as bare tuples; the backend functions it
  calls parse, and masks must be numpy boolean arrays. Lift factors have `d` bond factors on both layers; the tied check is
  `utv_operations._tied_lift_groups`.
- `backend/optimization/fitting.py` uses private helpers of the sampling layer that B6 kept for it: `packing._check_against_z`, `_given`, `_form`,
  `_is_member`, `jets._require_ragged`, `_require_sample_members`, `_require_same_count`, `_read_block_weight`, `_metric`, `_flipped_held`. Where a
  parse now says what one of them checks, the call goes; remove a helper when nothing calls it.
- The fitting weights are settled (a block weight, exact; a full weight with `~W` and `~C`, the mode-space axis exact): `backend/sampling/sampling_types.py`
  and `docs/fitting_and_optimization.md` section 4.6 state them. Fitting works at boundary size 1 for now: a limitation, said as one.
- Every method of the frontend geometries parses on both layers; a uniform corewise vector may carry masks at `C` or at more of the stack
  (`manifold.py` writes such an operand out).
- The engine (`backend/sampling/sampling_variables.py`, `sampling_steps.py`) is stage B8: the oracles call it directly; leave it.
- A function replaced by a mock in a test needs a plain function under `functools.wraps` once it parses.

## Scratch

`/media/nick/Expansion/t3toolbox_work/<part>`: scratch files and copies only; that drive keeps no Unix permissions, so never a git worktree or a
commit there. Harnesses of earlier parts (record calls while tests run; replay old against new) are in `b6a`, `b6b` beside it.
