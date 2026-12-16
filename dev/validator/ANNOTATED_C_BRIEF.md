# Step C: the files finished in B2 to B4c, in the annotated form

_2026-12-16, by the orchestrator, for the implementer of each part. The models are `t3toolbox/tucker_tensor_train.py` and
`t3toolbox/backend/algebra/tv_operations.py`; the rules are the last three sections of `ANNOTATED_DESIGN.md`; how the maintainer wants
a signature laid out is in `workshop_2026-12-14/OUTCOMES.md`, "His first look at `tucker_tensor_train.py`", with his example._

| Part | Files (calls of `match_types`, comments with a shape) |
|---|---|
| **C1** | in `backend/algebra/`: `tt_operations` (7, 40), `tt_orthogonalization` (2, 4), `t3_constructors` (3, 16), `t3_conversions` (6, 21), `t3_operations` (14, 40), `t3_orthogonalization` (12, 35), `t3_linalg` (16, 69), `t3_svd` (6, 40), `stacking` (0, 2), `ranks` (8, 52) |
| **C2** | `backend/base/`: `linalg` (14, 59), `common` (1, 28), `corewise` (0, 3); `backend/algebra/`: `fv_operations` (23, 121), `fv_conversions` (3, 9), `sharing` (13, 55), `padded_frames` (5, 82) |

## What is done to a file

- **The whole file**, private functions included: every type comment moves into its annotation, types never stated are stated where
  the code says what they are (`annotated_missing.py FILE`), and no shape comment is left beside an annotation that says it. Words
  stay as trailing comments. Bare names from `typing`, no `typ.`. No `from __future__ import annotations`.
- `match_types(f, locals())` first in the body. An argument converted before its call today is converted after it, if the parser
  takes it as it comes; otherwise the call stays late and is listed in `WITHOUT` (`tests/test_comment_checks.py`) with the reason.
- **"Ragged or uniform"**: the Python type is the TypeVar `RaggedOrUniform` (a tuple of arrays, or one array), in place of a `Union` of
  two containers: `Annotated[RaggedOrUniform, Spec(len='d', elm_shape='...')]`, each part of an object the same. It stands where today's
  comment says `ragged or uniform` or the pattern is a `*_RAGGED_OR_UNIFORM`. The parser takes a list as it takes a tuple.
- A pattern is spelled out, also a frame's, four lines each time (the maintainer's ruling). Named patterns in `algebra_types.py` stay
  for explicit calls.
- `who=` is passed on where a function has it. Values that are not parameters go beside `locals()`, by name.

## What holds it

- **Each pattern read from an annotation is the same object as the one the old call used**, or the report says why not.
- **No behaviour changes.** Old against new on many calls, from a copy of the old modules in the scratchpad: bitwise equal, same type
  of exception. An input that flips is reported; a refusal that comes from stating a type for the first time is judged by the four
  classes of `STATUS.md` / `PLAN.md` (the mathematics has it: accept; a looser container: accept; no meaning found: leave it accepted
  and report; the meaning excludes it: refuse and report).
- **Annotations get stronger, never weaker**: the number of parts of a tuple, the tuple type of a result.
- The **space** in a comment is kept (the law tests read it).
- The doctests of the files, the tests nearest to them, `tests/test_comment_checks.py`, `test_signature_comment_ratchet.py`,
  `test_type_patterns*.py`, `test_laws_from_comments.py`, `test_import_graph.py`, `tools/check_signature_columns.py`, `docs-check`. The orchestrator
  runs the whole suite under test mode afterwards.

## The script

C1 writes it, C2 and the later stages use it: `dev/validator/annotate_files.py`. It does the mechanical part (reads a comment through
`tests/_signature_comments.py`, writes the annotation, lays the signature out, rewrites the call) and leaves what it does not
understand marked for a person. It need not be perfect or general: what it gets wrong is corrected by hand, and the diff is read
signature by signature. If writing it costs more than converting by hand, convert by hand and say so.

## Working

Every check in the foreground, each under ten minutes; no background tasks, and never a loop that waits with `pgrep -f` (it finds
itself and does not end; agents were stuck on it for hours). One heavy run at a time. No commits. Scratch files in the scratchpad.
