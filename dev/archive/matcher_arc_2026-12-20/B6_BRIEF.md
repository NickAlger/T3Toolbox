# Stage B6: sampling states and parses its types

_2026-12-18, by the orchestrator. Read first: `CLAUDE.md` ("Types in signatures", "Batch axes", the row on sampling in "Where code lives");
`docs/batching_and_stacking.md`; `docs/contributor/signature_style.md`; `docs/type_patterns.md`; then, in `dev/validator/`: `PLAN.md` sections 3.7,
7 and 12 (jets, the plan of Part B, findings), `ANNOTATED_C_BRIEF.md` ("What is done to a file", "What holds it", "Working"), `RETURNS_BRIEF.md`,
`OVERLOADS_BRIEF.md`, the four classes of inputs in `B3_BRIEF.md` rule 1, `weights_survey_2026-12-15.md`, and in
`workshop_2026-12-14/OUTCOMES.md` "The weights for fitting, settled for this arc" and "Check-in 2". Models: `t3toolbox/tucker_tensor_train.py`,
`uniform_tucker_tensor_train.py`, `tangent_vectors.py`, `backend/algebra/t3_linalg.py`, `ut3_linalg.py`._

## Goal

Everything of the sampling layer but the engine's own two files states its types in annotations and opens with a parse. This is where most of the
hand-written checking of the library is (`packing.py` is two thirds checks): the parse replaces what it states, and what it does not state stays a
line. The numbers do not change (rounding aside, if a cleaner way changes one: report its size).

`sampling_variables.py` and `sampling_steps.py` are the engine: stage B8. Leave them, comments included.

## Parts, one implementer each, each committed before the next

| Part | Files |
|---|---|
| **B6a** | `backend/sampling/packing.py`, `jets.py`, `data_preparation.py`, `sampling_types.py`; the class `PackedVectors` in `uniform_tucker_tensor_train.py` |
| **B6b** | the typed entries `backend/sampling/probing.py`, `apply.py`, `entries.py`, `ut3_sampling.py`, `utv_sampling.py`; the sampling methods of the frontend classes, both layers (`probe*`, `apply*`, `entries*` on T3s, frames, tangents; they state their types already and do not parse); the two examples below |
| **B6c** | `backend/reference/sampling_definitions.py`: its comments into annotations, no calls (it is the dense reference: it shares no code with what it tests, the parser included); the docs below |

## Settled by the maintainer

- **The fitting weights** (OUTCOMES, "The weights for fitting, settled for this arc"): a full weight has `~W` and `~C`, its mode-space axis exact, as
  `sampling_types.py` has it; one pattern of 1s across the `d` arrays of a probe full weight stays a limitation of packing, stated as one, outside the
  type. Weights are not redesigned here.
- **The two examples** `examples/fit_hilbert_from_apply_derivatives.py` and its `_flat` twin use a residual as an element of `Y` with no data metric:
  "Yes, change them." Pass the residual through the data metric, as the doctests do (`checkin2_2026-12-15.html` says where).
- **An entries measurement and its dual are both written `ℝ`**, which says "does not move", while the input law moves them in opposite ways: by his
  principle that the space is one across kinds they are `Y*` and `Y` (`checkin2_2026-12-15.html`; `tests/test_laws_from_comments.py`, `SUPPLIED`, loses the
  rows that then are written).
- **The tools that help a user with our conventions** (`check_vectors`, `check_index`, `check_*_data`, `check_*_full_weight`, `check_mode_scales`,
  `form_of`, `partition_static`, `rebuild_static`) are public, need the most care in their messages, and are named on no user page today: B6c names them
  where a user meets the convention.
- Masks are numpy arrays, outside `jit` too. Uniform objects are spelled out in the backend. Bitwise equality with earlier results is not required of
  numerical code; for a change that restates types nothing should move.

## Known in these files

- `PackedVectors` arguments and returns in the frontend's sampling methods are checked by nothing today (a comment beside an annotated class is not
  read): B6a states the class's fields, then they are.
- An index for `entries` may be nested lists of integers (five keys on test mode's list): a looser container with a meaning, so it stays accepted. Find the
  smallest honest statement: the Python type says the container; if the parser cannot take a list where a pattern says an integer array, propose
  what it would take, and leave the argument unparsed with words if that is not small.
- `probe_transpose`'s return writes `K`, which only a `PackedVectors` could bind, and no "returns not checkable" finding came: look why.
- `_covector(self, arrays)` in `uniform_tucker_tensor_train.py` returns a bare class with arrays at `[W]+[K]+C`: state it.
- `core_directions` of the uniform T3's corewise sampling methods is a bare `'cv.UT3CorewiseTangent'`: a direction whose masks carry more of the stack
  than `C` would be refused; say what the method means and state that.
- `packing.form_of` returns `'ragged'` or `'packed'`, where the parser's `s['form']` says `'uniform'`. Asked of the maintainer; until he answers, leave
  the word.
- One finding of test mode, `sampling_variables: block_weight and given disagree on the number of axes of F`, appears in some chunked runs and not in whole
  ones. It is B8's, unless B6a meets its cause in `jets.py`.

## Docs (B6c)

- `docs/fitting_and_optimization.md` section 4.6 and `docs/weighting.md` are stale on the weights: make them say what the code does.
- `docs/reading_signatures.md` and `docs/contributor/signature_style.md` still show a sampling function as the example of the comment form: when the
  sampling files are converted, find another unconverted example or shorten the passage (the last of it goes with B8).

## Scratch

`/media/nick/Expansion/t3toolbox_work/<part>`. Earlier harnesses (record the calls of each function while tests run; replay on `git show HEAD:path` and on
the new module; compare) are in `b5b`, `b5b6`, `b5c` beside it.
