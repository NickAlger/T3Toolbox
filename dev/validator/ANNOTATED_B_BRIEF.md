# Step B: two files in their final form

_2026-12-15, by the orchestrator. For the implementer. Read `ANNOTATED_DESIGN.md` whole (the last section overrides the
earlier ones), and in `workshop_2026-12-14/OUTCOMES.md` the last three sections, from "The trial is read": the
maintainer's own words and code examples on how he wants to read a signature. He reads the two files and one rendered
page of the docs when you are done; the other finished files are then converted on their model. So what matters most is that a
signature is understood at a glance, and that no behaviour changes._

The trial is merged into `matcher-arc`; work in this tree. `RaggedOrPacked` is now `RaggedOrUniform`.

## 1. The parser (`t3toolbox/backend/base/type_patterns.py`)

- **`note` leaves `Spec`.** A remark on the letters becomes a trailing `#` comment beside the `Spec`, or a sentence in the
  docstring, whichever reads better.
- **An object is read through its class.** (a) A frontend class states each field's type once, in the field's own
  annotation, `tucker_cores: Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(n[i], N[i])')]`; the field's name is
  the part's name. (b) `self` is not annotated; `match_types(TuckerTensorTrain.inner, locals())` reads it from its class.
  (c) A parameter annotated with a bare class name, `'T3Weights'`, has the class's own letters. (d) One whose letters differ
  is `Annotated['TuckerTensorTrain', Spec(name='tucker_cores', ...), Spec(name='tt_cores', ...)]`: one `Spec` for each field, by
  name, all of them. (e) Such a class may stand in a `Union` with an array, a number or `None`.
  The value is an instance, and its fields are read by name; a tuple given where an instance is due is refused, as today.
- A class whose field is another such class (a tangent's `frame`), or a pair (its `coordinates`), comes in B4d: do not build
  it now, but choose nothing that stands in its way, and say in your report how it would go.
- A class name is often a string, for a class not yet defined or imported only for a type checker; what resolves it must
  work in these cases, on a decorated function, and under `jit`.
- `patterns` A and D give today's `T3` and `T3.renamed(...)` as the same objects (checked in a prototype with plain tuples).

## 2. `t3toolbox/backend/algebra/tv_operations.py`

His line splitting (OUTCOMES has the four examples), no `note`, and short names for returned parts (`'gauged H'`). No
pattern changes but for names.

## 3. `t3toolbox/tucker_tensor_train.py`, the whole file

- Both classes' fields, and **every signature with a type comment** in the file, also of functions that do not parse: the
  file ends with one way of stating types, no shape comment left beside an annotation that says it. Words that are not a
  type stay as comments. `from typing import ...` bare names throughout the file's annotations, no `typ.`.
- The 42 calls: `match_types(f, locals())`, first statement where that changes nothing. Where an operator must first decide
  what `other` is (`__add__` with a T3, an array, a number, the other layer), look for one call that says it all; if the
  annotation cannot, keep the explicit form and report it. `inner` has today two calls and a hand check of the dense
  shape: one call should replace them.
- What a call accepts, returns and refuses stays the same, the exception's type included. Messages may improve; the
  message that says how to convert between the layers stays. If something accepted today would be refused, or the other way
  round, stop and report it, with the case.
- The doc comments under the fields repeat the shapes in bullets: leave them.

## 4. The docs build (`docs/conf.py`, `docs/_templates/`)

Tentative, his choice for now: the build writes each parameter's type information into the parameter list of the API page, from
the annotations; docstrings hold words only, so do not write shapes into docstrings. The verbatim signature then leaves the
page for a function whose annotations carry `Spec`s; a function still on comments keeps it until it is converted. Make it look
good in the rendered page (a parameter's container and its shape on a line; an object's parts as a small table or list), say
the return the same way, and keep it small: if it wants more than about 100 lines, report before building it. A class's
fields also show their types.

## 5. What holds it

- Every pattern the new calls read is **the same object** as the one the old call used (or state why it is not).
- A comparison of old against new on many calls (accepted: bitwise equal; refused: same exception type), run by you from a
  copy of the old module in the scratchpad, not committed.
- Tests for the new reading of classes, small, in `tests/test_type_patterns.py`; the static checks and
  `tools/check_signature_columns.py` learn what they must.
- `tools/run_gate.sh -n 4 affected`, the doctests of the files you touched, `docs-check`; then a whole `sphinx` build to look at the page. The
  orchestrator runs the whole suite afterwards. One heavy run at a time.
- Do not edit `CLAUDE.md`, and do not commit: the orchestrator reads the diff and commits. `docs/type_patterns.md` is updated only for
  what stopped being true (`note`, classes).

## Report

What you built, in a page: the decisions you took; every signature you found hard to write and how it reads now; what the form
could not say; behaviour differences, if any; what the script for the other files needs to know; file sizes before and after.
