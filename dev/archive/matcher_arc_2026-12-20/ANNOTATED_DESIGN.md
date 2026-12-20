# Type patterns in the annotation

_2026-12-15, by the orchestrator, from the maintainer's idea and his answers (`workshop_2026-12-14/OUTCOMES.md`, the last
sections). For whoever builds the trial and, if he likes it, converts the rest. The signatures he chose from:
`annotated_trial_2026-12-15/signatures_2026-12-15.html`, **layout B** ("reads extremely well to me. Better than the
original")._

## The idea

The type information moves from the signature's comment into its annotation, as `typ.Annotated`. The source of truth is
then in the code. The Python type says what Python can express; the pattern says the rest.

| Said by the Python type | Said by the pattern |
|---|---|
| the container: `typ.Sequence[NDArray]` (ragged), `NDArray` (one array), a constrained TypeVar (either, the same throughout a call) | the length, the shape, the stacks, the jets |
| the number of parts of an object | each part's name |
| `None`, `typ.Literal['ones']` | which shapes an array may have, `(r[0],) \| C+(r[0],)` |
| a number (`typ.Union[float, NDArray]`) | the space (`X`, `Y*`), `HOST`, the dtype kind |

So `ragged or uniform`, `uniform`, `None`, quoted strings and the tuple-of-parts form are no longer written in a
signature. The language, the parser and its messages stay as they are: the reader of an annotation **builds the same
`TypePattern`** as today, adding those words itself.

## How a signature is written (layout B)

```python
def tv_to_dense(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        left_boundary: Union[
            Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | K+C+(rL[0],)')], None, Literal['ones'],
        ] = 'ones',
        ...
) -> Annotated[NDArray, Spec(shape='K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')]:
    s = match_types(tv_to_dense, locals())
```

- **The pattern is an object with named fields, not one string** (the maintainer's lean, 2026-12-15: "I think a newcomer to
  the library will understand this better. The length is an accepted limitation."). The name `Spec` is settled ("Spec is good"). Keywords written directly in the brackets are a syntax error in Python. The object is read into the same
  `TypePattern` as a comment's text. A misspelled field fails when the module is imported. The single string is not kept
  as a second way to write it.
- An argument that fits stays on one line, names and annotations in columns, as today.
- An object has one part per line, the parts' names, types and patterns lined up: the table is inside the object.
- **Spelled out, always** (his ruling, repeated): no name for a whole object. A constrained TypeVar is the one exception,
  because Python has no other way to say "the same one throughout".
- **Full names without `typ.`** (settled): `from typing import Annotated, Literal, Optional, Sequence, Tuple, Union` at the
  top of a converted file, and the bare names in all its annotations. No abbreviations: a newcomer can look up
  `Sequence`, not `Seq`. Never an assignment alias, which hides the type from a type checker.
- Words stay `#` comments when they are about the argument (`# a floor on the kept rank x`). A remark about the
  pattern's own letters (`q[i] = rL[i] + rR[i]`) is the pattern's note, a field of its own.

## The call

`s = match_types(tv_to_dense, locals())` is the first statement of the body ("using locals() is clean").

- The parser takes the parameters of the function whose annotation carries a pattern and looks each up, by name, in the
  mapping. It ignores every other parameter and every other local.
- A guard's flag (`[W if not sum_over_samples]`) is looked up in the same mapping. `given=` stays, for what needs
  arithmetic first (`F` from `order`), and `notes=` as today.
- The name in messages is the function's `__qualname__`. A function that takes a `who` for its messages passes
  `who=who`.
- The form is still an output: `s['form']`, where the annotation allowed either.
- The form with explicit arguments, `match_types('name', x=(x, PATTERN), ...)`, stays: for users, for a value that is not
  a parameter (one piece of a sequence of objects), and for functions not yet moved.
- Reading a function's annotations is done once and remembered. It must work on a function that a decorator or test
  mode has wrapped, under `jit`, on Python 3.9, and for a nested function.

## What checks it

- The tools that read signature comments read the annotation where there is one, through the same `Comment` records, so
  that test mode, the spaces, the families across the seam and the laws keep working unchanged.
- "Call against comment" and "annotation against comment" have nothing to compare in such a function.
- New, small: in a function with a `match_types(f, locals())`, (1) the call is the first statement after the docstring;
  (2) every parameter whose Python type admits an array has a pattern, or is listed with a reason.
- The ratchet counts an annotation whose pattern cannot be read like a comment that cannot.

## The trial: `backend/algebra/tv_operations.py`

Done when: for each of its functions that parse, every pattern built from the annotations **is the same object** as the
one its call used before (patterns are interned, so identity is the test); no body differs but for the call; the
suite's tests on tangents pass unchanged, messages included; and the maintainer has read the file.

Not settled yet, and not part of the trial: how a frontend method states `self` and other objects; the uniform layer;
the name of the TypeVar (`RaggedOrPacked` today).

## The trial, built (2026-12-15)

On the branch `matcher-arc-annotated` (on top of the message change); the maintainer is reading the file. Whole suite under
test mode passed, 487 findings all listed. What it settled or turned up:

- **A remark on the letters of a whole returned object** has no single `Spec` to go in: a comment after the closing `]:`.
- A `Spec`'s name, space and note are not part of the pattern a call is matched with, so patterns stay the same objects.
- `Union[None, Literal['ones']]` has no `Spec` and still sets the open-end tag: the two boundary arguments are always read,
  no other `Literal` is.
- Values that are not parameters (two fields of `lift_factors`) are passed beside the mapping, by name.
- `who` is now a reserved keyword of `match_types`.
- `from __future__ import annotations` would hide a misspelled field until the first call: a converted file does not use it.
- A nested tuple as a part (a uniform object's masks) has no place for its own name yet: to settle with the uniform layer.
- Cost: 2.5 to 3 microseconds more per accepted call at d = 3 (11 to 16 before), 0.1 ms once per function, 1 ms more to
  import this module.
- **For the script that converts the other 171 functions**: the call is not first in 59; a `Union` of two tuples stands for
  "ragged or uniform" in 52 (wants the TypeVar); the value is `x.data` or `self.data` in 44 (the frontend question);
  `**` arguments 9; not a parameter 5; parts of different sorts 5. 182 comments carry prose to sort into a name, a note or
  a comment.
- `tools/check_signature_columns.py` has to learn multi-line annotations.
- `docs/type_patterns.md`, `docs/reading_signatures.md`, `docs/contributor/signature_style.md` and the project guide's
  "Signature comments" describe comments only: rewritten if he adopts it.

## ADOPTED (2026-12-15): what changes from the trial

The maintainer read the trial file and wants the form "on the whole library". His words and code examples are in
`workshop_2026-12-14/OUTCOMES.md`, "The trial is read". To apply, on the trial first:

1. **Lines: a table where you can have one, a clean block where you cannot** (his restatement, OUTCOMES, "His first look").
   One argument on one line where it fits, up to about 125 characters (119 "looks ok", 135 is "a bit long"; the usual
   pair of boundaries is 121). Lines directly under one another are aligned as a table: names, annotations, comments. An
   argument that does not fit is broken at the initial bracket, its closing bracket on a line of its own, and inside the block
   as much as possible stays on one line. Nothing is aligned with, or across, a broken argument or a blank line: one
   space after the colon there.
2. **`note` leaves `Spec`**: a remark on the letters is a trailing comment or goes in the docstring.
3. **Names of returned parts** are short (`'gauged H'`).
4. **Docs** (tentative, for the rest of this arc): the docs build writes each parameter's shapes into the API page's
   parameter list, from the annotations. The docstring holds words only, and the verbatim signature leaves the page.
5. **Boundaries** stay as they are for this arc; the graded boundary messages arc takes them up.
6. **Objects** (settled; examples in OUTCOMES, "Objects, boundaries, the docs"): a class states its types once, on its
   fields; `self` carries nothing; a bare class name means the class's own letters; an object whose letters differ has
   them spelled out beside the class name, one `Spec` for each field. The parser has to learn to read a class.
7. **A file states all the types it can when it is converted**: also the parameters and returns that never had a
   comment, where the code or the docstring says what they are (a return of two tuples of ranks is `len='d'` and
   `len='d+1'`, or better its values). `dev/validator/annotated_missing.py FILE...` lists the candidates.
8. **The call comes first.** A conversion (`sharing = tuple(sharing)`) follows it.

## Step B, first round: what the other files need to know (2026-12-15)

- The script must keep each argument's **space**: the law tests read it (losing `P⊗V_i` from `ww` broke 24 of them).
- `x.data` with the class's own letters becomes the bare class name, `self.data` nothing at all. Explicit calls stay where the
  language cannot tell the alternatives apart (`__add__`, `__mul__`: an array `C` or `C+(N[0],...)`), for a tree of objects
  (`stack`), and in a constructor's `validate`.
- **B4d**: a tangent's `frame` is an object inside an object. The pattern nests already; the value has to be unpacked to the same
  depth, and writing out the letters of a nested field beside its class has no form yet (refused with a clear message).
- **B6**: `entries` and its kin take nested lists of integers as an index, which the language cannot state (5 findings of test mode).
- Trailing words ("input jets") were visible on the docs page in the verbatim signature, and are not any more.

## Step B, second round (2026-12-16)

- Layout: the column of annotations is two spaces after the longest `name:` of a table; a line alone, or broken, has one space. A
  line may be about 125 wide, its comment included. `tools/check_signature_columns.py` holds this in files that write `Spec(`.
- `len` alone takes any ordered collection with a length. A bare `int` beside a pattern in a `Union` is one integer:
  `Union[None, int, Annotated[Sequence[Optional[int]], Spec(len='d')]]`.
- **In a return, a class's name alone says the class and nothing of its sizes** (the orchestrator's call, to tell the
  maintainer): a sum's ranks and an SVD's are their own. As a parameter it means the class's own letters (his rule C).
- What stays without a stated type, and why: trees of objects (`stack`, `unstack`), a sequence of objects each with letters of its
  own (`concatenate`), `order` (its values are F minus one), axis arguments, `tv_segment`'s return.

## Uniform objects, from B5a (2026-12-16): what B5b and B5c need to know

- `Spec(name='masks')` alone names a tuple of parts inside a tuple. A `Union` of two stated classes is told apart by the value's class.
- `r[0]` on the uniform layer is the leg's real length (a size at a fixed place is a true size); the function still compares it with
  the number of real slots.
- In `manifold.py`, both `project_ambient` name `ut3.UniformTuckerTensorTrain` bare for `z`, which reads as stack `C`: `z` is at `K+C`,
  write its letters out. `UT3CorewiseTangent.masks` is `'ut3.UT3Masks'`, a name its module cannot evaluate: until it can, the class
  counts as stating nothing.
- Pads are compared within one argument only: validate a class through `self`, not field by field.
- Masks inside a scan step are traced: `bool` there, not `HOST bool`.
- `uniform_masks=` of `fv_conversions.t3_orthogonal_representations` can now be stated. The `ut3_*` functions of `sharing.py` are in no
  part's list: take them with B5b.
- A concrete jax array is taken where `HOST` is written (it ran before, outside jit); a traced one is refused. Asked of the maintainer.
- Scripts: `scratchpad/b5a` (`newsig.py`, `record.py`, `replay.py`, `cmp2.py`, `front.py`, `bench.py`).
