# Type patterns in the annotation

_2026-12-15, by the orchestrator, from the maintainer's idea and his answers (`workshop_2026-12-14/OUTCOMES.md`, the last
sections). For whoever builds the trial and, if he likes it, converts the rest. The signatures he chose from:
`annotated_trial_2026-12-15/signatures_2026-12-15.html`, **layout B** ("reads extremely well to me. Better than the
original")._

## The idea

The type information moves from the signature's comment into its annotation, as `typ.Annotated`. The source of truth is
then in the code. The Python type says what Python can express; the pattern string says the rest.

| Said by the Python type | Said by the pattern string |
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
        frame: typ.Tuple[
            Annotated[typ.Sequence[NDArray], 'down:  len=d, elm_shape=C+(nD[i], N[i])'],
            Annotated[typ.Sequence[NDArray], 'up:    len=d, elm_shape=C+(rL[i], nU[i], rR[i+1])'],
            Annotated[typ.Sequence[NDArray], 'left:  len=d, elm_shape=C+(rL[i], nD[i], rL[i+1])'],
            Annotated[typ.Sequence[NDArray], 'right: len=d, elm_shape=C+(rR[i], nD[i], rR[i+1])'],
        ],
        coordinates: typ.Tuple[
            Annotated[typ.Sequence[NDArray], 'V: X, len=d, elm_shape=K+C+(nU[i], N[i])'],
            Annotated[typ.Sequence[NDArray], 'H: X, len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1])'],
        ],
        left_boundary: typ.Union[
            Annotated[NDArray, '(rL[0],) | C+(rL[0],) | K+C+(rL[0],)'], None, typ.Literal['ones'],
        ] = 'ones',
        ...
) -> Annotated[NDArray, 'shape=K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]']:
    s = match_types(tv_to_dense, locals())
```

- An argument that fits stays on one line, names and annotations in columns, as today.
- An object has one part per line, the parts' names, types and patterns lined up: the table is inside the object.
- **Spelled out, always** (his ruling, repeated): no name for a whole object. A constrained TypeVar is the one exception,
  because Python has no other way to say "the same one throughout".
- `from typing import Annotated`; never an assignment alias, which hides it from a type checker.
- Words stay `#` comments when they are about the argument (`# a floor on the kept rank x`). A remark about the
  pattern's own letters (`q[i] = rL[i] + rR[i]`) is the pattern's note, after `;` in the string.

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
