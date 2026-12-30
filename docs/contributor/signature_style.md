# Types in signatures

How to write what a signature says about its arguments and its return, and where each thing goes. How to read
one is the user page [How to read T3Toolbox signatures](../reading_signatures.md); the language of the patterns,
and how `match_types` reads them, is [Type patterns](../type_patterns.md). The letters are in
[Batching and stacking](../batching_and_stacking.md) and the glossary's [Symbols](../glossary.md#symbols).

## The reader

Someone who has jumped to a definition and wants to know what to pass and what comes back, without
reading the docstring or the body. Often they know the mathematics and are matching the arguments
to it.

## The goal

In array code Python's types say little: nearly everything is an array or a sequence of them. The reader needs
the type in the mathematical sense: what kind of object this is. **Python's type says what Python can express, and
a `Spec` beside it, in an `Annotated`, says the rest.** The function's first statement,
`s = match_types(f, locals())`, reads the annotations and checks each call against them, so the types stay true,
and the body takes its sizes from `s` (`s['d']`, `s['C']`) and does not read shapes or check them itself.

| What | Where | For example |
|---|---|---|
| the container: an array, a sequence of arrays, either, a tuple of parts, a class | the Python type | `Sequence[NDArray]`, `NDArray`, `RaggedOrUniform`, `Tuple[...]`, `'TuckerTensorTrain'` |
| the alternatives Python can name | the Python type | `None`, `Literal['ones']`, `int` in a `Union` |
| the shape with its blocks, a length, the integers that are sizes | the `Spec` | `shape='W+C+(N[i],)'`, `len='d+1'`, `value='(r[0],...,r[d])'` |
| a uniform array: its own shape, which slots are real, and the name of a mask | the `Spec` | `shape='(d,)+C+(n, N)', real='(mn[i], N[i])'`; `shape='(d,)+C+(n,)', value='mn'` |
| which axes are jet axes, the space, primal or dual | the `Spec` | `elm_shape='F+W+(N[i],)'`, `space='P⊗V_i*'` |
| the name of a part | the `Spec` | `name='down'` |
| a host numpy array, a dtype kind | the `Spec` | `tags='HOST int'` |
| words about the argument, a remark on the letters, a condition that ties arguments together | a trailing `#` comment | `# for numerical stability`, `# None or a vector needs ry[0] = rx[0]` |
| what the function does with it, how a default behaves, why it exists | the docstring | |

## Aims

Most important first.

- **Say what the thing is.** What the function does with it is the docstring's to say. A comment that describes
  behaviour is a second copy of the docstring, and the two drift apart.
- **Spelled out, every time**, a frame's four stores included: the reader should not have to look a name up. A
  class is the exception: it states its types once, on its fields (below).
- **All that can be stated.** A file states every type it can when it is converted, also on parameters and returns
  that never had a comment, where the code or the docstring says what they are: a return of two tuples of ranks is
  `len='d'` and `len='d+1'`, or better their values.
- **Readable at a glance.** The signature reads as a table where it can (Layout).
- **Nothing said twice.** What the Python type says is not repeated in the `Spec`: no `None`, no quoted strings, no
  word for the form.
- **One vocabulary.** The same letters as the suffixes on local variables (`mu_WCa`) and the `contract` strings,
  and the same symbols as the glossary.
- **Within reason.** The spirit matters more than the letter.

## Deciding what it says

The signature follows the mathematics. Where the code does something else, that difference is worth a decision and not only a record.

**When in doubt, write it out.** What a short form leaves unsaid, a reader has to know or guess. A class named alone, for example, shares its
stacks with the other arguments; where the function takes any stacks, as `ManifoldGeometry.transport` does, the letters are written out.

**Stacks.** A letter names what the stack is a collection of. Different letters are independent, and the result has both. The same letter on two
arguments means equal sizes, matched one to one: a requirement, so if the function is right when the two differ, they need two letters. One thing
for a whole stack is written `~C`, and is an axis of size 1 in the call.

**Needs.** What must hold of an argument beyond its shape stands in its type as `properties=`, also in the backend, which checks no numbers: there the
signature is all a user has to go by. What only this implementation needs is `limitations=`, in the same words; a stack that is not taken is `C=()` there. A need belongs to the function that has it,
not to its callers, and is stated once it has been measured: break it on small random inputs and compare with a dense calculation.
`tests/what_functions_ask.json` lists what every function asks for, so a new need shows up in a diff.

**What is passed on.** A property that the result has when the argument has it is stated on the return, `orthonormal frame if old_frame`, and not
asked of the argument. A return that has one property because an argument has another says so, `orthogonal(tt[0]) if self is orthogonal(tt[d-1])`,
rather than in a trailing comment.

**Both layers.** A body that only takes its cores site by site usually works on ragged and uniform arrays alike: `RaggedOrUniform`.

**Boundary legs.** `left_boundary=` and `right_boundary=` say what lies beyond the legs. A function that closes a wide leg without being asked, where a user
could tell from the result, is wrong however its signature reads.

**What the code cannot show**, such as that one set of weights may serve a whole stack, is also said in words in the docstring, for whoever changes the
signature later.

## Layout

- **A table where you can have one.** An argument stays on one line where it fits, about 125 characters with its
  comment. Lines directly under one another are aligned as a table: the annotations start two spaces after the
  longest `name:`, and the comments in a column of their own.
- **A clean block where you cannot.** An argument that does not fit is broken at its first bracket, the closing
  bracket on a line of its own; inside, as much as possible stays on one line, and a longer one breaks again at the
  next natural place. Nothing is aligned with or across a broken argument or a blank line: an argument alone has one
  space after its colon.
- **An object's parts**, one per line, are a table of their own: names, types and `Spec`s lined up.
- **Names.** `from typing import Annotated, Literal, Optional, Sequence, Tuple, Union` at the top of the file, and
  the bare names, without `typ.` and without an alias, which a type checker cannot see through. A converted file
  does not use `from __future__ import annotations`, which would hide a misspelled field until the first call.
- **The call comes first**, after the docstring. A conversion of an argument (`sharing = tuple(sharing)`) follows it.

`tools/check_signature_columns.py FILE` reports columns that are not straight. It says nothing about what a line
holds.

## Objects

- **A class states its types once, on its fields**:
  `tucker_cores: Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(n[i], N[i])')]`.
- **`self` carries nothing**: its letters are those of its class's fields.
- **A bare class name** as a parameter, `other: 'TuckerTensorTrain'`, has the class's own letters, so the same
  sizes as `self`.
- **An object whose letters differ** has them written out beside the class name, one `Spec` for each field, by name
  (`TuckerTensorTrain.inner` below); a field with parts of its own, one for each part by its path
  (`Spec(name='frame.left_tt_cores', ...)`, as in `ManifoldGeometry.transport`).
- **In a return** the same: the class's name alone has the class's letters, so the same sizes as `self`. A result
  whose sizes are its own (a sum's ranks, an SVD's) has them written out, the ranks that add or multiply as such
  (`C+(n[i]+n_other[i], N[i])`), new ranks under new letters with what ties them to the old in a trailing comment
  (`# q[0] = 1 at a closed end, else r[0]`). The suite's test mode holds it true.
- **A return that depends on what an argument is**, as `x + other` on another T3, a number or a dense tensor, has
  one `typing.overload` stub for each kind above the definition, each stating its return exactly
  (`TuckerTensorTrain.__add__`); the definition keeps the union. Test mode checks each call against the first stub
  that fits it; a call that fits none and returns is a finding.

## Examples

Two chains, ragged or uniform, and a boundary (`backend/algebra/tt_operations.py`). Two tables, separated by a
blank line:

```python
def tt_zipper_left_to_right(
        coresA:  Annotated[RaggedOrUniform, Spec(len='d', elm_shape='K+C+(rA[i], n[i], rA[i+1])')],
        coresB:  Annotated[RaggedOrUniform, Spec(len='d', elm_shape='C+(rB[i], n[i], rB[i+1])')],

        left_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        start:          Optional[Annotated[NDArray, Spec(shape='K+C+(rA[0], rB[0])')]] = None,
) -> Annotated[Tuple[NDArray, ...], Spec(len='d+1', elm_shape='K+C+(rA[i], rB[i])')]:
```

Integers that are sizes, and a return of named parts (`backend/algebra/t3_constructors.py`). The comment on
`use_jax` is words, not a type:

```python
def t3_zeros(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),

        use_jax: bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
]:
```

Objects, and broken arguments (`TuckerTensorTrain.inner`). `self` is unannotated; `other` is a T3 with ranks of
its own, or a dense array; a condition that ties the boundaries to `other` is a comment:

```python
    def inner(
            self,
            other: Union[
                Annotated[
                    'TuckerTensorTrain',
                    Spec(name='tucker_cores', len='d', elm_shape='C+(n_other[i], N[i])'),
                    Spec(name='tt_cores',     len='d', elm_shape='C+(r_other[i], n_other[i], r_other[i+1])')
                ],
                Annotated[NDArray, Spec(shape='C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]')]
            ],
            use_orthogonalization: bool = True,  # for numerical stability

            left_boundary: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]
            ] = 'ones',  # 'open' or a vector needs other's leg of size r[0]
            right_boundary: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]
            ] = 'ones',  # 'open' or a vector needs other's leg of size r[d]
    ) -> Annotated[NDArray, Spec(shape='C')]:
```

Spaces and jet axes (`TuckerTensorTrain.apply`). The input jets are in `P⊗V_i`; `F` is the block of jet axes of the
result, and the comment on `order` says how it follows from it:

```python
    def apply(
            self,
            ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets

            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
            ...
    ) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+C+[(r[0],)]+[(r[d],)]')]:
```

## Judgement calls

- **Words beside symbols.** A short `name` that says what the thing is (`'z'`, `'gauged H'`) helps, and refusals use
  it. A phrase that says what it is for goes in the docstring.
- **A condition that ties arguments together** is less about what one argument is than about the call. It stays
  beside the argument as a comment where it changes what the reader may pass (`inner`'s boundaries above), and a
  `Spec` cannot hold it.
- **Flags.** A flag usually needs no comment. If it changes the shape of what is returned, the return's `Spec` can
  show it with a guarded term, `[W if not sum_over_samples]`: the block is present as the flag says.
- **What has no stated type**, because the language cannot say it: a tree of objects, a sequence of objects each
  with letters of its own, an axis argument. The Python type stands alone there.
- **Small things.** An obvious scalar, a closure inside a `map`, or a `contract` call whose string already states
  the shapes needs nothing more.
- **Other signatures.** A change touches the signatures it needs to. Restyling others is work of its own.
