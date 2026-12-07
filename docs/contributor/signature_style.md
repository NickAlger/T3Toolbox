# Signature comments

How to write the trailing `#` comments in a signature. How to read them, with a decode table, is
the user page [How to read T3Toolbox signatures](../reading_signatures.md). The letters are in
[Batching and stacking](../batching_and_stacking.md) and the glossary's
[Symbols](../glossary.md#symbols).

## The reader

Someone who has jumped to a definition and wants to know what to pass and what comes back, without
reading the docstring or the body. Often they know the mathematics and are matching the arguments
to it.

## The goal

In array code Python's annotations say little: nearly everything is an `NDArray` or a sequence of
them. The reader needs the type in the mathematical sense: what kind of object this is. **The
trailing comment carries the part of the type that the annotation cannot.**

What that part is depends on the object, and it has grown with the library:

| A comment can say | For example |
|---|---|
| the shape, with its batch blocks | `shape=W+C+(Ni,)` |
| the length of a sequence | `len=d+1` |
| which axes are jet axes | `F+W+(Ni,)`, with `F=tuple(n+1 for n in order)` |
| the space the object lives in, primal or dual | `P⊗V_i*`, `X*` |
| which part of a plain tuple this is | `(tucker_cores, tt_cores)` |
| that an array is host numpy, or has a dtype | `HOST bool` |
| a range | `0 <= shift <= n_slots` |

These are examples, not a limit. When the library gains a new kind of structure, ask the question
the comment answers: **what is this?** If the new information answers it, it belongs.

## Aims

Most important first.

- **Say what the thing is.** What the function does with it, how a default behaves and why the
  argument exists are the docstring's to say. A comment that describes behaviour is a second copy
  of the docstring, and the two drift apart.
- **Readable at a glance.** One argument per line and one return element per line, with names,
  annotations and comments each in a column, so the signature reads as a table.
- **Nothing said twice.** What Python can express goes in the annotation, where tools can read it.
  The comment carries the rest. When the name and the annotation already answer the question, no
  comment is needed, so a comment's presence tells the reader there is more to know.
- **One vocabulary.** The same letters as the suffixes on local variables (`mu_WCa`) and the
  `contract` strings, and the same symbols as the glossary.
- **Within reason.** The spirit matters more than the letter.

## Examples

Shapes and lengths (`backend/algebra/tt_operations.py`):

```python
def tt_zipper_left_to_right(
        coresA:     typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rAi, ni, rA(i+1))
        coresB:     typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rBi, ni, rB(i+1))
) -> typ.Tuple[NDArray, ...]:  # zipper matrices, len=d+1, elm_shape=stack_shape+(rAi, rBi)
```

Spaces and jet axes (`backend/sampling/probing.py`). The result is in the dual of `V_i`; `F` is
the block of jet axes; the first comment was too long for its line and continues below itself:

```python
def t3_probe(
        x:                 typ.Tuple,                    # the point: X, (tucker_cores, tt_cores), elm_shapes
                                                         #   C+(nDi,Ni), C+(ri,nDi,r(i+1))
        ww:                typ.Sequence[NDArray],        # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
) -> typ.Tuple[NDArray, ...]:               # z: P⊗V_i*, len=d, elm_shape=F+W+C+(Ni,)
```

Scalars, in groups (from `TuckerTensorTrain.t3m`). The annotations differ a lot in length, so a
blank line separates groups and each group has its own comment column:

```python
            max_tucker_ranks:   typ.Union[int, Sequence[int], None] = None,  # scalar (caps all) or len=d
            max_tt_ranks:       typ.Union[int, Sequence[int], None] = None,  # scalar (caps all) or len=d+1

            rtol:               typ.Optional[float] = None,  # requires unstacked
            atol:               typ.Optional[float] = None,  # requires unstacked
```

## Judgement calls

- **Where the comment column goes.** One column for the whole signature is the usual choice. When
  it would leave some comments far from their lines, group the arguments with blank lines and
  align within each group, as in `t3m`. The test is the eye.
- **Words beside symbols.** A word that says what the thing is ("the point", "zipper matrices")
  helps. A phrase that says what it is for goes in the docstring.
- **A condition that ties arguments together.** `# requires unstacked` on `t3m`'s `rtol` is less
  about what `rtol` is than about the call as a whole: giving a tolerance changes what the operands
  may be. A strict reading would send it to the docstring. It stays, because it changes what the
  reader may pass, and the signature is where they look.
- **Flags.** A flag usually needs no comment. If it changes the shape of what is returned, the
  return's comment can show that: `[W]` is a block present for some settings.
- **Small things.** An obvious scalar, a closure inside a `map`, or a `contract` call whose string
  already states the shapes needs nothing more.
- **Other signatures.** A change touches the signatures it needs to. Restyling others is work of
  its own.
- **Keeping them true.** No tool checks the comments, so when a shape changes, the comment changes
  with it.
