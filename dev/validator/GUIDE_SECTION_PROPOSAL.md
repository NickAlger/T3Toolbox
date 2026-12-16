# Proposed text for the project guide, "Signature comments"

_2026-12-16, by the orchestrator, for the maintainer. `CLAUDE.md` is not edited without his word. It would replace the section
"Signature comments" under "Code style", and the two other places that speak of the comment (below)._

---

### Types in signatures

A signature says what each argument and each return **is**. Python's annotation says what Python can express (an array, a
sequence of arrays, a class, how many parts a tuple has). What it cannot, such as a shape, which axes are stacks, or the space
something lives in, stands beside it in an `Annotated`, as a `Spec` in the library's small language (`docs/type_patterns.md`):

    def tv_squash_tails(
            frame: Tuple[
                Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
                Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            ],
            ...
    ):
        s = match_types(tv_squash_tails, locals())

`match_types` reads the annotations, checks the arguments against them and against each other, and returns the sizes (`s['d']`,
`s['C']`). So the types of the arguments stay true, because every call tests them (those of a return are tested by the suite), and a body
does not read sizes by hand or check shapes itself. It is the first statement.

- **One question: what is this?** Not what it is for. Words that are not a type go in a trailing comment or the docstring.
- **Spelled out, every time**, a frame's four stores included: the reader should not have to look a name up. A class is the
  exception: it states its types once, on its fields, and `self` or `other: 'T3Tangent'` means those.
- **A table.** An argument stays on one line where it fits (about 125 wide), and lines directly under one another are aligned.
  One that does not fit becomes a block broken at its first bracket, with as much as possible on one line inside, and nothing is
  aligned across it.

Files not yet converted say the same in a trailing `#` comment. Examples and judgement calls:
`docs/contributor/signature_style.md`.

---

**The other two places.** In "Aims": "annotations for what Python can express, the trailing shape comment for what it cannot" would
become "Python's annotation for what it can express, a `Spec` beside it for what it cannot". In "Interpreters": "A fourth, the shape
matcher, is planned" would become "A fourth, `match_types`, reads the types in signatures (`docs/type_patterns.md`)"; and "in the
same letters as the signature comments" under "Other conventions" would say "as the signatures".
