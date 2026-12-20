# The project guide's section on signatures: IN `CLAUDE.md` since 2026-12-16, with the maintainer's word

_What follows is the proposal as it was accepted; the guide is the text that counts._

_2026-12-16, by the orchestrator, for the maintainer; revised the same day after his reading (examples with returns; "spelled out" said so
that it does not outlaw a class by name). The second example is true once `RETURNS_BRIEF.md` is built._

_ `CLAUDE.md` is not edited without his word. It would replace the section
"Signature comments" under "Code style", and the two other places that speak of the comment (below)._

---

### Types in signatures

A signature says what each argument and each return **is**. Python's annotation says what Python can express (an array, a
sequence of arrays, a class, how many parts a tuple has). What it cannot, such as a shape, which axes are stacks, or the space
something lives in, stands beside it in an `Annotated`, as a `Spec` in the library's small language (`docs/type_patterns.md`).

A backend function takes raw data, and spells it out:

    def t3_squash_tails(
            data: Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
    ) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], n[i], q[i+1])')],
    ]:  # q[i] = r[i], but q[0] = 1 and q[d] = 1 at a closed end
        s = match_types(t3_squash_tails, locals())

A class states its types once, on its fields. Its name in a signature, and `self`, mean those; an object whose ranks differ has
them written beside the name, on the way in and on the way out:

    def concatenate(
            self,
            other: Annotated[
                'T3Weights',
                Spec(name='tucker_weights', len='d',   elm_shape='C+(n_other[i],)'),
                Spec(name='tt_weights',     len='d+1', elm_shape='C+(r_other[i],)')
            ],
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(n[i]+n_other[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i]+r_other[i],)')
    ]:
        match_types(T3Weights.concatenate, locals())

`match_types`, the first statement, checks the arguments against the annotations and against each other, and returns the sizes
(`s['d']`, `s['C']`), so a body does not read sizes by hand or check shapes itself. The test suite checks the returns. Together
they are the function's contract.

- **One question: what is this?** Not what it is for. Words that are not a type go in a trailing comment or the docstring.
- **The reader does not have to look a name up.** Raw data is spelled out where it stands, a frame's four stores included, and not
  given an alias. A class is not an alias: it is the object's type, and is used by name as above.
- **What goes in and what comes out.** Every parameter and every return states what the language can say, new ranks included; what
  it cannot say (`q[0] = 1 at a closed end`) is a trailing comment.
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
