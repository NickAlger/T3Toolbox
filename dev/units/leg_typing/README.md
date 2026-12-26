# U26. The arrows checked outside the sampling engine (a candidate)

**State.** A candidate, noted on 2026-12-26 while U25 was being built (the maintainer: "Note the algebra-layer check
as a candidate unit, not this arc"). Not sized and not planned. Nothing here blocks anything.

**Purpose.** In a frame every edge has an arrow and a basis: a left-orthogonal core is `->L->`, a right-orthogonal
one `<-R<-`, a core in the hole `->H<-`, and the bond between `L` cores is a different space from the bond between `R`
cores. The sampling engine declares this for every one of its arrays and a test checks every one of its contractions
against the declaration. The algebra layer contracts the same cores (gauging, the projections, transport, the T3 of a
tangent, the retraction, curvature) with strings that nothing checks. This unit would extend the check to them, so
that a core joined on the wrong leg, or an `L` bond joined to an `R` bond of the same size, fails a test instead of
passing wherever the two ranks happen to be equal.

**Kind of session.** Plan, then build; the first step is a sizing. **Depends on:** nothing; easier after U25, which
settles how masks travel. **Waiting on it:** nothing.

## What exists

| Part | Where | What it does |
|---|---|---|
| The declaration | `_CORE_LEGS`, `_leg`, `_block_legs` in `t3toolbox/backend/sampling/sampling_variables.py` | every axis of every core and sampling variable is a leg `(edge, offset, basis, sign)`: a bond, a Tucker edge or a mode edge; `L` or `R` on a bond, `D` or `U` on a Tucker edge; `-` where the arrow leaves, `+` where it enters |
| The page | `docs/sampling_variables.md`, "Types" | a contraction is well typed when its two ends are the same edge, in the same basis, with opposite signs |
| The static check | `tests/_step_typing.py`, `tests/test_sampling_step_typing.py` | reads the contraction strings of the engine's steps and checks each summed letter against the declared legs (226 of the 352 rows of the six graphs on 2026-12-26; the others are listed as not contractions); seeded mistakes must be caught |
| The check against numbers | `tests/test_sampling_typed.py`, `TestTheLegs` | a frame core is orthonormal from its `+` legs to its `-` leg; every edge of a complete network matches; a change of basis moves each leg as declared |

## What it would take (guesses, to be checked by the sizing)

| # | What | Open point |
|---|---|---|
| A | A reader of the `contract` calls in the algebra modules (`fv_*`, `tv_*`, and their uniform twins), as `read_steps` reads the engine's steps | the engine's steps are small functions with one string per term; algebra functions mix contractions with other code |
| B | The legs of each operand. The cores `D U L R V H` have them already. Intermediates do not: they would be inferred from the strings (the result of a well-typed contraction has the free legs of its operands) or declared | whether the locals' suffixes (`L_aib`) and names are enough to know which core an operand is |
| C | Functions of two objects (two frames in transport, an ambient T3 and a frame in a projection): which legs of the two are one edge | on the uniform layer U25 (piece 2g) compares the masks of such legs at run time; this would be the static half |
| D | On the uniform layer a frame has one mask per (edge, basis): `left`, `right`, `down`, `up`, and `shape` for the mode edge. A static check could also say that each leg is read with the mask of its own (edge, basis) | after U25, when masks are arguments |

## Read first

`docs/sampling_variables.md`, "Types"; `tests/_step_typing.py` (190 lines: the reader, the legs of a name, the check);
the project guide's "Pictures to reason with".
