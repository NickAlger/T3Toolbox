# Graded boundary messages: a planned arc

_Written 2026-12-14, when the redesign of frames, tangents and geometries was closed out. Nothing in this folder is
built. Its place among the other planned arcs (then `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`) was not set; it is set now in `dev/HANDOFF.md`, where this arc is split into the units U8, U9 (this folder) and U11._

## What is planned

A T3, a frame or a tangent is a segment in an environment: the caller knows the rest of the network and supplies
what a function needs of it. Today a caller can supply a vector on each boundary leg (one for all, one per base
point, one per sample), or leave a leg open. What the environment contributes to a tangent's value, to a probe-kind
transpose or to the exact Hessian is more than a vector: there are partners (dot, tilde, tilde-dot), which the
engine starts from zero today. The planned work lets the sampling engine's entry take every incoming message at the
two boundary bonds and return every outgoing one, so that a piece of a chain can be sampled, differentiated and
fitted inside any environment without paying for open legs.

The maintainer, 2026-12-13: this is "the correct end state, eventually, if there are no unforeseen problems". It was
left out of the redesign because it is a design of its own. In the redesign's notes it is called **tier 3**; tiers 1
(open legs) and 2 (vectors) are built.

## Read

| File | What |
|---|---|
| `docs/boundary_legs.md`, `docs/contributor/boundary_internals.md` | the library as it is: what is offered, what is not, and what holds for today's callers without the code relying on it. Read these first |
| `SEGMENTS_AND_ENVIRONMENTS.md` | the working note: the three tiers; what is known about the third (the rule that the caller supplies environment data and the engine derives every sweep's start; which quantity needs which partner; composition in rounds); ten open questions; the assumptions not to build in, with their reasons; how to pin the meaning with tests written from the open form |
| `SEGMENT_VIEW.html` | the analysis the maintainer read before deciding: what an environment contributes by kind of function, which data are realizable, the options then on the table |
| `S3_check.py` | a numpy check, independent of the library, that two pieces reproduce a whole when called in rounds (case C5). It runs as it is |

## Open, to be settled in the design

The ten questions of `SEGMENTS_AND_ENVIRONMENTS.md`, section 4. Two of them are the maintainer's and wait for him:

- **The default environment: closed with ones, or open?** (2026-12-14: "we need to do this eventually"; this arc is
  probably the time.) Today every boundary argument defaults to `'ones'`. Open is the universal form and the one
  the metric and the gauge are right for. The default is not to be changed before he decides.
- **How a boundary argument is written.** Today it is `None` (open), `'ones'`, or a vector, and the maintainer finds the
  union "somewhat awkward" (2026-12-15): were open the default, a user would pass an array of ones, but "in practice open
  boundaries are the weird case, and ones are the common case, so we need to keep ones as the default". Left for this
  arc. One idea, not decided: a word for each named environment, `'ones'` and `'open'`, and no `None`, which in Python
  usually reads as "nothing given".
- **`t3m` closes its operands' boundary legs with ones whenever a truncation is asked for, and not otherwise** (found 2026-12-18; the
  maintainer: "Leave the t3m boundary issue for graded boundary messages"). For TT ranks `(2,2,3,3)` and `(3,2,2,2)`, `x.t3m(y)` has TT ranks
  `(6,4,6,6)`, the exact product, and `x.t3m(y, max_tt_ranks=50)` has `(1,4,4,1)`, in all three methods. It is documented, and it is a
  leg closed inside a function, on a condition the caller may not think of as changing the object. To settle: whether a truncating
  product takes boundary arguments like the other functions, keeps the legs open, or raises on a wide leg closed by default.
- **A second look at the boundary calls made in the redesign** (2026-12-13: they stand, and are worth revisiting
  here). They are listed in item 9 of that section.

## What else belongs to this arc

| Item | State |
|---|---|
| **An open right leg on the uniform frontend's `probe`**, its transposes and Hessian products. It raises today, only because `PackedVectors` is `(d,) + lead + (N,)` with the mode axis last and the right leg comes after it. The ragged frontend and the uniform backend handle both legs | open |
| **"PackedTensors"** (the maintainer's idea, 2026-12-14, not thought through): per-site data that can carry axes after the mode axis. To settle: how the mode axis is located once axes may follow it (a static field, part of the compilation key); whether the trailing axes are the same for every site (a small generalization) or may be ragged too (then it is what a supercore with masks already is); which consumers accept trailing axes (a probe's result and seed) and which refuse them (the input vectors, a fit's data); the name (`PackedVectors` is in no release). It is also candidate T5 of `dev/archive/simplification_surveys_2026-12-08/README.md` (now U11, `dev/units/packed_layout/`) | open; an interface change, to be worked through with the maintainer |
| **Fitting an open tensor.** The data space (packing, data preparation, fitting) carries no legs, and the oracle, the local model and the optimizers take no boundary arguments and work at boundary size 1. This is a limitation, not a precondition (`docs/tiers_and_preconditions.md`) | a capability of its own; not scheduled |
| **Sampling a piece of a base point.** The engine's store `G` and the apply value assume the piece contains the last site (question 4 of the note) | open |

## Small things the redesign left at the boundary

None is wrong; each is a place where the present behaviour was chosen with only vectors and open legs in view.

| What | Where it was noted |
|---|---|
| `x + s` for a scalar `s` has no clear meaning on a tensor with an open leg | the redesign's proposal |
| `concatenate` names a join of chains on `TuckerTensorTrain` and a direct sum on the weights classes | the same |
| A tensor's `allclose` and `to_vector` take no boundary arguments | slice 2a |
| The ambient transposes return a T3 that is meant with its legs open, and nothing in the object records that | slice 9 |
| On a uniform stack whose elements have open legs of different real lengths, `project_ambient` and `transport` with `None` raise | step 5b |
| With open legs, the data `y` and a full weight must have the legs' exact sizes; size 1 is not allowed there | slice 9 |
| A tangent's `squash_tails` takes a closing vector per frame, its `to_dense` one per tangent | step 5b |
| A tensor's `has_minimal_ranks()` on a wide leg answers for the leg closed with ones; a frame's raises | slice 10; `docs/boundary_legs.md` says so |
| An open leg runs as extra sample axes, so every sweep costs a factor `r0 · rd`; the alternative is a leg letter in each step's contraction | a Part 2 question: `IDEA_open_leg_leaves_for_part2.md` (this folder) |

The slices are those of the redesign's build notes,
`dev/archive/simplification_redesign_2026-12-14/design/build_notes.md`.

## What the build of tiers 1 and 2 expects to change

Noted by the implementer of slice 9: the starts of sweeps become sums (the apply seed's start is `seed · b_right`
plus a tilde partner); the partners need arguments with masks in the other basis; held chains need a conversion
under open legs; and the public tilde chains contract the legs they do not carry by the convention that the seed
carries both, which may want restating once partners exist.

## To look at here: should the engine take only a frame? (the maintainer, 2026-12-19)

Raised in the matcher arc, when the engine's entry was given types. Its `frame` argument has two forms, a manifold frame's four stores
`(D, U, L, R)` and a corewise point's two `(B, G)`, and the maintainer's first reading was that an argument whose type depends on the call is
"a code smell and typically mean[s] that one piece of code is trying to bundle things which should be kept separate".

The facts found: a corewise call is the same sampling variables at one particular frame. The redesign note of 2026-12-14 says "The corewise
frame `(B, G, G, G)` is `dπ` written as a frame, which is why the backend can take the point `(B, G)` in its place", and a check on
2026-12-19 (probe kind, ragged, wide end bonds) found the call on `(B, G)` and the call at the frame `(B, G, G, G)` with centers `(B, G)` and
the raw direction as coordinates bitwise equal for `z`, `mu`, `nu`, `eta`, `Jp`, `g`, `JtJp`, at the same cost. At that frame the two bases on
each edge coincide (`nu` is `nu_L`).

Decided for now (option C): the entry keeps the short form as a convenience and reads it as the frame it stands for, so every other argument
has one type. **To look at here (option B): the engine takes only a frame, and the corewise callers convert before calling.** Then the
engine's derived corewise graph and its facts of the call type could go; it would reverse the ruling that a name with a basis is refused on
a corewise call. His reason for looking at it in this arc: "we need to think about whether the environments have different meaning between
corewise and manifold, and this has bearing on the issue here."

Also noted then: the kind is the one dependence that is real. Entries is probing with one-hot vectors made from the index, so the index is
a different argument that shares the `sample` slot; a separate `index=` would change the engine's call and the batch.
