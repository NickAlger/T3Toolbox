# U33. The alignment of a segment in an environment (a candidate)

**State.** A candidate, noted on 2026-12-30 while the tests of U25 were gone through. Not sized and not planned. Nothing here blocks anything.

## What it is

The aligned augmented frame (`docs/aligned_augmented_frame.md`) is defined for a whole chain with closed ends: it is a stated limitation that the boundary legs have size 1. This unit would lift that: align a frame that is a segment in an environment, with wide legs, so
that a piece cut from a chain can be aligned as the chain is.

## Why it is not a small change

The two end cores of a frame, `left[d-1]` and `right[0]`, are what a segment sends out to its neighbours. Cut a tangent in two and `v = v1 R2 + L1 v2`: `L1`, the chain of left cores of piece 1, is what piece 1 sends to the right, and `R2` what piece 2 sends to the left;
each ends in an end core. Everything else in a frame serves the tangents of the piece itself.

The alignment projects a hint onto the tangent space with the environment fixed. Such tangents contain no end core. So a step takes in what the environment gives, which for legs of size 1 is nothing, and has no information about what the piece should send out. Its
rule for the end cores (they come out as the old frame's, as unit vectors) is the only one available under the limitation, and is not a consequence of the method.

The test of a design at a boundary is to cut the chain in two (`CLAUDE.md`, "Connecting cores and subnetworks"). Cut an augmented frame at an interior bond: the left piece's last left core is an ordinary interior core of the whole, whose outer leg is the cut bond, with new
directions that the alignment of the whole does choose. So for a piece, the end cores have to be aligned like any other core, and that needs what the neighbour sends across the cut: messages passed out and taken in, where today there are none.

## An idea: the messages that go out (the maintainer, 2026-12-31)

The object is the span of the frame; the frame is a means of computing with it. Making a frame orthonormal changes the basis on every bond, and inside the chain each change is taken up by the neighbouring core. At the two legs there is no neighbour, so the change has to leave the chain as a message. Let `(a, a') M(H) ... M(H) (b', b)` be a tangent in the frame as given, with `M` the two-block cores of its chain. After the frame is made orthonormal the same tangent is `(a, a') X M(H) ... M(H) Y (b', b)`, with `X` and `Y` the outgoing messages.

The sweeps already compute them and drop them. The left sweep factors `L[i] = Q[i] B[i+1]` and passes `B` to the right; the last one, `B[d]`, has no core to go into. Likewise `E[0]` of the right sweep at the left leg. So `X = diag(I, E[0])` and `Y = diag(B[d], I)`: the legs on which messages come in, `rL[0]` and `rR[d]`, are not touched. Over the passes of an alignment the messages multiply.

This passes the test of the cut: the message that leaves the left piece at a bond is what the first core of the right piece takes in, which is the sweep itself, cut there. Legs of size 1 do not remove the question, since a message is then a number; in a chain closed with fixed vectors it is harmless because `b'` and `a'` do not exist. For the span alone an invertible message changes nothing; it matters where a particular tangent, or a variation of the environment, has to be carried across.

Not worked out: whether the alignment's own step needs the incoming messages of the neighbours to choose the new directions of the end cores.

## How it came up

An older test gave an alignment step a frame with numbers in the new slots of its two end cores. Such a frame is not orthonormal, which the alignment allows: it makes the frame orthonormal first, and what matters is the span. The frontend step then returned a frame that
was not orthonormal (findings row 132 of U25, with the repair made within the limitation). The maintainer's reading: "the problem is that we need to pass a message out to an environment, not just ingest one from it".

## Related

`docs/boundary_legs.md` and `docs/segments.md` (the T3 of a tangent: a leg has two blocks because a neighbour's message has a part of order 1 and a part of order epsilon); `docs/contributor/boundary_internals.md`; U31 (`dev/units/closed_ends/`), which is about closed ends
in the sampling engine.
