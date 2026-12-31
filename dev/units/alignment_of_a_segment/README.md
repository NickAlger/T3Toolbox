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

## How it came up

An older test gave an alignment step a frame with numbers in the new slots of its two end cores. Such a frame is not orthonormal, which the alignment allows: it makes the frame orthonormal first, and what matters is the span. The frontend step then returned a frame that
was not orthonormal (findings row 132 of U25, with the repair made within the limitation). The maintainer's reading: "the problem is that we need to pass a message out to an environment, not just ingest one from it".

## Related

`docs/boundary_legs.md` and `docs/segments.md` (the T3 of a tangent: a leg has two blocks because a neighbour's message has a part of order 1 and a part of order epsilon); `docs/contributor/boundary_internals.md`; U31 (`dev/units/closed_ends/`), which is about closed ends
in the sampling engine.
