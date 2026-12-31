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

## A proposal, not a settled design: widths that meet are equal (2026-12-31)

**The issue.** On the uniform layer a width is part of an object's type (`CLAUDE.md`, "Ragged and uniform"): a function gives back the widths it was given, and objects that are joined or stacked are stored at one set of widths. Functions of two objects are not yet held to this. Where an axis of one meets an axis of the other at different widths, the library puts a rectangular identity between them: slot `k` meets slot `k`, and the slots that only the wider one stores are not real. So do `inner` and `allclose` of two T3s (the mode axis; an open leg), the projection of a T3 onto a tangent space (the mode axis; an open leg against `left[0]` and `right[d]` of the frame), `transport`, the `base_point=` of `local_model`, and the start frame of a fit. The check behind them is `ut3_masking.ut3_require_same_slots`.

**The proposal.** Widths that meet are equal: where two axes are contracted slot with slot, or stand for one leg of one environment, they are stored at one width, and anything else is refused with a pointer to `widened`. Two T3s that are joined have one `r`; two that are paired by an inner product meet on the mode axis and have one `N`. It is the rule of an einsum, one letter and one size, and it has a definition that needs no judgement: two axes meet if they carry the same letter in the function's signature, which the argument check already enforces. The leniency lives where a signature has two letters (`Nx`, `Ny`; `rx`, `ry`) and the body reconciles them.

**What to think through before building it.**

| | Issue | What it means |
|---|---|---|
| A | Widths belong to an object, not to an edge | A uniform T3 has one `r` for all bonds and both legs, so equal at one leg means equal everywhere: the narrower object is widened as a whole. The lenient code does that widening inside, so nothing gets slower. Where a function takes a boundary matrix (`inner`, the projection) there is a cheap explicit way: `'open'` is the square identity, and for two widths the caller gives the rectangular one. `allclose`, `transport` and `base_point=` have no matrix |
| B | A frame has `rL` and `rR`, a T3 one `r` | An open T3 meets `left[0]` on one side and `right[d]` on the other, so it can be attached only to a frame with `rL = rR = r`. Every frame the library makes has that since the width rule; one built by hand would be widened, or attached by matrices |
| C | An augmented frame is wider than the point it came from | `augmented_base_point` returns a frame of the old width plus a new block, and a leg is as wide as the bonds. The old point then no longer pairs with its own augmented base point: one goes on with the point of the new object, or widens the old one first. The `augmented_start` of the fitting layer already keeps the widths and asks that the target ranks fit; the frontend default would be worth a look |
| D | A gain | The width part of the check is read from shapes, so it also holds for traced masks, whose values the present check cannot read |
| E | The cost | Tried on 2026-12-31: with every such leg strict, 310 tests of `tests/uniform/` fail, because they draw their operands at different widths on purpose: about 73 for a T3 with a T3, 52 for a T3 with a frame, 150 for a frame with a frame or with a point. Older tests and some docs passages come on top. Nothing is numerically wrong today |

Doing a part of it (say `inner` alone) would leave a rule that holds in one function and not in the next, which is less predictable than either state. The two attempts are kept beside this page, as patches against `7c39d53a8`: `widths_that_meet/all_legs_strict.patch` (the library alone) and `widths_that_meet/t3_with_t3_partial.patch` (the first group, with two test files, not finished).

## How it came up

An older test gave an alignment step a frame with numbers in the new slots of its two end cores. Such a frame is not orthonormal, which the alignment allows: it makes the frame orthonormal first, and what matters is the span. The frontend step then returned a frame that
was not orthonormal (findings row 132 of U25, with the repair made within the limitation). The maintainer's reading: "the problem is that we need to pass a message out to an environment, not just ingest one from it".

## Related

`docs/boundary_legs.md` and `docs/segments.md` (the T3 of a tangent: a leg has two blocks because a neighbour's message has a part of order 1 and a part of order epsilon); `docs/contributor/boundary_internals.md`; U31 (`dev/units/closed_ends/`), which is about closed ends
in the sampling engine.
