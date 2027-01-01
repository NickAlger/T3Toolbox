# U33. The alignment of a segment in an environment (a candidate)

**State.** A candidate, noted on 2026-12-30. Not sized and not planned. Nothing here blocks anything. Since 2027-01-01 the backend of both layers aligns a segment whose environment stands still, wide legs included (`fv_align_frame`, `ufv_align_frame`, "The
environment"). What is left of this unit: segments that are aligned at the same time, and the frontends, which take legs of size 1. The text below is from before that.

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

## What a piece needs from its neighbours (tried on 2026-12-31)

An alignment step of a piece that is cut from a chain is the step of the whole chain there, if the piece is told what its neighbours found at the cut. Without that the new vectors of the end cores on the cut are wrong. Each side
sends one pair of small matrices in each of the two passes of the step (`backend/algebra/augmented_frames.py`, `_align_step`), the same that the sweeps hand on at every bond inside a chain:

| Pass | Across the cut, to the left | Across the cut, to the right |
|---|---|---|
| first, the far sides | `x, s` of the left vectors: what the tangent has beyond the bond | `x, s` of the right vectors |
| second, the new vectors | `f, z` of the right vectors: the present vectors and the tangent in the new basis | `f, z` of the left vectors |

`cut_chain.py`, beside this page (it runs on the step as it was at commit `65d004dc4`), does a step on a chain of five modes and on two pieces of it, cut at each of the four bonds, at the same ranks and with lower ones. The results are equal to the last bit. The bodies of the sweeps are the
library's, unchanged: a sweep starts from the message, where in `_align_step` it starts from zeros and identities (`end` there). Those say that the environment stands still.

Two things follow. Both pieces finish the first pass before either begins the second, so a step for pieces is two functions, one for each pass. And an environment that varies adds directions on the far side of every edge, so a piece has a
use for more vectors than it has in a still one; the rule for the oversampled ranks (`_oversampled_frame_ranks`) does not count them. Nothing in the library aligns pieces today.

## A proposal, not a settled design: every object fits its environment, widths included (2026-12-31)

**The issue.** On the uniform layer a width is part of an object's type (`CLAUDE.md`, "Ragged and uniform"): a function gives back the widths it was given, and objects that are joined or stacked are stored at one set of widths. Functions of two objects are not yet held to this. Where an axis of one is summed against an axis of the other at different widths, the library puts a rectangular identity between them: slot `k` goes with slot `k`, and the slots that only the wider one stores are not real. So do `inner` and `allclose` of two T3s (the mode axis; an open leg), the projection of a T3 onto a tangent space (the mode axis; an open leg), `transport`, the `base_point=` of `local_model`, and the start frame of a fit. The check behind them is `ut3_masking.ut3_require_same_slots`.

**The proposal.** No function compares one object's leg with another's. Each object stands in an environment, and a leg of the environment is one socket: one width and one set of real slots. A frame's `left[0]` fits that socket, and so does the left leg of a T3 that is projected onto the frame's tangent space; that their widths are equal follows, and is not a rule about frames and T3s. Likewise two T3s paired by an inner product share the mode axis, at one width `N`, and two that are joined share the bond between them, at one `r`. The two ways of attaching a T3 then say two different things:

- `'open'`: the same environment, so the same socket. Another width is refused, with a pointer to `widened`.
- a boundary matrix: the environment of this object is related to the other's by this map. That is the honest description of the chain of a tangent, whose legs have two blocks, and it has two widths by its type.

In signatures this is the rule the argument check already enforces, one letter and one size: the leniency lives where a signature has two letters (`Nx`, `Ny`; `rx`, `ry`) and the body reconciles them.

**An example.** `x` has TT ranks `(1, 2, 2, 1)` and is stored at `r = 2`; `y`, of the same shape, has `(1, 4, 4, 1)` and is stored at `r = 4`. Both have boundary legs of rank 1. On the uniform layer a leg is as wide as the bonds, so a vector that closes `x` is 2 long and one that closes `y` is 4 long: as stored, the two are not in one environment, and nobody who holds an environment could close both. Projecting `y` onto the tangent space at `x` is therefore refused, and widening `x` (and with it its frame) to `r = 4` is what puts the two in one environment. Today the library pairs slot 0 with slot 0 and gives the projection.

**What it costs, and why.** These are properties of the uniform container, not faults of the rule; both would go if a leg had a width of its own, the direction of U31 (`dev/units/closed_ends/`).

| | What | What it means |
|---|---|---|
| A | A leg has the width of the bonds | The same environment means the same `r` for two whole objects, also where both legs have rank 1, as in the example: the frame of a point of rank 2 is stored at width 4 to take a tensor of rank 4. The lenient code widens inside, so nothing gets slower; the storage is the caller's to see |
| B | A uniform T3 has one `r` for both legs | It fits only an environment whose two sockets have one width. A frame, with `rL` and `rR`, is more general there. Every frame the library makes has `rL = rR` since the width rule |
| C | An augmented frame is wider than the point it came from | `augmented_base_point` returns a frame of the old width plus a new block, so the old point is no longer in the environment of its own augmented base point: one goes on with the point of the new object, or widens the old one first. The `augmented_start` of the fitting layer already keeps the widths and asks that the target ranks fit; the frontend default would be worth a look |
| D | No matrix argument | `allclose`, `transport` and `base_point=` can only be given objects of one environment; there is no way to state a map between two |

**A gain.** The width part of the check is read from shapes, so it also holds for traced masks, whose values the present check cannot read.

**A trial.** On 2026-12-31, with every such leg strict, 310 tests of `tests/uniform/` failed, because they draw their operands at different widths on purpose: about 73 for a T3 with a T3, 52 for a T3 with a frame, 150 for a frame with a frame or with a point. Older tests and some docs passages come on top. Nothing is numerically wrong today. Doing a part (say `inner` alone) would leave a rule that holds in one function and not in the next. The two attempts are kept beside this page, as patches against `7c39d53a8`: `widths_that_meet/all_legs_strict.patch` (the library alone) and `widths_that_meet/t3_with_t3_partial.patch` (the first group, with two test files, not finished).

## How it came up

An older test gave an alignment step a frame with numbers in the new slots of its two end cores. Such a frame is not orthonormal, which the alignment allows: it makes the frame orthonormal first, and what matters is the span. The frontend step then returned a frame that
was not orthonormal (findings row 132 of U25, with the repair made within the limitation). The maintainer's reading: "the problem is that we need to pass a message out to an environment, not just ingest one from it".

## Related

`docs/boundary_legs.md` and `docs/segments.md` (the T3 of a tangent: a leg has two blocks because a neighbour's message has a part of order 1 and a part of order epsilon); `docs/contributor/boundary_internals.md`; U31 (`dev/units/closed_ends/`), which is about closed ends
in the sampling engine.
