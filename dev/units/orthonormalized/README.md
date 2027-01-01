# U35. `orthonormalized`: to be investigated

**State.** Noted on 2026-12-31, for after U25. The maintainer: "Orthonormalized has many problems." Not sized, and nothing here is a design. Nothing blocks on it.

## What it is about

`orthonormalized` of a frame, a base point, a tangent and a covector (ragged `fv_orthonormalized`, uniform `ufv_orthonormalized`; added on 2026-12-30 in `5e05c206f`): the same span with an orthonormal frame, and the coordinates carried over. The alignment of an augmented frame calls it first, so that the alignment takes any old frame.

## What is known so far, as material and not as findings to act on

**Since 2026-12-31** the ragged `fv_orthonormalized` has no `old_ranks=` and returns the messages `B[d]`, `E[0]`; the points below hold of the uniform function.

- With `old_ranks=` (ragged) or `split=` (uniform), which only the alignment step passes, it zeroes the part of the two end cores `left[d-1]` and `right[0]` that old vectors have in the new slots, before it makes the frame orthonormal (`_end_core_in_old_slots`, `3424ac6b2`). So the function changes the frame it is given, for one caller. Measured on 2026-12-31: the tangent's tensor is the same either way; the direction of the chain of left cores, which is what a segment sends to its neighbour, is kept without `old_ranks` and not with it (cosine 0.81 in one example). The library's own augmented frames have zeros there, so the input is one a user makes.
- The change of basis at a boundary leg has nowhere to go inside the chain. The sweeps compute the remainders `B[d]` and `E[0]` and drop them. See the proposal on outgoing messages in `dev/units/alignment_of_a_segment/README.md` (U33).
- Where a store has more vectors than can be orthonormal, its last real slots become padding.
- Its docstring says what it does in several paragraphs with exceptions, which is the sign the maintainer named for a function whose behaviour is defined by its code.

## Read first

`docs/aligned_augmented_frame.md`; `docs/segments.md`; the U33 page; `tests/uniform/test_backend_frame_orthonormalized.py`, `tests/uniform/test_frame_orthonormalized.py`.
