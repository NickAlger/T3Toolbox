# U30. The stacks `K` and `C`: another look from first principles

Noted 2026-12-29, not started. A unit with the maintainer: work out from the mathematics what a stack of vectors (`K`) and a stack of frames (`C`) are, which operations may regroup axes between the two, and what each stacking function means. Then check the library against that.

## Why

Two findings of the same day sat in this territory (while the tests of `t3toolbox/uniform/` were being written anew, U25), and each time the maintainer's picture of the operation and what the library does did not line up.

**An observation of the maintainer's, 2026-12-29 (not a decision).** On stacking tangents: "Something feels off about this, but I can't put my finger on it." And when the second came up: "this is another K+C stacking issue. There may be more here. ... I think the current architecture of K+C stacking needs another look from first principles." His picture of stacking tangents that day: many tangents at one frame, giving `K1 + K2 + C` with the frame shared; the frontend checks that the frames are one and the backend takes the coordinates and one frame. Pieces at different frames he called outside what he has thought through: "I think it should probably error because I do not know what it means." He said this before it was pointed out that the library has a second function for that case; after that he asked for the narrow repair and this note.

So nothing here is settled beyond the two narrow repairs below. They were made so that the functions are right as they stand, not as a ruling on the design.

## What the library does today

The order of the leading axes is `W + K + C` everywhere: `C`, the stack of base points, is on every core of a frame and on the coordinates; `K`, the stack of vectors at each base point, is on the coordinates only; `W` is the stack of samples.

| Operation | What goes in | What comes out | State |
|---|---|---|---|
| `stack_tangents` (ragged method; the uniform layer has its twin) | a tree of tangents at one frame, each with stack `K` | one frame, coordinates `K_new + K + C` | the frontend checks that the frames are one; the backend takes the coordinates only. This is the maintainer's picture |
| `stack_frame` of tangents and cotangents, `stack` of base points and of frames | a tree of pieces at different frames | frames `C_new + C`, coordinates and centers `K + C_new + C` | pieces that already have a frame stack got the new axes of their coordinates after `C` (finding 72); repaired 2026-12-29 (`ec81720b5`) so that the coordinates follow the frames |
| `unstack_tangents`, `unstack_frame`, `unstack` | the object | the tree | the inverses of the above |
| `transport(v, frame)` | vectors with stack `K_G` at old frames with stack `C_G`; new frames with stack `C` | `K + C = K_G + C_G` | it raised when `C` is longer than `C_G` (finding 21); by the maintainer's word of 2026-12-29 the signature is narrowed to old frames whose stack ends with the new frames', as a limitation |

**The two layers differ in `transport` now.** The ragged `MANIFOLD.transport` gives the right result when the new frames' stack is longer than the old frames' (checked against a dense projection for `K_G, C_G, C` = `(2,), (), (2,)`; `(2,), (3,), (2, 3)`; `(4, 2), (), (2,)`), and so does the ragged shared one; they were left as they are. The uniform ones failed there and now refuse it. The ragged function also takes an old stack axis of size 1 against a longer new one (`C_G = (1,)`, `C = (3,)` gives a stack of 3), which the uniform layer refuses. Whether these are meant is part of this unit.

Standing beside these, from the same day (findings 55 and 65): a stack is an array-shaped tree of objects, so there is no empty stack of objects (decided, to be built in every class of both layers); that this is for `C` and `K` and not for the samples `W`, and that `unstack` at a stack `(1,)` gives a tuple of one, he called "OK for now" and undecided.

## Things to think with

- **What does an object with stacks `K` and `C` stand for?** A family, indexed by `C`, of frames, with `K` vectors at each. Then `K` and `C` are not two blocks of one stack: an axis of `C` changes the space, an axis of `K` does not.
- **Some functions move an axis from one block to the other.** `transport` to fewer new frames turns leading axes of `C_G` into axes of `K` (vectors from several old frames arrive in one new space). `stack_frame` puts a new axis into `C`; `stack_tangents` into `K`. Is each of these one operation with a clear meaning, or a convenience that should be spelled out by the caller?
- **Pairing or all pairs.** When two stacked things meet (vectors and new frames in `transport`, two vectors in an inner product), are elements paired, or does every element meet every other? The signatures say paired, through one shared letter. Is that what a caller expects in each case?
- **Pieces at different frames.** Stacking them is the same act as stacking frames or base points, and it is how a batch over base points is built. Is that reason enough for it to be one function with the stacking of vectors at one frame's sibling, or are they different things that happen to share a word?
- **The relation to the tree.** If a stack is a tree of objects, what is the tree of an object with both `K` and `C`: a tree of trees, with `C` outside and `K` inside? The storage has `K` outside `C`.

## Where to read

`docs/batching_and_stacking.md` ("Start here" is the one-screen model); the project guide, "Batch axes"; findings 21, 55, 65 and 72 in `dev/units/uniform_masks/tests/findings.md`; the tests that state what the stacking functions do, `tests/uniform/test_frame_stacks.py` and its backend file; `tests/uniform/test_project_ambient_transport.py` for `transport`.
