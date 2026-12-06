# When to zero the padding of what a function returns

*Guidance for agents and human developers, not a set of rules.*

On the uniform layer an object is stored as padded arrays ("supercores") with boolean masks that mark the real
slots. The slots outside the masks are padding. A caller may hand us anything in the padding. This page is about
one recurring decision: **when a function hands an array back, should its padding be zeroed, or left as it came?**

There is no rule that settles this. "Junk in, clean out" was tried as a rule and over-reached several times. What
follows is a principle, a few questions, and worked cases. If the questions do not settle a case, say so and ask.

## First, two things that are easy to mix up

**Reading** and **returning** are separate.

- *Reading:* no real value may depend on what is in the padding. A sum, a norm, a dot product, a comparison or a
  solve that touches padded slots must select the real slots first (`where(mask, x, 0)`, never a multiply:
  `0 * inf` is `nan`). This one is close to absolute. The exception is a raw primitive that states "zero padding
  in" as a precondition in its docstring.
- *Returning:* what the padding of a returned array holds. This is the judgement call the rest of the page is
  about. Getting it "wrong" never changes a real value; it changes what a caller can rely on.

## The principle

**Be generous in what you accept and strict in what you produce.** Accept any padding. What a function *makes*
should come out clean, so that the next function, a bitwise comparison, or the next thousand iterations of a loop
never have to think about it.

The principle speaks about what a function *produces*. It says nothing about things a function was handed and is
only passing along. Zeroing those is not strictness; it is modifying something that was not ours to modify.

## Questions to ask

Ask them **for each piece of the output separately**. One returned object often has parts with different answers.

1. **Made or carried?** Did this function compute this piece (a transformer), or is it holding or passing along
   something it was given (a holder)? Lean: zero what was made; hand back what was carried exactly as it came, and
   as *the same object*, not an equal copy. One input's arrays rearranged (reshaped, sliced, stacked, put in
   another container) are carried. Entries of several inputs combined into a new structure are made, even if no
   arithmetic is done. Slots that were real in an input and are padding in a smaller result are made, too.
2. **What is the contract?** What does the caller expect to get back as "the same thing"? Look at the docstring,
   and at what the operation means. A projected tangent is still a tangent in the caller's tangent space. A
   retracted point is a new point. A rescaled tensor is a tensor that represents the rescaled values; nothing
   promises how it is represented.
3. **What breaks downstream, either way?** If we zero it: is the object compared by identity or bitwise somewhere
   (frames are), cached by value, or reused by the caller as the thing they gave? If we do not zero it: will the
   junk be carried from step to step, reach code that reads without masking, or make equal results compare
   unequal?
4. **What does zeroing cost here?** One selection per array is small, but it is not nothing. Weigh it against
   what the function itself does. If the function is expensive (a factorization, a sweep, an optimizer step), the
   selection is noise, and that is evidence for zeroing. If the function is a small helper that computes little
   (a reshape, a slice, a re-bundling), a full selection can cost as much as the function, and that is evidence
   against. Look past the function too: if everything a caller will do with the result is expensive, a selection
   when it is made is negligible, however cheap the making was. Cost is evidence to weigh with the other answers,
   not a verdict.
5. **Still unsure? Ask what a wrong choice would cost.**
   - *Nothing much:* no caller is hurt either way. Pick the cheaper option, say it is tentative, and move on. Do
     not add machinery to settle a case nobody will meet.
   - *A real problem for someone:* a wrong choice could break a caller's workflow, or some uses plainly call for
     zeroing and others for keeping the padding. Then let the caller decide: give the function the keyword
     `zero_padding=`, with the default set to the answer the questions above favour, and say in the docstring what
     each setting returns. Use this same keyword name wherever it is done.

When the questions disagree, questions 2 and 3 outweigh question 1. "This array passes through numerically
untouched" does not by itself make it carried (see the rescaling case below). Cost (question 4) tips a case that
the others leave open; it does not override a contract.

Cost never excuses a *read*: a real value must not depend on the padding however cheap the function is. Where
masking would cost too much for a low-level primitive, the answer is a stated precondition ("zero padding in"),
not an unmasked read.

## Worked cases

| Case | Decision | Reasoning |
|---|---|---|
| **Projecting a tangent** (`project`). A tangent bundles a frame with variations. | Variations: zero padding. Frame: the object that was given, untouched. | The variations are computed. The frame only rides along because the two are bundled; a caller who asks for a projection does not expect a new frame. Frames are compared by identity in many places, so a "cleaned" frame would be a different tangent space and the result would be useless to the caller. |
| **Retracting to a new point** (`retract`), and so the result of an optimizer. | Zero padding throughout. | Everything about the returned point is new. Left alone, the start's junk would ride through every iterate into the result. The step itself costs far more than one selection. |
| **Rescaling the coordinates of a tensor** (`ut3_unscale_coordinates`). Only the Tucker cores change numerically; the TT cores pass through. | Zero padding throughout, the TT cores included. | The two kinds of core are one unit: one tensor. The contract is "the returned tensor represents the rescaled tensor", not "these arrays come back". Nothing downstream depends on the TT arrays being the caller's. So this is a new object even though half of it was not recomputed. |
| **Building a tensor from a tangent** (`to_ut3`). The result is assembled from the frame and the variations. | Zero padding throughout. | Assembled from inputs is not the same as carried: the result is a new tensor that nobody handed us. |
| **Adding two tensors** (`x + y`), which places the operands' cores side by side in larger arrays. | Zero padding throughout. | A new tensor, assembled from two inputs. The concatenation is cheap, but nothing done with the sum is: tensors are not added over and over in a tight loop, because the ranks would blow up, and the rank control that follows costs far more than a selection. |
| **A model given the caller's frame** (`local_model(frame=F)`). | `model.frame` is `F` itself; the tangents the model returns are at `F`. | The model holds the frame for use. Handing back an equal copy would lose the identity that "same tangent space" checks rely on. |
| **A container of the caller's data** (a batch held by a model; taking a subset of a batch). | Hand the data back as it came. | A holder. Nothing is computed, and the caller's arrays are the caller's. |
| **A small helper that reshapes, slices or re-bundles** (for example taking one element out of a stack, or adding a stack axis). | Leave the padding as it came. | It carries its input in a new shape, and a selection would cost about as much as the helper does. Both answers point the same way. |
| **Creating a random object** (`randn` on the uniform layer). | Zero padding by default; `zero_padding=False` keeps the raw draw in the padding. | Everything is new, so the default is clean. But some callers want the padding filled on purpose (a test of junk handling), and getting it wrong would quietly empty such a test, so the caller may choose (question 5, second case). |
| **Comparing or measuring** (`corewise_equal`, `allclose`, norms, inner products). | Nothing with padding is returned; they read the real slots only. | This is the *reading* rule, not a zeroing decision. An object with `nan` in its padding equals itself. |
| **A guard that compares two frames.** | It may mask copies in order to compare; it never changes the frames. | Reading again. The guard's job is to answer a question, not to hand anything back. |
| **Borderline: an output that echoes an input back** (the sampling engine's echo of the caller's sample). | Carried in principle. Today it is a zeroed copy on the uniform layer, and that is left as it is, tentatively. | Nothing in the library uses the echo, and nothing breaks either way. Question 5, first case: a wrong choice costs nobody anything, so no keyword and no machinery; revisit if it ever matters. |

## When you change what a function zeroes

- Say it in the docstring in one clause ("at `v`'s frame, the same object"; "a new point: zero padding").
- Look for tests that used the old behaviour as their source of junk. A test of junk handling should make its junk
  explicitly; one that relied on a constructor's leftover padding will keep passing after the change and test
  nothing.
- If the function is on the uniform sampling surface, it has a row in `tests/test_junk_coverage.py`; a row can
  check both "this padding is zero" and "this piece is the given object".

## When it is not clear

Write down the pieces of the output, answer the questions for each, and say where they disagree. Then ask.
Record the answer with how firmly it is held; an answer given tentatively is not a precedent.

Some cases are borderline, and two careful readers of this page may decide them differently (adding two tangents
is one: the sum is made, which leans to zeroing; it is a cheap entry-by-entry operation used inside solver loops,
which leans against). Either answer is acceptable there. Say which you chose and why; do not look for a rule that
forces one.
