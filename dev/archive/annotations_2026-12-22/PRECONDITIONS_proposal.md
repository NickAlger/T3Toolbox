# Preconditions, limitations and guarantees in the signatures: a proposal

_2026-12-21. The maintainer's idea; the details below are proposed and open unless marked agreed. To be designed in U2 and
built as its own unit right after (agreed)._

**Why (the maintainer).** Preconditions are implicit type information, from a small closed set. Written in the type, they are out
in the open; an agent that wants a new one has to change the function's type; and where each applies can be listed.

## Agreed

- Limitations are declared too, under their own word: left in the body, they would be the quiet way round the rule.
- One field, `properties=`, on arguments and returns alike (the maintainer: the matcher is a parser that makes sure everything fits;
  that it also checks our functions is incidental). On an argument it is what must hold, on a return what does hold, as a
  shape is. `limitations=` stays beside it. Returns state theirs from the start.
- The numbers are checked by a checker, not a parser: pass, or raise.
- A static check follows from it, as for `space=` (`flows` in `tests/_comment_checks.py`).
- **Orthogonality has two notations, each where it fits.** A whole T3 by its center, the one core every other core is orthogonal
  towards: `orthogonal(tt[d-1])` is left-orthogonal form, `orthogonal(tt[0])` right-orthogonal form, and the results of
  `t3_orthogonalize_relative_to_tt_core(x, i)` and `..._tucker_core(x, i)` are the others. One family of cores by its direction,
  on that family's own `Spec`: `down`, `left`, `right`, `up`. A frame is the second kind, and has no center: all `d` left cores are
  left-orthogonal (the maintainer). "Orthonormal frame" is then short for its four stores, each in its direction.
- **Two arguments at one frame share a letter**, as sizes do: `Spec(frame='F')` on a tangent says its frame is `F`, on a `T3Frame` that it
  is the frame `F`. `F` and `G` may be the same frame and do not have to be. A tangent with no `frame=` says nothing about it.
- **The backend spells out every shape; on the frontend the class and its frame's letter are enough** (the maintainer, 2026-12-21).
  In the backend there is no class to fall back on, and the `elm_shape`s let "a human mathematician who knows nothing about our
  library" see at a glance what is required; long lines are an accepted downside. On the frontend "the user can look at the
  documentation for the class with one click and learn the shapes".
  - On the frontend, arguments at different frames `F` and `G` have different ranks unless said otherwise. (Today a class's name alone
    always has the class's letters, so the matcher has to learn this.)
  - Shared between `F` and `G`: `d`, `N`, the stack `C` (the maintainer, firm) and, by default, `K` (he left it to the session).
  - Where a letter differs from the class's and matters, the shapes are written out, as now: `transport` (`Kv+Cv`), a sum of two T3s
    (`n_other[i]`). Fields `ranks=` and `stacks=` were considered and dropped: the `elm_shape`s say it already (the maintainer's question).
- **What belongs to one point shares a letter too**, `Spec(point='X')` beside `frame='F'`. It covers a silent wrong answer: the companion
  of a shared geometry (`shared_data=`), made at another point, gave results 7 % and 50 % off, and nothing checks it (finding S1, U15).
  Also: a base point that must represent a given T3 (`local_model(base_point=)`, checked); the frame and the centers of a base point; the
  `held` sampling variables, which belong to a sample too; singular-value weights, which belong to the cores `t3svd` returned.
- **A boundary leg of size 1 is said on the T3**, whose property it is (the maintainer), when the language can: with `sizes=`, later. A function
  of two T3s in different environments will need an open/closed tag for each; to be revisited with the graded boundary messages (U9).
- **One `Spec` may wrap the classes of both layers** where nothing differs between them; "if there is some small difference, it should be
  written out twice with the difference stated".
- **"Tied" is one word** for a point and for a vector; the class says which test. **A property of a frame is said once**, on the first
  argument at that frame.
- **The static check fails only on a contradiction**: "only fail if we are certain that the input is wrong. If there is uncertainty,
  let it pass" (the maintainer).
- **Numbers are real.** Complex ones are not supported, and are no question for this design: "a huge amount of work which we may
  or may not take up for a later release far in the future".
- **A property that is preserved**: `properties='minimal ranks if x'`, the result has it if `x` has it. First case: `MANIFOLD.retract`
  (131 of 131 random points; without minimal ranks 98 of 129 results were not minimal). Others, in prose today: the rank adjustment sweep and
  orthonormal Tucker cores, `resize` and tied factors. Not covered, and left in comments: a condition on two arguments (absorbing
  weights), and a property that changes on the way (`reverse`).
- Contingent properties are written with the guards of the language, `properties='orthogonal(tt[0]) if assume_orthogonal'`.
- The hand-written `_require_...` helpers go where the two checks can take them over without weakening anything; what is left is
  hoisted into the function bodies, as in the matcher arc.
- Work a function does itself is not a precondition: `MANIFOLD.inner` gauges its operands, so gauged coordinates are not one.

- **State everything that is known.** "The general idea is to include as much implicit type information as possible. If the system is
  blocking us from providing known type information because of other type information that is unknown, that is a problem" (the
  maintainer, on the return of `retract`).

- **`sizes=` waits** (the maintainer: "Let's drop sizes for the first pass. Maybe we will add it later. Keep it simple for this first
  version"). The idea, for later: `Spec(sizes='m[i] <= nD[i], q[0] = rL[0], q[d] = rR[d]')`, for facts about sizes that are not given
  exactly; comments beside signatures state about 200 (a rough search). Until then they stay comments, and a leg of size 1 stays a check
  in the code and a comment, or a `1` in a shape that is written out.

- **`limitations=` takes the same words as `properties=`, and is checked the same way** (the maintainer, 2026-12-22: "limitations are just a
  duplicate of the properties, except written as limitations to clearly distinguish them as properties required by the implementation,
  but not the mathematical function itself. In principle, the ideal library would have no uses of the limitations word; in practice it
  may have some, and we can find them easily and work on removing them at any time"). So it is of arguments only.

- **`squashed`** (the maintainer's word, 2026-12-22): both boundary legs have size 1, as `squash_tails` leaves them. Structural, read from
  shapes or masks. **No stack stays a shape with no `C`**, as a limitation too: written out without it, no word.

- **Built 2026-12-22**: `match_types` decides the structural words (`minimal ranks`, `prefix masks`, `squashed`) and the structure of a
  frame; `check_numerical_properties` the numbers; the suite asks every stated return for its properties (`tests/_properties.py`);
  the committed list is `tests/what_functions_ask.json`. The structural half of "tied" stayed where it was, in every mode, by hand: it
  depends on the geometry's sharing, which the matcher does not see.
- **The static check for contradictions is postponed** (the maintainer, 2026-12-22: "You can drop the static check for now. I think there is a
  way to make this work, but it is low priority. We may return to this idea for a later release"). What stood in the way: every word
  says something an object has, and none what it lacks, and `F` and `G` may be the same frame, so no two statements contradict each
  other with certainty.

- **Four rulings after the pilot of the audit** (the maintainer, 2026-12-22), in `AUDIT_BRIEF.md`, "Rulings": no function closes a wide leg without being asked
  ("No, absolutely not. This is a super firm no. This is exactly the kind of drift we are seeking to rectify"), with his two caveats; stacks broadcast
  only where declared `~C`; the backend states its needs about numbers ("even more important in the backend because they do not have the checks to rely
  on"); aligning a padded frame takes a frame of any ranks and returns a minimal one.

- **Boundary arguments state the environment; they do not command a squash** (the maintainer, 2026-12-22): "left_boundary is not a command to squash (discouraged),
  rather it is specifing data about the tensor network environment cannot be seen from the T3 alone (to the left of the left leg there is a
  vector of ones)". The pattern "is not discouraged going forward, and is in fact encouraged", but none are added in this arc.

- **Augmenting a point** (agreed with the maintainer, 2026-12-22; built the same day). What was called "padded" is called "augmented" ("extended tensor train" is another name of the T3; "embedded" would say that the point lies in the larger manifold):
  `T3BasePoint.augmented(x, new ranks)` is the same tensor, a degenerate point of the larger manifold. x's own frame stands in the leading slots of every store and
  orthonormal directions in the new ones; which directions is a choice, and the docstring says which. x is not reduced, whatever its ranks; the new
  ranks are at least x's (else refused: that is no extension); the boundary legs are not touched (that they must have size 1 today is a limitation). New
  ranks that no manifold has are lowered to the nearest, **with a warning** that names both ("the common use case is rank continuation, and people will often just
  uniformly increase the ranks 5->10->15"); the return states `minimal ranks`. The alignment likewise. "Padded" is left to zeros in arrays.
- Aligning takes a frame of any ranks; the docstrings that ask for the old point "at its minimal ranks" are wrong.

- **Different stacks** (agreed, 2026-12-22). A stack letter names what the stack is a collection of, and the signature decides what happens, never the sizes.
  Different kinds of things have different letters and the output has both (`W` and `C` give `W+C`). The same kind has one letter: equal sizes, matched one to
  one, never a product. The parts of one object have exactly one stack. One thing used for a whole stack is allowed where the type declares it, `~C`, and is
  visible in the call as an axis of size 1; no stack at all is refused there. To apply: `project_ambient`'s ambient tensor is `K+~C`, and one set of weights
  for a stack of T3s is `~C`.

## Proposed

- **Words from a closed list**, from what the code checks today: orthogonal, orthonormal frame, tied, minimal ranks, gauged.
- **Conditions on single values** (an index within its mode, a weight that is not zero, an entry that is finite): not properties in
  this sense; they stay checks in the body or caveats.
- **Unstacked is a shape with no `C`**, not a word.
- **The checker**: `check_properties(f, locals())`, the line after `match_types`, in the frontend and in safe mode only. It reads the
  same annotations; each word names the residual function the library already has; the message gives the residual and the
  tolerance. `match_types` cannot do it: it remembers results by shape.
- **A committed list** of every declared property of an argument and every limitation, with a test that fails when it changes.

## After stage 1: how the matcher and the checker divide the work (agreed 2026-12-21, to be built before stage 2)

_The masks half of this waits on the uniform notation, agreed 2026-12-21 (`uniform_notation_draft_2026-12-21.html`): the array's real shape, the
mode axis in it and no `len`; `real=` for the mask on each axis; `⊕` and `⊗`; a mask's name is `m` and the letter of the rank on the
ragged layer (`mn`, `mnA`, `mn_other`, `mrL`, `mm`)._

- The line is **how a thing is decided**, not what it says. `match_types` decides everything structural, in every mode, in the backend
  too: shapes, masks, legs, minimal ranks, the structural half of "same frame" and of "tied" (equal shapes in a group). The second
  function decides only what needs the numbers, in safe mode, in the frontend. Its name: `check_numerical_properties` (the maintainer).
- **Masks match when their patterns are equal**, slot by slot, not when their counts are (the maintainer). Checked on the library: in 2970
  comparisons of two masks under one letter, over nine test files, never one count with two patterns. Where a function moves the
  slots (the orthogonalizations of a T3 with gappy masks) its signature mostly gives the return a new letter; `ut3_pad_ranks` and
  `ufv_compact_frame`, which change only the storage, do not and will. So: one letter, one pattern.
  The index counts too: `r[i]` and `r[i+1]` are different bonds. Masks over `C` and over `K+C` are compared along the shared stack.
- The **count** matters for one object, not for matching two: minimal ranks, and a ragged T3 beside a uniform one.
- **Minimal ranks** is in the language (`properties='minimal ranks'`, with `if x`). On an argument the matcher checks it, in every mode; on
  a return the test suite does. No function asks for it now but the uniform optimizers' start.
- Reading the masks costs 1 to 3 µs a set (measured; their contents join the matcher's key). To settle: where the minimal-ranks arithmetic lives (`base` may not import `algebra`).

## `prefix masks`, one more word (the maintainer's idea, agreed 2026-12-22; to be added with the properties work, after the uniform notation)

A uniform object's real slots all come first on every edge. Structural, read from the masks: on an argument the matcher checks it in every
mode, on a return the test suite does. Mostly promised by outputs, "rarely if ever a requirement on function inputs" (the maintainer). Gaps are
ordinary: every sum makes them. Measured on 60 T3s with prefix masks and 60 with gaps (`tools/`: none; a loop over the methods):

| The result has prefix masks | Operations |
|---|---|
| always | `t3svd` (open legs too), `rank_adjustment_sweep`, `retract`, `base_point` with closed legs |
| `prefix masks if x` | `base_point` with open legs, `squash_tails`, `reverse`, `segment`, the single orthogonalizations |
| never | `x + y`, a tangent as a T3 |

The one function found that needs it on an input is the private sweep of the shared T3-SVD, for the end masks (its docstring, `ut3_svd.py`). The
word is of the whole object for now; `down_orthogonalize` makes only its Tucker masks prefixes, which it cannot say.

## One padding for each kind of edge, within one object (agreed 2026-12-21, after the probe for two paddings)

Within one object each kind of edge (`rL`, `rR`, `nD`, `nU`, `N`) has one padded width; different kinds are never compared. Two objects may be
padded differently wherever the function works that way, and then the second has letters of its own (`NZ`). Two arrays of one object that
disagree about the same edge are refused (the maintainer: "in many cases it is unintended and likely a bug"), also as raw arrays, where
some functions did not notice. A chain with bonds of mixed origin has its own letter: a point's cores, made from the frame and the
centers, have the bonds `rG[i] = rL[i]` for `i < d` and `rG[d] = rR[d]`.

## Difficulties to settle

1. **Unknown is not wrong.** A covector in a vector's slot is a conflict of two stated things. Here the usual case is that nothing
   is stated about the value. So the static check has three answers: guaranteed, contradicted, not known; only the second fails (agreed).
2. **Pressure outward.** If "not known" failed, the easy way to silence it would be to add the precondition to the caller, then to its
   callers: the spreading this is meant to stop.
3. **Objects forget.** `base_point(x)` guarantees an orthonormal frame, but `T3BasePoint` does not promise one (rightly: a
   property built into a class is imposed on every function). The check can follow a value within one body, not through an object
   that was passed in.
4. **Functions that preserve a property** (`reverse`, `stack_frame`, `to_jax`): a guarantee that holds if the input had it.
5. **What a contingent property is worth.** `assume_orthogonal` (`t3svd`) and `already_left_orthogonal` (`t3_orthogonal_representations`)
   are the two today. Found on 2026-12-21: nothing checked the second, and a false claim returned a frame that is not orthonormal; safe mode now
   checks both. The optimizers use neither: `ManifoldGeometryOps.base_point`
   always runs the full sweep on the point the retraction returned. Using the shortcut there keeps another basis of the same
   spaces, so trajectories change to rounding and frame-dependent numbers change more. The two flags are one idea under two names.
6. **The cost of checking a shortcut.** A check costs about a Gram product for each core, which eats part of what the shortcut saves.
   Safe mode pays it; unsafe mode and `jit` do not.

## First step

The plan of stage 1: `plan_stage1_2026-12-21.html`.


`manifold.py` alone (all the cases but `assume_orthogonal`), to see how the signatures read: drafted 2026-12-21,
`manifold_draft_2026-12-21.html`, with his decisions.
