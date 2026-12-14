# Answers to the zeroing validation cases

Written from `docs/contributor/padding_zeroing_guidelines.md` and `dev/zeroing_validation/CASES.md` only.

- **Case 1. Adding two tangents.** Frame: *the same object that was given* (`p`'s frame). Variations: *zero it*.
  The variations are computed (Q1: made), and the result is a tangent at the caller's frame, so the frame rides
  along as in the `project` worked case (Q1, Q2; Q3: frames are compared by identity). Q3 also favours zeroing the
  variations: inside an iterative solver, junk in one operand would otherwise be carried through every iterate. Q4
  points the other way, because a full selection costs about as much as an entrywise sum. But the page says cost
  only "tips a case that the others leave open", and Q1 and Q3 do not leave this one open.
  *Lean.* If cost in the solver's hot loop turned out to matter, I would ask whether the selection can be fused
  with the sum (so that it costs nothing extra), before falling back to Q5.

- **Case 2. `frame(x)`, Euclidean geometry.** The frame's arrays: *leave them as they came*, and use `x`'s own
  arrays where the frame's layout allows it.
  Nothing is computed. The function re-bundles `x`'s arrays into another layout, which is the "small helper that
  re-bundles" case (Q1: carried; Q4: a selection would cost as much as the function). Two other worked cases pull
  the other way, though: "assembled from inputs is not the same as carried" (`to_ut3`), and "passes through
  numerically untouched does not by itself make it carried" (rescaling). Also, the result is a new kind of object
  that the caller did not hand us. Q3 does not settle it. A frame comparison masks its copies (the frame-guard
  worked case), so junk does not make equal frames compare unequal. And a retraction zeroes the next point anyway,
  so junk from `x0` lasts at most one step. So I fell back on Q5, first case: a wrong choice costs nothing much,
  so take the cheaper option (leave it) and mark it as tentative.
  *Unsure.* I would leave the padding and record the decision as tentative. I would ask whether anything compares
  a Euclidean frame bitwise without masking, or keeps one across many iterations.

- **Case 3. `frame(x)`, manifold geometry.** The frame's arrays: *zero them*.
  The frame is computed by SVD sweeps and is a new object (Q1: made; Q2: an orthogonalized frame is not `x`'s
  arrays). Q3: frames are compared bitwise and by identity, and junk would make equal frames differ. Q4: one
  selection is noise next to the SVD sweeps. (The sweeps themselves must read only the real slots of `x`.)
  *Sure.*

- **Case 4. `transport(p, new_frame)`.** Frame of the result: *the same object that was given* (`new_frame`).
  Variations: *zero them*.
  This is the `project` worked case: the variations are computed by a projection (Q1: made), and the caller asked
  for a tangent in the space they named, so `new_frame` must come back as itself (Q2; Q3: identity checks).
  `p`'s frame is not part of the output.
  *Sure.*

- **Case 5. `unstack(x)`.** Each of the `k` returned objects: *leave it as it came* (slices of the input,
  padding untouched).
  This is the worked case "taking one element out of a stack": the function carries its input in a new shape
  (Q1), and a selection would cost as much as the slicing (Q4). If `x` is a tangent whose stack is on the
  variations only, each returned tangent should hold the given frame object itself (Q1). If the frame is stacked
  too, its slices are necessarily new objects. That is not a zeroing question.
  *Sure.*

- **Case 6. `truncate(x, tol)`.** New tensor: *zero it*. Singular values (if they are returned as padded
  arrays): *zero them*.
  Both are computed, and the tensor is a new one (Q1: made; Q2: like `retract`, a new object). Q4: the SVDs dwarf
  a selection. Note that the padding of the lower-rank result includes slots that were real in `x`. Those must
  be zeroed too, not left holding `x`'s old values. Any reader of the singular values still has to mask them (the
  reading rule), for example before taking a reciprocal.
  *Sure* for the tensor. *Lean* for the singular values, only because I do not know whether they are returned in
  padded form at all; if they are not, it is not a zeroing question.

- **Case 7. `x + y` for two uniform tensors.** The result's core arrays: *zero their padding*. That includes the
  junk that the operands' padding would bring into the gaps of the concatenation.
  The result is a new tensor that nobody handed us: "assembled from inputs is not the same as carried" (the
  `to_ut3` case, Q1). The contract is "represents `x + y`", and nothing promises how it is represented (Q2, as
  in the rescaling case). Q3: sums are often repeated in loops, so the junk would accumulate and make equal sums
  compare unequal. Q4 is evidence against, since a selection costs about as much as the concatenation, but it
  does not override Q1 to Q3.
  *Lean.* The doubt is whether a cheap concatenation counts as the "re-bundling" small helper of Q4. I read it as
  not, because the result is a different tensor, not one of the inputs in a new shape.

- **Case 8. `orthogonality_residual(frame)`.** Not a zeroing question: the returned numbers (one per stack
  element) have no padding.
  This is the reading rule. Each residual must be computed from the real slots only (select with `where`, never
  multiply by the mask), and the frame must not be changed (the frame-guard and "comparing or measuring" worked
  cases).
  *Sure.*

- **Case 9. `stack_tangents([p1, p2, p3])`.** Frame: *the same object that was given* (`p1`'s frame).
  Variations: *leave them as they came* (the operands' arrays stacked along a new axis, padding untouched).
  The variations are not computed. They are the caller's three tangents in a new shape, which is the worked case
  "adding a stack axis" (Q1: carried; Q4: a selection would cost as much as the stacking). The frame rides along
  and must keep its identity (Q2, Q3).
  *Sure* for the frame. *Sure* for the variations, given the worked case.

## Where the guidance was not enough

- **Cheap functions that compute something (cases 1 and 7).** Q4 says "If the function is a small helper that
  computes little (a reshape, a slice, a re-bundling), a full selection can cost as much as the function, and that
  is evidence against." An entrywise sum and a concatenation both "compute little", but they are not in the list.
  The ordering rule ("Cost (question 4) tips a case that the others leave open; it does not override a contract")
  settled both cases for zeroing. Only because I judged that Q1 and Q3 do not leave them open, though, and I am
  not sure that is the intended reading. In case 1 the docstring contract (Q2) says nothing about the padding of
  the variations. The page also does not say how "called many times inside iterative solvers" weighs: under Q3
  (junk carried from step to step, which favours zeroing) or under Q4 (a cost paid in a hot loop, which argues
  against). Q4 only asks for cost relative to the function ("Weigh it against what the function itself does"),
  not for absolute cost in a loop.

- **Re-bundling into a different kind of object (case 2).** Three worked cases pull different ways, and the page
  does not say which governs. "It carries its input in a new shape" (the small helper) points to leaving it.
  "Assembled from inputs is not the same as carried: the result is a new tensor that nobody handed us" (`to_ut3`)
  and "'This array passes through numerically untouched' does not by itself make it carried" (rescaling) point to
  zeroing. Where is the line between "assembled" and "re-bundled"? I had to guess: "assembled" means entries from
  different inputs are combined into one new structure, and "re-bundled" means one input's arrays are rearranged.
  I ended on Q5's first case. The page is also clear that a frame we were *given* must not be touched, but it
  does not say whether a frame we *produce* needs clean padding because frames are compared bitwise.

- **Which object, when two operands share a frame (cases 1 and 9).** "Hand back what was carried exactly as it
  came, and as *the same object*" does not say which object to return when the operands' frames are numerically
  equal but different objects. I chose the first operand's frame.

- **Stale real values (case 6).** The page speaks of padding as junk "a caller may hand us". It does not mention
  slots that were real in the input and become padding in a lower-rank output. "Made, so zero" covers them, but a
  short note would remove the doubt.

Otherwise the page was clear. Cases 3, 4, 5, 8 and 9 followed directly from a worked case or from the reading rule.
