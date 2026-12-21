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
- Work a function does itself is not a precondition: `MANIFOLD.inner` gauges its operands, so gauged coordinates are not one.

## Proposed

- **Words from a closed list**, from what the code checks today: orthogonal, orthonormal frame, tied, minimal ranks, gauged.
- **Relations are letters**, as sizes are: two tangents "at `F`" (29 call sites). A base point that represents a given T3 (fitting) is
  the other relation.
- **Shapes stay in the shape**: unstacked is a shape with no `C`; a boundary leg of size 1 needs `r[0]=1`, a small gap in the language.
- **The checker**: `check_properties(f, locals())`, the line after `match_types`, in the frontend and in safe mode only. It reads the
  same annotations; each word names the residual function the library already has; the message gives the residual and the
  tolerance. `match_types` cannot do it: it remembers results by shape.
- **Orthogonality of a T3 is given by its center**, the one core that is not orthogonal, every other core being orthogonal towards it:
  `orthogonal(tt[d-1])` is left-orthogonal form, `orthogonal(tt[0])` right-orthogonal form, and `t3_orthogonalize_relative_to_tt_core(x, i)`
  and `..._tucker_core(x, i)` return the others. Where only one family of cores is orthogonal, the word stands on that family's own
  `Spec` (`down` on the Tucker cores; `left`, `right`, `up` on the TT cores). A frame has no center: `orthonormal frame` is its own word.
- **Contingent properties** use the guards of the language: `properties='orthogonal(tt[0]) if assume_orthogonal'`.
- **A committed list** of every declared property of an argument and every limitation, with a test that fails when it changes.

## Difficulties to settle

1. **Unknown is not wrong.** A covector in a vector's slot is a conflict of two stated things. Here the usual case is that nothing
   is stated about the value. So the static check has three answers: guaranteed, contradicted, not known; and "not known" is a
   list to read, not a failure.
2. **Pressure outward.** If "not known" failed, the easy way to silence it would be to add the precondition to the caller, then to its
   callers: the spreading this is meant to stop.
3. **Objects forget.** `base_point(x)` guarantees an orthonormal frame, but `T3BasePoint` does not promise one (rightly: a
   property built into a class is imposed on every function). The check can follow a value within one body, not through an object
   that was passed in.
4. **Functions that preserve a property** (`reverse`, `stack_frame`, `to_jax`): a guarantee that holds if the input had it.
5. **What a contingent property is worth.** `assume_orthogonal` (`t3svd`) and `already_left_orthogonal` (`t3_orthogonal_representations`)
   are the two today. Found on 2026-12-21: safe mode checks the first; nothing checks the second, and a false claim returns a frame
   that is not orthonormal (ragged: run; uniform: accepted too). The optimizers use neither: `ManifoldGeometryOps.base_point`
   always runs the full sweep on the point the retraction returned. Using the shortcut there keeps another basis of the same
   spaces, so trajectories change to rounding and frame-dependent numbers change more. The two flags are one idea under two names.
6. **The cost of checking a shortcut.** A check costs about a Gram product for each core, which eats part of what the shortcut saves.
   Safe mode pays it; unsafe mode and `jit` do not.

## First step

`manifold.py` alone (all the cases but `assume_orthogonal`), to see how the signatures read.
