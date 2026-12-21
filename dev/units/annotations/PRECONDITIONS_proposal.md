# Preconditions, limitations and guarantees in the signatures: a proposal

_2026-12-21. The maintainer's idea; the details below are proposed and open unless marked agreed. To be designed in U2 and
built as its own unit right after (agreed)._

**Why (the maintainer).** Preconditions are implicit type information, from a small closed set. Written in the type, they are out
in the open; an agent that wants a new one has to change the function's type; and where each applies can be listed.

## Agreed

- Limitations are declared too, under their own word: left in the body, they would be the quiet way round the rule.
- Returns state what they guarantee, from the start. The library can then be checked statically, as `space=` is now
  (`flows` in `tests/_comment_checks.py`), and the suite can check the returned values.
- Work a function does itself is not a precondition: `MANIFOLD.inner` gauges its operands, so gauged coordinates are not one.

## Proposed

- Three fields of `Spec`: `preconditions=` and `limitations=` on a parameter, `guarantees=` on a return. One closed list of words
  for all three. A field in the wrong place is a `SyntaxError`.
- The words, from what the code checks today: orthonormal (a frame); right-orthogonal (`t3svd` with `assume_orthogonal`);
  tied; minimal ranks; and, as guarantees only, gauged, left-orthogonal.
- Relations between arguments are not words but letters, as sizes are: two tangents "at `F`". Needed by 29 call sites. A base point
  that represents a given T3 (fitting) is the other relation.
- What is read from shapes stays in the shape: unstacked is a shape with no `C`; a boundary leg of size 1 needs `r[0]=1`, a
  small gap in the language. A limitation of that kind (the optimizers' unstacked point) still needs its label.
- Numbers are not checked by `match_types`, which remembers results by shape. A second small checker in the frontend, in safe mode only,
  reads the same declaration. On a backend function the declaration is stated and checked statically, never at run time.
- A committed list of every declared precondition and limitation, with a test that fails when it changes.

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
5. **Conditions**: `assume_orthogonal=True`; the boundary legs, which depend on `left_boundary=`. The guards of the language may do.

## First step

`manifold.py` alone (all the cases but `assume_orthogonal`), to see how the signatures read.
