# Cases for the validation of the zeroing guidelines

These are given to an agent that has read only `docs/contributor/padding_zeroing_guidelines.md`. None of them is
one of that page's worked cases. Each is described in plain words; the agent does not look at the code.

Background the agent needs (repeated from the page): on the uniform layer an object is stored as padded arrays with
boolean masks marking the real slots; the rest is padding, and a caller may hand us anything in it. A *tensor* is a
pair of padded core arrays. A *frame* is a set of padded core arrays that defines a tangent space at a point; frames
are compared by identity in many places. A *tangent* bundles a frame with *variations* (padded arrays of the same
layout). A *stack* is one or more leading batch axes.

For each case: say, for each piece of what is returned, whether its padding should be zeroed or left as it came (or
whether the question does not apply), why, and how sure you are.

1. **Adding two tangents.** `p + q`, for two tangents at the same frame. The result's variations are the entrywise
   sum of the operands' variations; the result is a tangent. This is called many times inside iterative solvers.

2. **The frame of a point, in the Euclidean geometry.** A geometry object offers `frame(x)`: given a tensor `x`,
   return the frame at which tangents at `x` live. In the plain Euclidean (coordinate) geometry no computation is
   needed: the frame is made of `x`'s own core arrays, put into the frame's layout.

3. **The frame of a point, in the manifold geometry.** The same `frame(x)`, for the Riemannian geometry: the frame
   is computed from `x` by sweeps of singular value decompositions that orthogonalize the cores.

4. **Transporting a tangent to another frame.** `transport(p, new_frame)`: the caller gives a tangent `p` (at some
   frame) and a second frame; the function computes the corresponding tangent at `new_frame` (a projection onto
   the new tangent space) and returns it.

5. **Taking the elements of a stack apart.** `unstack(x)`: given an object with a leading stack axis of length `k`,
   return `k` objects, each one slice along that axis. No arithmetic.

6. **Recompressing a tensor.** `truncate(x, tol)`: compute a tensor of lower ranks that approximates `x`, by
   singular value decompositions; returns the new tensor and the singular values it found.

7. **Adding two tensors.** `x + y` for two uniform tensors. The sum is represented by placing the operands' core
   arrays side by side in larger padded arrays (a concatenation; no arithmetic on the entries). It is cheap. The
   result is a tensor.

8. **Checking that a frame is orthogonal.** `orthogonality_residual(frame)`: returns, for each element of the
   frame's stack, a number measuring how far the frame's cores are from orthonormal.

9. **Stacking several tangents at one frame.** `stack_tangents([p1, p2, p3])`: the tangents are at the same frame;
   the result is one tangent at that frame whose variations carry a new leading stack axis of length three, holding
   the three operands' variations. No arithmetic.
