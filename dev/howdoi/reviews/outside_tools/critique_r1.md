# Critique, round 1: outside_tools.md

The guard prints `ok` for the page on both exports (the released library and the head of the branch).
Every experiment below was run on both and printed the same thing on each. Most use a 4-mode
structure, shape `(5, 6, 4, 7)`, Tucker ranks `(2, 3, 2, 3)`, TT ranks `(1, 2, 3, 2, 1)`, and other seeds.

Scope: no `jax.grad` anywhere on the page or in the programs, and nothing is fitted (the scipy
section solves one linear system; the optax section takes one step with a made-up gradient). scipy,
jax and optax each have a program of their own (`outside_tools_scipy.py`, `_jax.py`, `_optax.py`).
The other five programs import only numpy and t3toolbox. The page calls nothing a bug.

## The writer's questions

**(a) CG stays in gauged coordinates.** This is true, and for a stronger reason than the page gives.
`matvec` ends in `project_ambient`, so its output is gauged whatever its input is:
`T3Tangent.from_vector(matvec(r), frame).is_gauged()` with a `COREWISE.randn` input `r` prints
`True`. Every residual and search direction CG builds is a combination of `b` and outputs of
`matvec`, so all of them are gauged once `b` is. This holds for any operator whose matvec ends in a
gauging projection (`project_ambient`, `MANIFOLD.project`, `project_oblique`) and is self-adjoint
and positive definite on the tangent space in the Hilbert-Schmidt inner product. The symmetry test on
the page is right: on the 4-mode structure, gauged against gauged gives `True`, gauged against
non-gauged `False`, and non-gauged against non-gauged `False`. The conclusion the page draws about
the starting guess is wrong, though (finding 2).

**(b) The three silent behaviours.** All three reproduce on both exports, and the page states each
of them accurately.

- *An over-long vector to `from_vector`.* This happens whenever the vector is longer than the
  structure needs, whatever the extra entries are. `TuckerTensorTrain.from_vector` with 1 extra
  entry, or with 97 extra (`data_size` more), raises nothing and rebuilds the start
  (`corewise_equal(x)` prints `True`). The same is true of `T3Tangent.from_vector` (5 extra entries:
  no error, same tensor), `t3_from_vector` and `fv_variations_from_vector`. A stack shape that is too
  small, `(2,)` for a `(2, 3)` stack, is also accepted silently and gives stack `(2,)`. A vector that
  is too short raises `ValueError: cannot reshape array of size 5 into shape (2,3,1)`. The page's
  "does not reject a vector that is too long ... silently reads only the start" is exact.
- *Views from `T3Tangent.from_vector`.* `np.shares_memory` is `True` for `T3Tangent.from_vector`,
  `T3Variations.from_vector` and `fv_variations_from_vector`, and `False` for every core of
  `TuckerTensorTrain.from_vector` (`t3_from_vector` calls `.copy()`). This happens only for a numpy
  array input: a list is converted to a new array, and jax arrays are immutable. The page's wording,
  and the backend section's "as views of the vector", are accurate.
- *`tree_map` over `ux.data`.* `ux.data` is `(ndarray, ndarray, tuple, tuple)`, and its 8 leaves
  include 4 Python ints (the shape) and the mask arrays. A step gives the shape
  `(4.5, 5.4, 3.6, 6.3)` and masks of dtype float64, with no error. This happens for any function
  that is not the identity on ints and boolean arrays (an identity map leaves the shape alone). It
  happens for uniform frame and variation data too: doubling `uu.variations.data` gives the shape
  `(10, 12, 8, 14)`. That supports "The same holds for the raw data of uniform frames and
  variations". The page's "returns nonsense in their place, without an error" is accurate (finding 6
  has one addition).

## Findings

1. **MUST FIX. "a gradient with other ranks raises" is false when the shapes broadcast** (the
   paragraph after the first jax block). jax checks only that the two trees have the same structure,
   that is the same number of cores. It does not check their shapes. A gradient whose rank is 1
   where `x`'s is larger broadcasts silently. With the page's `x`, a gradient with Tucker ranks
   `(1, 5, 2)` gives `tree_map(lambda p, g: p - 0.1 * g, x, g)` with no error and a T3 with ranks
   `(3, 5, 2)`. So does TT ranks `(1, 1, 2, 1)`, and so does the optax step
   (`optax.sgd(0.1)`, `update`, `apply_updates`). Only shapes that cannot broadcast raise: Tucker
   ranks `(2, 5, 2)` raise `ValueError` in both. Suggested text: "The gradient must have the same
   shape and ranks as `x`. jax checks only the number of cores: other ranks raise only when numpy
   cannot broadcast them, and a rank of 1 broadcasts silently." The rank-1 case is the trap and
   could be shown in two lines. Say the same once in the optax section, or point there from it.

2. **SHOULD FIX. The advice on the starting guess has the wrong reason** (the paragraph "So give
   `cg` no starting guess that is not gauged ..."). A starting guess that is not gauged does not
   break the solve. On the 4-mode structure, `cg(M, b, x0=COREWISE.randn(frame).to_vector(),
   rtol=1e-10)` returns `info=0`. The rebuilt tangent vector has the same tensor as the solve from
   zero (`np.allclose` prints `True`), and the residual is orthogonal to the tangent space to `1e-11`.
   Only the returned coordinates are not gauged (`is_gauged()` prints `False`). The gauge part of
   `x0` is invisible to `matvec` and rides along unchanged. So the tensor is right, but the answer's
   coordinates no longer have "dot product = inner product". The real hazard is the right-hand side:
   with a non-gauged `b`, `cg(..., maxiter=2000)` returns `info=2000`. It does not converge, because
   `b` is not in the range of `matvec`, and the "solution" is off by order one. After
   `project_oblique(g)` it converges (`info=0`, orthogonality `7e-11`). Suggested rewrite of the last
   two paragraphs of the section:
   "CG needs a symmetric positive definite operator. This one is symmetric only on gauged
   coordinates, where the dot product is the inner product, and positive because `a` is. Its output
   is always gauged, because it ends in `project_ambient`, so CG stays in gauged coordinates from
   a gauged right-hand side. The same holds for any operator that ends in a `MANIFOLD` projection. A
   right-hand side that is not gauged stops `cg` converging: gauge it with `project_oblique`. A
   starting guess that is not gauged still gives the right tensor, but its gauge part stays in the
   answer."
   Keep the symmetry demonstration. It is good.

3. **SHOULD FIX. The table's frontend spelling of the coordinate dot product works only for ragged
   objects, and one spelling works for both** (the last row of the first table).
   `u.corewise_inner(v)` exists on `T3Tangent` and on `UT3Tangent`, and checks that the two frames
   are the same. On a uniform tangent, `uu.corewise_inner(uu)` agrees with the ragged flat-vector
   dot (`True`). By the guide's "one spelling for all layers", the frontend cell should be
   `u.corewise_inner(v)`, linked to `#t3toolbox.manifold.T3Tangent.corewise_inner`, with
   `u.to_vector() @ v.to_vector()` kept in the prose as what it equals. Add it to the API reference.

4. **SHOULD FIX. The uniform backend program hard-codes the ragged shape and ranks**
   (`t3_from_vector(v, (10, 11, 12), (3, 5, 2), (1, 3, 2, 1))` in "Backend: uniform supercores").
   A backend-only user who holds only `ux.data` does not have those numbers. They are hidden in the
   masks, and getting them is the non-obvious step. The program carefully reads the padded sizes off
   the supercores, but not these. Read them off the ragged twin, for example
   `xr = ut3_to_t3(x)`, then `shape = tuple(B.shape[-1] for B in xr[0])`,
   `tucker_ranks = tuple(B.shape[-2] for B in xr[0])`, and
   `tt_ranks = tuple(G.shape[0] for G in xr[1]) + (xr[1][-1].shape[-1],)`. Use `[-3]` instead of
   `[0]` if it should also work for a stack. Or say in one line where the numbers come from.

5. **CONSIDER. `ravel_pytree` on the other classes.** The page shows `ravel_pytree(x)` for a T3,
   which is the same as `to_vector`. A reader will try it on a tangent vector next.
   `ravel_pytree(u).size` is 390 (frame included), against 152 for `u.to_vector()`. On a uniform T3
   it gives the padded supercores, 315 entries against 152. One clause would save a confused reader:
   "for a tangent vector, ravel `u.variations`; for a uniform object the vector includes the
   padding."

6. **CONSIDER. Say how the `ux.data` mistake shows up later.** The `tree_map` itself is silent, but
   the next backend call fails with an unrelated message:
   `ut3_to_dense(bad)` raises `TypeError: slice indices must be integers or None or have an
   __index__ method`. Half a sentence ("a later backend call then fails with an unrelated
   `TypeError`") lets a reader connect the symptom to its cause. It does not overstate "without an
   error", which is about the map.

7. **CONSIDER. The opening paragraph leaves out the orthogonal frame.** "The dot product ... is the
   inner product of the tensors only for tangent vectors with gauged variations". The section later
   says correctly "At an orthogonal frame ... and for gauged variations". Add "at an orthogonal
   frame" to the intro so the summary is not looser than the section, since many readers read only
   the top.

8. **CONSIDER. "Stacked T3s": "The first `x.data_size` entries".** Here `xs.data_size` is 608, the
   whole stack, as the block prints. A reader may read `x.data_size` as the stacked object's. Write
   "The first 152 entries (one element's worth)". Also say there that a stack shape that is too
   small is accepted silently too (see (b)), and that `T3Tangent.from_vector` does not check the
   length either.

9. **CONSIDER. `cg(..., rtol=...)` needs scipy 1.12 or newer** (older versions spell it `tol`). The
   writer notes say so, but the page does not. A parenthetical saves a reader on an older scipy a
   `TypeError`.

## Length and balance

At 745 lines, the page is in proportion to what it covers (three layers, two object kinds, three
outside tools). The uniform sections earn their space. Rebuilding a `UT3Tangent` at the same padded
frame is not obvious, and the writer notes say the default sizes fail the same-frame check. Nothing
needs cutting. The T3 flat-vector section overlaps `create.md`'s `to_vector` / `from_vector`
passage, which is fine because this page is that topic's home.

VERDICT: REVISE
