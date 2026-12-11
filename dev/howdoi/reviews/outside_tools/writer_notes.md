# Writer notes: outside_tools.md

## Proposed landing-page entry

**... hand a T3 or a tangent vector to an outside tool (scipy, jax, optax)?** → [Outside tools](outside_tools.md)

- [flatten a T3 to one vector and rebuild it](outside_tools.md#flat-vectors), and
  [why the dot product of two such vectors is not the inner product](outside_tools.md#the-dot-product-of-two-vectors-is-not-the-inner-product)
- [flatten a tangent vector](outside_tools.md#tangent-vectors-as-flat-vectors), and
  [when its dot product is the inner product](outside_tools.md#the-dot-product-is-right-for-gauged-vectors)
- [solve a linear system on the tangent space with scipy](outside_tools.md#a-linear-solve-with-scipy)
- [flatten uniform objects](outside_tools.md#uniform-objects)
- [use the objects as jax pytrees](outside_tools.md#pytrees-for-jax), and
  [take an optax step](outside_tools.md#an-optax-step)
- do it with the backend functions, for [ragged](outside_tools.md#backend-ragged-cores-and-variations)
  or [uniform](outside_tools.md#backend-uniform-supercores) data

toctree entry: `outside_tools`

## Programs and their optional dependencies

- numpy + t3toolbox only: `outside_tools_t3.py`, `outside_tools_tangent.py`,
  `outside_tools_uniform.py`, `outside_tools_backend.py`, `outside_tools_backend_uniform.py`.
- scipy: `outside_tools_scipy.py` (uses `cg(..., rtol=...)`, scipy >= 1.12).
- jax: `outside_tools_jax.py`.
- optax (and so jax): `outside_tools_optax.py`.

## Left out, and why

- `jax.grad`, fitting, `newton_cg`, `LocalModel`, the optimizers: out of scope (SESSION.md). The
  pytree section uses made-up gradient trees and says in one line that gradients are another page.
- Sampling operations as matvecs (the natural scipy example would be a least-squares Jacobian):
  under change. The scipy operator is `project_ambient(frame, a * u.to_t3())` instead.
- `T3Frame` has `data_size` but no `to_vector`; frames are not flattened on the page (a frame is a
  fixed point, not a vector of unknowns). Only mentioned as a pytree row.
- Weights (`T3Weights`, `T3FrameWeights`) are also pytrees; left out (not the task).
- `save` / `load`: a different kind of "outside" (files); covered by create.md.
- Stacked uniform objects through the ragged route: one sentence and a link (they convert to a
  tuple of ragged objects).

## Surprising library behaviour (same on both exports)

1. **`from_vector` does not reject a vector that is too long.**
   `TuckerTensorTrain.from_vector(xs.to_vector(), xs.shape, xs.tucker_ranks, xs.tt_ranks)` with a
   stacked `xs` (stack (4,)) returns an unstacked T3 built from the first 152 of 608 entries, with
   no error. `T3Tangent.from_vector(us.to_vector(), frame)` for a tangent stack of 4 does the same.
   A vector that is too short raises numpy's `cannot reshape array of size 3 into shape (2,2,1)`,
   which does not name the cause. **On the page** (the stacked case).
2. **`T3Tangent.from_vector` returns views of the vector; `TuckerTensorTrain.from_vector` copies.**
   `t3_from_vector` calls `.copy()`; `fv_variations_from_vector` only reshapes slices. Writing into
   the vector afterwards changes the tangent vector. **On the page.**
3. **`T3Tangent.data_size` counts the frame too** (390 for the page's example), while
   `u.to_vector().size` is `u.variations.data_size` (152). A user sizing a scipy operator from
   `u.data_size` gets the wrong size. **On the page.**
4. **Stacked `to_vector` is core-major**: the stack axes sit inside each flattened core, so the first
   `data_size` entries are not the first stack element. Consistent with `from_vector`, but not what
   one would guess. **On the page**, with the one-row-per-element recipe.
5. **`jax.tree_util.tree_map` over raw uniform data (`ux.data`) silently maps over the shape ints
   and the mask arrays.** `tree_map(lambda p, g: p - 0.1 * g, ux.data, ugx.data)[2]` is
   `(9.0, 9.9, 10.8)`, and the masks become float arrays. No error. **On the page.**
6. **`tree_map` / optax over a `T3Tangent` updates the frame too** (the frame is a pytree leaf, by
   design per the comment in `manifold.py`). With a made-up gradient tangent at the same frame, the
   "updated" frame is `frame - 0.1 * frame`, and a later `u_new + u` raises the same-frame error.
   **On the page** (map over `u.variations`).
7. `is_gauged()` after an optax step on a tangent's variations returns `False`
   (`gauge_residual` 8.8e-9 > default `atol=1e-9`; the variations are float32 jax, the frame
   float64 numpy), while `MANIFOLD.norm` on the same vector passes the safe-mode gauge check.
   This is the float32 `atol` point already on checking.md; the page links there instead of
   showing it.
8. `jax.flatten_util.ravel_pytree(x)` returns float32 when x64 is off, so it loses precision against
   `to_vector`. **On the page** (one line).
9. No uniform flat-vector helper exists in either layer; the backend route needs the padded sizes
   read off the supercore shapes to rebuild the same structure (the defaults of
   `t3variations_to_ut3variations` / `from_t3tangent` shrink to the ragged ranks, and the rebuilt
   tangent then fails the same-frame check against the original: "different rank masks"). A
   `ut3_to_vector` / `utv_to_vector` pair, or a `frame`-taking `UT3Tangent.from_vector`, would
   remove this. **On the page** (the route, with the padded sizes).

## For the critic

The two places I am least sure of: the scipy section's claim that CG stays in gauged coordinates
(argued, and checked by the symmetry test and `u.is_gauged()` on the answer, over three seeds and a
4-mode shape in scratch, not on the page); and whether the uniform sections are worth their space
for this task.
