# Critique, round 1: tangent_vectors.md

The guard prints "ok" on both exports (main and branch). The mathematics on the page holds up. I
re-ran every claim that matters on inputs other than the page's own: shapes (5,6,7), (4,5,6,3),
(8,9) and the non-minimal (6,6,6)/(4,4,4)/(1,2,2,1); seeds 1 to 3; and stacked vectors. Both exports
give the same results. Confirmed:

- `project_oblique` keeps the tensor and gauges it. `project` gauges it but changes the tensor, and
  is not `project_ambient(frame, G)`.
- `project_ambient` is gauged and idempotent, its residual is orthogonal to the tangent space, and
  projecting `x` gives back `x`.
- The second output of `t3_orthogonal_representations` represents `2d·x` for d = 2, 3 and 4.
- The retraction error is quadratic in the step (ratio 0.0094 to 0.0101 once h is in the
  asymptotic range).
- `tangent_space_dimension == manifold_dim` on minimal and non-minimal frames.
- Uniform backend: random values in the padding really are ignored by `utv_to_ut3`,
  `utv_corewise_inner`, `utv_gauge_residual`, both gauge projections and `utv_retract`, and the
  projections return zero padding.
- The coordinate inner product equals the inner product of the tensors only when both vectors are
  gauged: one gauged operand is not enough. "Only for gauged variations" is therefore right.

The split of the ragged frontend into four topic programs serves the reader: each `##` section is
long, and a reader who lands on one gets a complete program. Length is about the exemplar's, and
the task covers as many cells, so it is acceptable.

## Findings

1. **MUST FIX: the backend "Scale to unit norm" cells are wrong for stacked vectors.** Table
   line 40 gives `corewise_scale(u, 1 / corewise_norm(u))` as the twin of `u.normalized()`. But
   `corewise_norm` reduces over every axis, stack included, so on a stack it scales all the
   vectors by one common norm. `normalized()` scales each vector by its own norm. I ran it with
   `u = MANIFOLD.randn(frame, stack_shape=(3,)).variations.data` at `x = randn((5,6,7),(2,3,2),(1,2,2,1))`,
   seed 7:
   - the frontend `normalized()` gives dense norms `[True, True, True]` ≈ 1;
   - the table cell gives `[False, False, False]`, with no error.

   The uniform cell `utv_corewise_inner(u, u, 0) ** 0.5` has the same flaw: its `0` collapses
   the stack. This is a silent wrong answer for a stacked backend user who copies the cell.

   Suggestion: in the ragged cell and in the backend program, use
   `corewise_stack_scale(u, 1 / corewise_stack_norm(u, n_stack))`. I checked that it gives
   `[True, True, True]` on both exports. In the uniform cell, either say "one vector (no stack)"
   or give a stack-aware spelling. Link `corewise_stack_scale` and `corewise_stack_norm` in the
   API reference.

2. **SHOULD FIX: the safe-mode table leaves out "the same frame" for `MANIFOLD.inner`.** Line 354
   says `MANIFOLD.inner, MANIFOLD.norm` need "orthogonal frame, gauged variations". But `inner`
   also checks that its two operands share a frame. `MANIFOLD.inner(u0, MANIFOLD.randn(MANIFOLD.frame(x.t3svd()[0])))`
   raises "Tangent vectors are in different tangent spaces ...", and
   `docs/numerical_contracts.md` lists it as FRAMES + ORTH + GAUGE. `norm` is unary and has no
   frame check.

   Suggestion: split the row into `MANIFOLD.inner`: "the same frame, orthogonal frame, gauged
   variations", and `MANIFOLD.norm`: "orthogonal frame, gauged variations".

3. **SHOULD FIX: several backend table cells are never run.** The guide says "every backend
   spelling gets a table cell and code that runs it". These are not run:
   - "Frame at a random point", "frame of `t3_corewise_randn(...)`" and "frame of
     `ut3_corewise_randn(...)`". The backend programs build `x` with the frontend
     `TuckerTensorTrain.randn(...).data`, and the cells themselves are vague.
   - "One coordinate set to 1": `fv_variations_unit(shapes, index)`.
   - "The point a frame fixes", uniform: `(frame[0], frame[3], shape, (masks[0], masks[3]))`. Here
     `shape` and `masks` are undefined names. I checked that
     `(frame[0], frame[3], frame[4], (frame[5][0], frame[5][3]))` rebuilds `x` (True on both
     exports).

   Suggestions:
   - Spell the random-frame cells as
     `t3_orthogonal_representations(t3_corewise_randn(shape, n, r))[0]` (and the uniform twin).
   - Build `x` in the backend programs with `t3_corewise_randn`, which runs those cells and drops
     a frontend call from a backend program.
   - Add one line that runs `fv_variations_unit`.
   - Write the uniform point cell with `frame[4]` and `frame[5]`, and run it next to the
     orthogonality check, as the ragged program does on line 647.

4. **SHOULD FIX: "Both" on line 93 points at the wrong pair.** "Both are the first output of
   `t3_orthogonal_representations`" comes straight after the `random_orthogonal` example, so it
   reads as `from_t3` and `random_orthogonal`. But `random_orthogonal` is not the first output of
   `t3_orthogonal_representations(x)`. Suggestion: "`MANIFOLD.frame(x)` and `T3Frame.from_t3(x)`
   are both the first output of ...".

5. **CONSIDER: the error message printed on line 375 names an operation the reader did not
   call.** The code calls `MANIFOLD.randn(corewise_frame)`, and the message begins
   "ManifoldGeometry.project requires an orthogonal frame". Either add a clause ("`randn` gauges
   through `project`, so the message names `project`"), or show the refusal with a call whose
   message names itself, such as `MANIFOLD.project_ambient(corewise_frame, x)`.

6. **CONSIDER: "`MANIFOLD.retract` refuses a corewise vector" (line 526) holds only in safe
   mode.** Under `with t3t.safety.unsafe():`, `MANIFOLD.retract(0.001 * g)` runs. On the page's
   `x`, the result is even close to `x + 0.001 g` (relative error 1e-3). Suggestion: "In safe
   mode, `MANIFOLD.retract` refuses ...".

7. **CONSIDER: two sibling pages are not linked.** Both cover parts of this task:
   - `create.md#tangent-vectors`: save and load a tangent vector, its frame and its variations.
     A user making tangent vectors will want this. Neither the page nor the writer notes mention
     `T3Tangent.save`/`load`.
   - `checking.md#compare-two-tangent-vectors` and `checking.md#check-the-properties-operations-rely-on`:
     `frames_equal`, `allclose`, and the residual checkers.

   One See-also line each is enough. (Both pages are in progress in this wave, so check the
   anchors at the end.)

8. **CONSIDER: two frames of the same point are different tangent spaces.** This is a trap a user
   will meet. Line 436 says vectors at `x` and `x_new` cannot be added, which is true. Less
   obvious: a vector at `MANIFOLD.frame(x)` and one at `MANIFOLD.frame(x.t3svd()[0])` cannot be
   added either, although the point is the same (`+` raises). `transport` moves a vector between
   the two frames without changing it: `np.allclose(transport(u0, fz).to_dense(), u0.to_dense())`
   gives True. One sentence (or two lines of code) in the Transport section would help; link
   `checking.md` for `frames_equal`.

9. **CONSIDER: the geometry table cells are partly unlinked** (lines 494 to 497). The guide wants
   each cell to link to its API target. The `MANIFOLD` column's "of the tensors (needs the
   gauge)", "the gauge projection", "rounds `x + u` ..." and the "yes" in the last row have no
   links. Link `MANIFOLD.inner`/`norm`, `MANIFOLD.project`, `MANIFOLD.retract`, and
   `project_ambient`/`transport`.

10. **CONSIDER: the uniform section overstates "Everything above is spelled the same"** (lines
    554 to 556). `to_vector` and `from_vector` do not exist on `UT3Tangent` (both exports), and
    the dense `project_ambient` raises, as the next block shows. Suggestion: "... the same, except
    `to_vector`/`from_vector` (ragged only) and a dense `project_ambient` (below)".

11. **CONSIDER: small table gaps.**
    - Uniform backend "Convert to a T3, or dense": add `ut3_to_dense(utv_to_ut3(frame, u))`. The
      program already defines it as `dense`.
    - Uniform backend "One coordinate set to 1": "none" could be the short expression "zero
      supercores (as for the zero vector), one entry set to 1". The frontend `UT3Tangent.unit`
      exists and does exactly that.
    - The uniform corewise retraction can be run the way the guide allows for missing backend
      constructors: `cf = UNIFORM_COREWISE.frame(ux)`, `g = UNIFORM_COREWISE.randn(cf)`, then
      `utv_corewise_retract(cf.data, g.variations.data)`. That matches `UNIFORM_COREWISE.retract(g)`
      (True on both exports), so the writer-notes reason for leaving it unrun does not hold.

12. **CONSIDER: overlap with arithmetic.md.** The `to_t3` / `include_shift=True` block (lines 386
    to 408) repeats `arithmetic.md#add-a-tangent-vector-to-a-t3` almost verbatim, with the same
    output. It is in scope here as setup for retract, so keep it, but a link to that section would
    let a later edit shorten one of them.

## For the coordinator (not the writer's page)

`create.md` (line ~695) says "The backend has no constructor for a frame or for gauged random
variations". This page's backend sections show both:
- a frame: `t3_orthogonal_representations(x)[0]`;
- gauged random variations: `fv_variations_randn` followed by `tv_orthogonal_gauge_projection`.

`create.md` also says "Making tangent vectors in other ways, by projecting ... is covered in
Frames and variations". Once this page lands, that sentence should point here
(`tangent_vectors.md#project-a-tensor-onto-the-tangent-space`).

VERDICT: REVISE
