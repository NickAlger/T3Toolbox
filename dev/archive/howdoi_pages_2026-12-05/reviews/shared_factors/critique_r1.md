# Critique r1: docs/howdoi/shared_factors.md

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the branch and the
main export).

Scope: no program and no block uses the fitting or optimizer layer or the sampling operations.
`shared_factors_fit.py` imports only numpy, `t3toolbox` and `t3toolbox.manifold`, and calls
`t3svd_dense`, `share`, `t3svd` and `manifold_dim`. A grep of all eight programs for `newton_cg`,
`LocalModel`, `fitting`, `optimiz`, `probe`, `apply`, `entries` and `jet` finds nothing. The only
mention of optimizers is the one-line pointer at lines 49-50, which the scope allows.

I verified these by running code on both exports, with inputs other than the page's:

- **The shared retraction keeps the factors tied.** I tried shapes (10,10,12) with (0,0,1);
  (6,6,6,6) with (0,0,0,1); (6,7,6,7) with (0,1,0,1); (5,5,5,5,5) with all modes in one group; a
  frame stack C=(2,) with string labels; step sizes 0.01, 1 and 10; a tangent stack K=(3,); the
  uniform shared manifold; and the shared corewise geometry given an untied vector. Every result
  was tied, at the frame's ranks, with one array per group.
- **The three warts.**
  1. `has_minimal_ranks` ignores sharing. On three inputs (3 and 4 modes; groups (0,0,1),
     (0,1,0,1), (0,0,0,1)) it returns `False` at shared-minimal ranks, while
     `get_minimal_ranks(..., sharing=)` returns the input ranks.
  2. `frame` ties silently. `geom.frame(y).to_t3()` equals `t3_tie_tucker_factors(y)`, not `y`.
     This holds for 3 and 4 modes and for a stack.
  3. `tangent_space_dimension` reports the unshared count: 69 against 55 shared, 81 against 63,
     and 44 against 28. In each case the span of 400 random tied vectors equals the shared count.

  The page's wording of all three is accurate, and it calls nothing a bug.
- **The symmetry claims.** I tested a tensor that is not symmetric but whose tied modes have the
  same column space. It shares at no cost in rank or accuracy, which agrees with "live in the same
  space". The dense group spectrum of a tensor symmetric in k modes is sqrt(k) times the single-mode
  spectrum, checked for k=3. The squares of a lossless group spectrum sum to k times the squared
  norm, checked for k=3.
- **The table cells not run on the page.** The ragged and uniform transport expressions agree with
  `geom.transport`. `utv_project_ut3_onto_tangent_space(..., shared_data=sd)` agrees with the
  uniform `project_ambient`. `compute_minimal_ranks` accepts stacked rank arrays with `sharing=`.
  `manifold_dim(ux.structure, sharing=)` works on an unstacked uniform T3. `fv_shared_frame_data(...).svd_s`
  equals the group spectrum from `t3svd(sharing=)`.

## Findings

1. **MUST FIX: the stated saving "Each extra tied mode saves `n * (N - n)`" (line 258) is false
   in general, including on the page's own main example.** It holds only when the ranks are also
   minimal without sharing. On the page's main T3 (shape (10,10,12), ranks (3,3,2)/(1,2,2,1),
   sharing (0,0,1)), `manifold_dim` gives 69 unshared and 55 shared, a saving of 14, not
   `3 * (10 - 3) = 21`. The cause is that the unshared count is taken at the unshared minimal
   rank 2 at mode 0. More cases, with `compute_manifold_dim` without and with `sharing=`:
   - (8,8,8,8), n=(3,2,3,2), r=(1,2,4,2,1), (0,1,0,1): saving 22, formula 27.
   - (10,10,12), n=(6,6,2), r=(1,2,2,1), (0,0,1): saving 0, formula 24.
   - Cases where every rank is minimal both ways agree with the formula: 25, 30, 16, 18.

   Suggestion: drop the formula and keep the printed `manifold_dim` comparison. If you keep it,
   qualify it: "when the ranks are minimal with and without sharing, each extra tied mode saves
   `n * (N - n)`".

2. **MUST FIX: line 238 does not show what its lead-in says.**
   `xs.resize(xs.shape, n, r).tucker_cores[0] is xs.resize(xs.shape, n, r).tucker_cores[1]`
   compares cores from two separate calls, so it prints `False` whatever `resize` does. The same
   expression with `sharing=sharing` also prints `False`, which I ran. The claim itself is true:
   with `z = xs.resize(xs.shape, n, r)`, `z.tucker_cores[0] is z.tucker_cores[1]` is `False`,
   while `np.array_equal(...)` and `has_shared_tucker_factors` are `True`. Suggestion: assign once
   and compare within the one result. Printing `bool(z.has_shared_tucker_factors(sharing))` as
   well would show "values equal, separate arrays" directly.

3. **SHOULD FIX: the tied embedding of a tangent vector is missing, and the obvious frontend call
   gives an untied T3 a user will trip over.** For a tied `u` on the page's example, `u.to_t3()`
   has Tucker ranks (5, 6, 4). The group's two ranks differ, so `has_shared_tucker_factors(sharing)`
   raises `ValueError`. `u.to_t3(include_shift=True)` (the point `x + u`) has the same problem. The
   backend builds the tied embedding:
   - `tv_to_t3(frame, u, shared_data=sd)` and `tv_to_t3(frame, u, include_shift=True, shared_data=sd)`
     are tied, and equal `U` and `X + U` densely (checked).
   - `utv_to_ut3(..., shared_data=sd)` is tied too (checked).
   - `T3Tangent.to_t3` has no `shared_data` argument.

   Suggestion: add a tangent-table row "Vector as a T3, tied". Frontend: none;
   `TuckerTensorTrain(*tv_to_t3(frame.data, u.variations.data, shared_data=geom.shared_frame_data(frame)))`,
   ragged only. Ragged backend: `tv_to_t3(frame, u, shared_data=sd)`. Uniform backend:
   `utv_to_ut3(frame, u, shared_data=sd)`. Show the `u.to_t3()` wart in two lines in "Retract and
   transport", and run the backend call in "Ragged frames and variations". Add the item to
   writer_notes' surprises.

4. **SHOULD FIX: the uniform corewise example builds its frame in the frontend, although the
   backend has a constructor for it.** Line 774 says to build in the frontend, and line 779 builds
   the frame with `t3t.UNIFORM_COREWISE.frame(...)`. The backend has
   `ufv_conversions.ut3_corewise_frame(ux)`, whose result equals the frontend frame's `.data`
   (checked). The variations can also be built from the backend alone:
   ```
   tm, _, ttm, _ = frame[5]
   gc = (np.random.randn(*ux[0].shape), np.random.randn(*ux[1].shape), ux[2], (tm, tm, ttm[:-1], ttm[1:]))
   ```
   These masks equal the frontend's (checked), and `ufv_share_tucker_variations_corewise` followed
   by `utv_corewise_retract` gives a tied result. Suggestion: use `ut3_corewise_frame` for the
   frame. Either show the mask expression, or keep the frontend draw for the variations only and
   reword line 774 to say exactly that.

5. **SHOULD FIX: the "Tie nearly-tied factors" frontend cell (line 26) is a ragged-only spelling
   but is not marked.** The table's preamble says the frontend spelling is the same for uniform
   objects except where marked. There is no public uniform equivalent:
   `UniformTuckerTensorTrain(*ut3_tie_tucker_factors(ux.data, s))` raises `AttributeError`, and
   `from_t3` is the only `from_*` constructor. Suggestion: mark the cell "ragged only". You could
   also mention that `geom.frame(x)` ties as a side effect, on both layers.

6. **SHOULD FIX: rename `shared_factors_fit.py`.** The repository's `examples/fit_*.py` programs
   are optimizer fitting runs, and the fitting layer is out of scope here. A program named
   `..._fit.py` will be taken for a fitting example. Its content is "does sharing suit this
   tensor". Suggestion: `shared_factors_when.py` or `shared_factors_aptness.py`.

7. **CONSIDER: the non-shared-space example (lines 299-316) generalizes from one tolerance.** "The
   group needs a larger rank, the saving is gone" holds at `rtol=1e-4` for this tensor. At `1e-2`
   and `1e-3` the ranks stay equal and the shared T3 still saves degrees of freedom (96 to 75, and
   144 to 120). With `2 * j` instead of `4 * j`, at `1e-4`, the ranks also stay equal (210 to 185).
   What held in all twelve cases I ran is the loss of accuracy at a fixed tolerance, by a factor of
   1.0 to 3.2. Suggestion: lead with that, and add: "and sometimes, as here, the group also needs
   more rank, which cancels the saving."

8. **CONSIDER: line 287 says "times `sqrt(2)`".** Say "`sqrt(k)` for a group of `k` modes (here
   `sqrt(2)`)", to match line 158's `k` and `docs/sharing.md`. Alternatively, cut this block
   (lines 287-297, 11 lines). It restates the group spectrum section for a special case, and
   `docs/sharing.md` already states it.

9. **CONSIDER: line 517 says "In safe mode, `retract` raises on an untied vector, so that a vector
   is never tied behind your back."** That is true of `shared_manifold` only. `shared_corewise(...).retract`
   ties an untied vector silently: I ran it on `COREWISE.randn(cframe)` and the result was tied,
   with no error. Suggestion: say "The manifold geometry's `retract` ...", or add a clause to the
   corewise section ("its retraction ties an untied vector itself").

10. **CONSIDER: line 34 names only the uniform manifold wrapper.** Add `shared(UNIFORM_COREWISE, sharing)`
    there, since line 779 uses `UNIFORM_COREWISE`. Also add `UNIFORM_COREWISE` and `T3Frame` /
    `UT3Frame.padded` to the API reference, and note that `UniformTuckerTensorTrain.oversampled_ranks`
    also takes `sharing=` (line 247 links only the ragged method).

11. **CONSIDER (length):** with the See also and the API reference, the page is about 690 lines of
    body. Every layer has a real spelling here, so the length is mostly earned. Concrete trims:
    - The sqrt(2) block (finding 8), 11 lines.
    - In "Tie a vector, or project a tensor", one of the two orthogonality checks
      (`G - P ⟂ U` and `Y - q ⟂ U`) is enough to make the point.
    - "When sharing fits" sits between the ragged T3 and the stacked sections, breaking the
      layer order. It is also the reader's first question ("should I share?"). Consider moving it
      to directly after the tables, or to just before "Stacked Tucker tensor trains" with a
      one-line lead from the intro.

    I would not cut the backend sections: they are the backend user's only running code.

VERDICT: REVISE
