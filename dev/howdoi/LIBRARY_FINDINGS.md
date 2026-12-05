# Library behaviours found while writing the "How do I ...?" pages

**Schedule (Nick's rulings, 2026-12-04):**

- **After Part 1 of the graded-messages refactor, before the planned matcher/validator arc:** the
  silent wrong answers and the high-priority bug fixes. This promotes them ahead of the rest.
- **After Part 2, possibly as part of the proposed Part 3:** everything else here.

None is confirmed as a bug or as intended. Each was observed by running code against the released
library (`main`, 2026.5.0) and the refactor head (`k5-wip`, 2026-12-04), with the same result on
both unless noted.

**The promoted set.** Silent wrong answers (a call returns a wrong value or a broken object, with
no error or warning): A, B and C below, and items 3, 4, 6 and 11. On the refactor branch only:
item 24 (`jet_contract`, documented behaviour). **High-priority bug fixes** (Nick,
2026-12-04): 12a (`docs/t3svd_minimal_ranks.md` states something false about tolerances), 2 and
14 (misleading error messages on `x / y` and on `stack` with mismatched ranks), and 22
(`safety.frames_equal` raises on frame objects).

**To undo on the pages when A and B are fixed** (the drift guard will fail at each, which is the
reminder):

- `docs/howdoi/arithmetic.md`, section "Uniform supercores": remove the "Squash a sum before
  taking its norm or an inner product" passage and its code block, and the ", then squash" in the
  Sum row of the top table. Nick, 2026-12-04: the passage is a stopgap and should be unnecessary
  after the fix.
- `docs/howdoi/checking.md`: the passages that show `to_ut3().norm()` returning zero and
  `ut3_norm` wrong on unsquashed input, and their squash-first advice.

When one of these is fixed, the page that documents it will fail the drift guard, which is the
prompt to update the page. Those are marked **(on a page)**.

## Most serious: two silent wrong answers on the uniform layer (found 2026-12-04, wave 1)

Both reproduce on the released library (`main`, 2026.5.0) and on the refactor head, were found by
the writer of `docs/howdoi/checking.md`, reproduced independently by its critic, and reproduced a
third time by hand. Neither raises or warns.

A. **`UT3Tangent.to_ut3()` returns a uniform T3 whose default `norm()` is 0.** With
   `ux = UniformTuckerTensorTrain.from_t3(TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))`,
   `u = UNIFORM_MANIFOLD.randn(UNIFORM_MANIFOLD.frame(ux))`, `t = u.to_ut3()`:
   `t.norm()` is `0.0` (dense norm 9.77); `t.norm(use_orthogonalization=False)` is right;
   `t.inner(...)` is wrong; `t.allclose(t)` is `False`; `t.to_dense()` is right;
   `t.squash_tails().norm()` is right. `t.tt_ranks` reads `[1 6 4 1]`, so the boundary ranks are 1
   but the masks are evidently not in the form the orthogonalized norm assumes. Same on a 4-mode
   input (norm 1.8e-15 against 8.92).
B. **Backend `ut3_linalg.ut3_norm` (default, orthogonalizing) is wrong on the output of
   `ut3_add`**, which is not tail-squashed: 608.04 against a true 1630.08 for two random T3s of
   shape `(10, 11, 12)`. Right after `ut3_operations.ut3_squash_tails`, and the frontend
   `(ux + uy).norm()` is right because the frontend `+` squashes. The critic's narrowing: wrong
   exactly when a boundary TT mask is not `[True, False, ...]`; gaps on interior edges are
   harmless; `ut3svd` output is fine (it squashes first).

A and B look like one cause (the orthogonalized uniform norm and inner product assume
prefix-form boundary masks). Suggested test to add: the exact-mask and garbage-padding tests of
`docs/contributor/testing_strategy.md`, applied to `ut3_norm` / `ut3_inner` on unsquashed input.
The checking page shows both and tells the reader to squash first.

C. Related, from the same review: in float32 (jax without x64) `allclose` with its default
   `rtol=1e-5` returns `False` on correct `t3svd` results of a 4-mode T3 for 8 of 8 seeds (the
   distance computed in compressed form carries 5e-5 to 9e-5 of roundoff relative to the norm),
   and the property checkers keep `atol=1e-9` on jax, so `frame.allclose(frame)` can be `False`.

## Arithmetic

1. `1.5 + x` and `1.5 - x` raise `TypeError` on a `TuckerTensorTrain`: there is no `__radd__` or
   `__rsub__`. Consequence: `sum([x, y])` raises; `sum([y], x)` works. **(on a page:
   `arithmetic.md`, "What raises")**
2. `x / y` (T3 by T3) raises `TypeError` with a misleading message ("float and
   TuckerTensorTrain"): `np.ndim(T3) == 0` lets it reach `1.0 / y`. **(on a page, the fact that it
   raises)**
3. `x + u` or `x * u` where `u` is a non-scalar object such as a `T3Tangent` takes the "assume a
   scalar" branch and silently builds a T3 with object-dtype cores. It fails only later, in
   `to_dense()`.
4. `X * x` with a dense array on the left silently returns an object-dtype ndarray of T3s. (`X + x`
   raises `TypeError`; `x + X` and `x * X` return dense arrays.)
5. On `UniformTuckerTensorTrain`, `x + scalar`, `x + dense` and `x + T3` raise `AttributeError`,
   not `TypeError`. `inner(dense)` raises `AttributeError`.
6. Uniform `inner` does not check `stack_shape`: a stacked `.inner(unstacked)` silently
   broadcasts. The ragged `inner` raises.
7. `UT3Tangent` and `T3Variations` (and `UT3Variations`) have no `/`; `T3Tangent` does. The pages
   use `0.25 * u` everywhere for this reason.
8. Ragged `+` leaves the boundary TT ranks at 2; uniform `+` squashes them to 1.
   `ut3_add` and `ut3_sum_stack` (backend) do not squash; the frontend does.
9. Stacked `xs * np.array([2., 3.])` (one scalar per stack element) raises: the frontend wants a
   dense array of shape `stack_shape + shape`. The backend `t3_scale(xs.data, s[:, None, None])`
   does scale per element, by broadcasting, undocumented.

## Rounding

10. The `TuckerTensorTrain.t3svd` docstring says "the numerically-zero tail is dropped -- which is
    what reduces the ranks". The no-argument call keeps zero singular values: `(x + x).t3svd()`
    stays at doubled Tucker ranks. It removes only rank the core shapes prove redundant.
    **(the behaviour is on a page: `rounding.md` and `arithmetic.md`)**
11. On a `UniformTuckerTensorTrain`, `rank_adjustment_sweep('left_to_right')` after
    `t3svd(max_tucker_ranks=(5, 1, 4))` silently changes the tensor. The ragged version only
    leaves some rank unremoved. Documented in the docstring, but easy to hit. **(on a page:
    `rounding.md`, uniform section)**
12. Backend stacked `t3svd(rtol=...)` raises from `linalg.truncated_svd` with a message about a
    "stacked matrix", not about the T3.
12a. **`docs/t3svd_minimal_ranks.md` lines 46-50 are wrong about tolerances.** They say "the
    no-truncation and tolerance results are already minimal", arguing that under a tolerance each
    SVD keeps exactly `min(rows, cols)`. A tolerance does truncate, and the result is sometimes not
    minimal: with `z = x + 0.3 * y` on shape `(6, 7, 8)`, ranks `(3,4,3),(1,3,3,1)` and
    `(2,3,2),(1,2,2,1)`, 20 of 180 runs (60 seeds, `rtol` in 0.3, 0.1, 0.03) returned
    `has_minimal_ranks == False`; e.g. seed 2, `rtol=0.1` gives `(2,3,2),(1,2,3,1)` where the
    minimum is `(2,3,2),(1,2,2,1)`. `rank_adjustment_sweep('right_to_left')` fixes it losslessly.
    The same paragraph near line 122 ("Tolerance-based rounding does not exhibit it") should be
    checked too. The rounding page says "a tolerance occasionally does". Found 2026-12-04 while
    checking the rounding page's bounds against the library's.
12b. The rounding page states two things the library's docs and tests do not: the lower bound
    "error >= largest discarded tail", and "within `sqrt(2d - 1)` of the best approximation at
    those ranks". Both follow from Eckart-Young plus the tested upper bound
    (`docs/contributor/t3svd_verification.md` lines 40-49;
    `tests/test_tucker_tensor_train.py` lines 2909-2963), and held in 2160 empirical cases. A
    test of the lower bound would close the gap.
13. There is no backend helper that reads the ranks off raw cores. The rounding page's backend
    program writes its own `ranks_of`.

## Stacking

14. `TuckerTensorTrain.stack((a, c))` with different ranks fails inside numpy ("setting an array
    element with a sequence ... inhomogeneous shape") rather than with a library message. The
    uniform `stack` gives a clear one.
15. No class supports indexing (`xs[1, 2]` raises `TypeError`), slicing or reshaping of the stack.
    You rebuild from the cores, or go through `unstack()[i][j]`. **(on a page: `stacking.md`,
    "Slices and reshapes")**
16. `UniformTuckerTensorTrain.sum_stack` takes no `axis`, unlike the ragged one (the source says
    this is deliberate and deferred). **(on a page)**
17. (Withdrawn, 2026-12-04.) An earlier note said no backend function makes gauged random
    variations. The ragged backend can: `fv_operations.fv_variations_randn`, then
    `tv_operations.tv_orthogonal_gauge_projection`; frames come from
    `fv_conversions.t3_orthogonal_representations`. What is still missing: a UNIFORM constructor
    for random variations (the tangent-vectors page fills the supercores by hand), and a backend
    constructor for corewise-geometry variations.
18. `backend/t3_operations.py` still contains a commented-out `t3_sum_stack`, next to the live one
    in `t3_linalg`.

18a. `UT3Weights` and `UT3FrameWeights` have no `stack` or `unstack`, unlike their ragged twins
    (found by the validation run, 2026-12-04).

## Ragged and uniform

19. A tangent converted with `UT3Tangent.from_t3tangent(u)` cannot be added to one drawn at
    `UNIFORM_MANIFOLD.frame(UniformTuckerTensorTrain.from_t3(x))`: `ValueError`, different tangent
    spaces. The two frames differ by gauge. **(on a page: `ragged_uniform.md`, tangent section)**
20. `to_t3()` on a stacked uniform T3 whose ranks are the same everywhere still returns a tuple of
    unstacked T3s, not one stacked T3; likewise `to_t3tangent`. **(on a page)**
21. There is no backend function that converts a whole tangent vector between ragged and uniform.
    A backend user must read `N, nD, nU, rL, rR` off the frame supercores' shapes and pass them to
    `t3variations_to_ut3variations`. `from_t3tangent` does this internally; by the project's
    backend/frontend razor this may deserve a backend function. **(the workaround is on a page)**
22. `safety.frames_equal(frame_a, frame_b)` on frame objects raises `TypeError`; it wants `.data`.

## Tangent backend

23. The uniform backend has no function for the sum or scalar multiple of variations, and none for
    the norm. The arithmetic page adds the two variation supercores as arrays,
    `(u[0] + v[0], u[1] + v[1]) + u[2:]`, and writes the norm as
    `utv_corewise_inner(u, u, 0) ** 0.5`. **(on a page: `arithmetic.md`)**

## Contractions (refactor branch only; found by the second validation run, 2026-12-04)

24. `jet_contract` silently gives wrong coefficients when `order` is larger than a truncated
    operand's jet shape (documented). `jet_contract('PW,PW->PW', np.ones(4), np.ones(4),
    lens=GroupLengths(P=1, W=0, K=0, C=0), order=(5,), over_orders='loop')` returns
    `[1, 2, 3, 4, 3, 2]`; the series of `1/(1-s)^2` is `1, 2, 3, 4, 5, 6`.
25. `jet_contract` accepts only the group letters `P`, `W`, `K`, `C`; `contract` accepts any
    uppercase letter. A term of `P` alone raises; one writes `'PW'` with `W=0`.
26. `over_orders` has no default, and `GroupLengths` needs all four fields even when the string
    does not use `K`.
27. A stack transposed between operands, `contract('Cio,WCo->WCi', np.ones((2,3,4,3)),
    np.ones((5,3,2,3)), len_W=1)`, raises numpy's "operands could not be broadcast", not a
    library message.
28. `docs/glossary.md` still defines "jet" as order-stacked derivatives; on the branch a jet is
    Taylor coefficients. (The refactor's documentation slice, P19, presumably covers this.)

## Geometries (wave 1, 2026-12-04)

29. **`COREWISE.retract` on a manifold tangent vector returns a wrong point without raising.**
    `COREWISE.retract(0.001 * u)` with `u = MANIFOLD.randn(MANIFOLD.frame(x))` lands far from
    `x + 0.001 u` (further than ten times the length of the step), because the corewise retraction
    adds the variations to the frame's cores, and a manifold frame's cores are not the cores the
    corewise geometry expects. `MANIFOLD.retract` on a corewise vector does raise, in safe mode.
    **Nick (2026-12-04): this is an unusual operation; undecided whether to allow it with a
    warning, raise, or do something else. Look into it later.** A silent wrong answer, but not in
    the promoted set unless Nick says so. **(on a page: `tangent_vectors.md`, "The two
    geometries")**
