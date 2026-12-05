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
item 24 (`jet_contract`, documented behaviour). Found in wave 2, on both exports: items 30
(`align_padded` with non-minimal old ranks), 31 (`from_vector` on a too-long vector), 32
(`assume_orthogonal` with boundary TT ranks above 1) and 33 (a gradient of other ranks through
`tree_map` / optax). **High-priority bug fixes** (Nick,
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
   *Wave 2 (checking critique r1):* the leading boundary TT mask has its one real slot in the
   middle (index `r/2`, e.g. `[0,0,0,1,0,0]`). `norm` is 0 on every input tried (d = 2, 3, 4,
   stacked), also with `to_ut3(include_shift=True)`. `t.allclose(t)` is `False` because the
   difference norm is roundoff while the reference norm is 0.
B. **Backend `ut3_linalg.ut3_norm` (default, orthogonalizing) is wrong on the output of
   `ut3_add`**, which is not tail-squashed: 608.04 against a true 1630.08 for two random T3s of
   shape `(10, 11, 12)`. Right after `ut3_operations.ut3_squash_tails`, and the frontend
   `(ux + uy).norm()` is right because the frontend `+` squashes. The critic's narrowing: wrong
   exactly when a boundary TT mask is not `[True, False, ...]`; gaps on interior edges are
   harmless; `ut3svd` output is fine (it squashes first).
   *Wave 2 (checking critique r1; marginals writer 6):* a boundary prefix of rank 2
   (`[T,T,F,...]`) also breaks `ut3_norm`, which needs leading rank 1; `ut3_inner` is wrong only
   when a boundary mask is not a prefix; `use_orthogonalization=False` was right in every case.
   `ut3_add(x, ut3_scale(x, -1))` gives 662.7 for a true 0. `utv_to_ut3` is the other producer.
   `ut3_full_sum` is right on unsquashed `ut3_add` output.

A and B look like one cause (the orthogonalized uniform norm and inner product assume
prefix-form boundary masks). Suggested test to add: the exact-mask and garbage-padding tests of
`docs/contributor/testing_strategy.md`, applied to `ut3_norm` / `ut3_inner` on unsquashed input.
The checking page shows both and tells the reader to squash first.

C. Related, from the same review: in float32 (jax without x64) `allclose` with its default
   `rtol=1e-5` returns `False` on correct `t3svd` results of a 4-mode T3 for 8 of 8 seeds (the
   distance computed in compressed form carries 5e-5 to 9e-5 of roundoff relative to the norm),
   and the property checkers keep `atol=1e-9` on jax, so `frame.allclose(frame)` can be `False`.
   *Wave 2 (checking critiques r2, r3; outside_tools writer 7):* the float32 compressed-form
   roundoff grows with `d`: `‖z − s‖/‖s‖` up to 4.3e-6 at 3 modes, 1.4e-4 at 4, 1.3e-3 at 5 and
   3.5e-3 at 6, while the dense error stays below 3e-6, so no fixed `rtol` works (the page compares
   in float64). The checkers' residuals stay below 2.1e-6 up to 6 modes, so `atol=1e-5` suffices
   for them. After an optax step on a tangent's variations, `is_gauged()` is `False` (8.8e-9).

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
    *Wave 2 (create writer 7; tensor_trains critique r1 #4):* `t3svd_dense(T)` and `dense_ttsvd(T)`
    with no arguments likewise keep every rank the shapes allow (`(1, 10, 12, 1)` for true TT
    ranks `(1, 3, 2, 1)`). **(on pages: `create.md`, `tensor_trains.md`)**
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
    *Wave 2 (create critique r1 #2, #4):* zero variations: `fv_operations.fv_variations_zeros(
    fv_variation_shapes(frame))`. The uniform zero cannot be built from the frame alone (the
    variation masks are not on it); `(np.zeros_like(u[0]), np.zeros_like(u[1])) + u[2:]` from any
    variations `u` at that frame works.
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
    *Wave 2 (tensor_trains critique r1 #3):* so on a stacked uniform T3
    `ux.to_t3().to_tensor_train()` raises `AttributeError: 'tuple' object has no attribute
    'to_tensor_train'`, and `t3_to_tensor_train(ut3_to_t3(x))` raises numpy's inhomogeneous-shape
    `ValueError`; restack first with `TuckerTensorTrain.stack` / `t3_stack`. **(on a page:
    `tensor_trains.md`)**
21. There is no backend function that converts a whole tangent vector between ragged and uniform.
    A backend user must read `N, nD, nU, rL, rR` off the frame supercores' shapes and pass them to
    `t3variations_to_ut3variations`. `from_t3tangent` does this internally; by the project's
    backend/frontend razor this may deserve a backend function. **(the workaround is on a page)**
22. `safety.frames_equal(frame_a, frame_b)` on frame objects raises `TypeError`; it wants `.data`.
    *Wave 2 (checking writer 6b, critique r1 #4):* on a uniform frame `.data` raises too:
    `frames_equal(f.data, f.data)` gives `AttributeError: 'int' object has no attribute 'shape'`
    (the data holds the shape ints and masks); mask first with `ufv_apply_frame_masks`. **(on a
    page: `checking.md`)**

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
    *Wave 2 (tangent_vectors writer 1, critique r1 #6):* at a minimal-rank frame the distance was
    about 480 times the step. The refusal of `MANIFOLD.retract` is safe-mode only: under
    `safety.unsafe()` it runs on a corewise vector (relative error 1e-3 on that page's `x`).

## Wave 2: the nine pages written after the first four (2026-12-04)

From the writer notes and critiques of `create`, `tangent_vectors`, `checking`, `marginals`,
`outside_tools`, `ranks`, `numpy_jax` (review in progress), `orthogonalize` and `tensor_trains`.
Same on the released export and the refactor-head export unless noted. Items 30 to 33 (and 72)
were reproduced by hand on both exports before being listed.

### Silent wrong answers

30. **`T3Tangent.align_padded` with the old point's stored ranks returns a non-orthogonal frame,
    no error.** `x = randn((10,11,12), (3,5,2), (1,3,5,1))` (minimal TT `(1,3,2,1)`),
    `v = MANIFOLD.project_ambient(T3Frame.padded(x, (4,6,3), (1,4,5,1)), h)`:
    `v.align_padded(x.tucker_ranks, x.tt_ranks)[0].is_orthogonal()` is `False`; with
    `*x.minimal_ranks` it is `True`. When: in every case tried (d = 3, 4, 5; 4 seeds each), exactly
    when the stored TT rank at the last interior edge `r_{d-1}` exceeds its minimum and ranks grow.
    Excess only in a Tucker rank, the first or a middle TT edge, or no growth: orthogonal. Cause
    (writer): `T3Frame.padded` reduces `x_old` to minimal ranks first, so it "keeps the frame of
    `x_old`" only for a minimal `x_old`, and `align_padded` takes the old ranks unchecked. **(on a
    page: `ranks.md`)** Reported: ranks writer notes 7; critique r1 #1, #2; r2 new finding 1.
31. **`from_vector` reads only the start of a vector that is too long.**
    `TuckerTensorTrain.from_vector(xs.to_vector(), xs.shape, xs.tucker_ranks, xs.tt_ranks)` with
    `xs` stacked `(4,)` returns an unstacked T3 from the first 152 of 608 entries (not element 0:
    stacked vectors are core-major). One extra entry, or a too-small `stack_shape`, is accepted the
    same way; likewise `T3Tangent.from_vector`, `t3_from_vector`, `fv_variations_from_vector`. Too
    short raises numpy's `cannot reshape array of size 3 into shape (2,2,1)`. **(on a page:
    `outside_tools.md`, stacked T3s)** Reported: outside_tools writer 1; critique r1.
32. **`t3svd(..., assume_orthogonal=True)` truncates suboptimally on an input that passes the
    docstring's check.** 4 modes, `s = x + y` (TT ranks `(2,6,8,6,2)`),
    `sr = s.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()`:
    `sr.is_right_orthogonal()` is `True`, but `sr.t3svd(max_tt_ranks=2, assume_orthogonal=True)` has
    relative error 0.3026 against 0.2864 without the flag (seed 2; worse on 4 of 4 seeds). `t3svd`
    squashes the tails first, which undoes the right-orthogonality; `squash_tails()` before
    orthogonalizing makes them agree. Only with boundary TT ranks > 1. (On an input that is not
    right-orthogonal, the wrong result is the flag's documented contract: not counted.) **(on a
    page: `orthogonalize.md`)** Reported: orthogonalize writer 2; critique r1 #2.
33. **A gradient of other ranks goes through `jax.tree_util.tree_map` and optax silently when its
    shapes broadcast.** `x` at `((3,5,2),(1,3,2,1))`, `g` at Tucker ranks `(1,5,2)` (or TT ranks
    `(1,1,2,1)`): `tree_map(lambda p, q: p - 0.1 * q, x, g)`, and `optax.sgd(0.1)` update plus
    `apply_updates`, return a T3 at `x`'s ranks, no error. Tucker ranks `(2,5,2)` raise
    `ValueError`. jax compares only the tree structure (the number of cores). **(on a page:
    `outside_tools.md`)** Reported: outside_tools critique r1 #1.

### Create, save and load

34. `x.save('my_t3')` writes `my_t3.npz`, but `TuckerTensorTrain.load('my_t3')` raises
    `FileNotFoundError`; the `load` docstring says the extension "will be appended". **(on a page:
    `create.md`, "Save and load")** Reported: create writer 1.
35. The `.npz` format records no class or version, and loading with the wrong class gives
    unhelpful errors: `TuckerTensorTrain.load` on a `T3Tangent` file, `ValueError: too many values
    to unpack (expected 2)`; `T3Tangent.load` on a T3 file, `IndexError: tuple index out of range`;
    `UniformTuckerTensorTrain.load` on a ragged file, `ValueError: not enough values to unpack
    (expected 3, got 2)`. Reported: create writer 2.
36. `UT3Tangent` has no `save` / `load` (`T3Tangent`, `UT3Frame` and `UT3Variations` have them),
    and no `to_vector` / `from_vector`. **(on a page: `create.md`, the workaround)** Reported:
    create writer 3; tangent_vectors writer 6.
37. Rank arguments. The `TuckerTensorTrain.randn` docstring calls the ranks optional with default
    1; they are required, and numbers (`randn((10,11,12), 2, 3)`) raise `TypeError: object of type
    'int' has no len()`. The uniform `randn` / `zeros` accept numbers, and a number for the TT ranks
    sets the boundary ranks too (`[3 3 3 3]`). `UniformTuckerTensorTrain.ones` takes no ranks at all
    (`(shape, stack_shape=(), use_jax=False)`). Reported: create writer 4; critique r1 #10, r2 #1.
38. `from_canonical` returns boundary TT ranks equal to the CP rank (`(4, 4, 4, 4)` for 4 terms),
    so `has_minimal_ranks` is `False`; the docstring example shows it. **(on a page: `create.md`,
    with `squash_tails`)** Reported: create writer 6; critique r1 #9.
39. On a stacked T3, `size` is one element's (1320 for `stack_shape=(4,)`) while `data_size` counts
    the whole stack (608). **(on a page: `create.md`)** Reported: create writer 5.
40. `UniformTuckerTensorTrain` has no `size`, `data_size`, `core_shapes`, `to_vector`,
    `from_vector` or `has_numerically_minimal_ranks` (the source calls the missing `from_canonical`
    / `from_tensor_train` deliberate). Reported: create writer 8; checking writer 7.
41. `TuckerTensorTrain.t3svd_dense(Xs)` on a stacked dense array reads the stack axes as modes
    (`stack_shape=(4,)` in, `stack_shape () shape (4, 10, 11, 12)` out), while `from_canonical` and
    `from_tensor_train` read the stack from leading axes. The result is a correct decomposition of
    the array as given, so it is not counted as a wrong answer; `stack_shape=` must be passed (then
    `rtol` / `atol` raise `ValueError`). Backend `dense_t3svd` the same. **(on a page: `create.md`,
    stacked section)** Reported: create critique r1 #1.

### Flat vectors and jax pytrees

42. `T3Tangent.from_vector` (also `T3Variations.from_vector`, `fv_variations_from_vector`) returns
    views of a numpy input vector, so writing into the vector changes the tangent;
    `TuckerTensorTrain.from_vector` copies. **(on a page: `outside_tools.md`)** Reported:
    outside_tools writer 2; critique r1.
43. `T3Tangent.data_size` counts the frame (390 in the page's example), while `u.to_vector().size`
    is 152. **(on a page: `outside_tools.md`)** Reported: outside_tools writer 3.
44. Stacked `to_vector` is core-major (stack axes inside each core), so the first one-element's
    worth of entries is not the first element; consistent with `from_vector`. **(on a page:
    `outside_tools.md`)** Reported: outside_tools writer 4.
45. No flat-vector helper for uniform objects in either layer. Rebuilding a `UT3Tangent` needs the
    padded sizes read off the supercores: the defaults of `t3variations_to_ut3variations` /
    `from_t3tangent` shrink to the ragged ranks and then fail the same-frame check ("different rank
    masks"). **(the route is on a page: `outside_tools.md`)** Reported: outside_tools writer 9.
46. Raw uniform data in jax tree utilities. `tree_map(lambda p, g: p - 0.1 * g, ux.data,
    ugx.data)[2]` is `(9.0, 9.9, 10.8)` and the masks become float64, with no error (a later
    `ut3_to_dense` raises `TypeError: slice indices must be integers ...`). Silent, but the call is
    jax's on a plain tuple, so not counted with the library's wrong answers. Likewise
    `backend.common.tree_to_jax(uniform_data)` converts the shape and masks: eager calls work, a
    jitted closure raises `TracerArrayConversionError`; no backend helper converts the supercores
    only. **(on pages: `outside_tools.md`, `numpy_jax.md`)** Reported: outside_tools writer 5,
    critique r1 #6; numpy_jax writer 4, critique r1 #3.
47. `tree_map` / optax over a `T3Tangent` updates the frame too (a pytree leaf, by design): the
    frame becomes `frame - 0.1 * frame`, and a later `u_new + u` raises the same-frame error. **(on
    a page: `outside_tools.md`, maps over `u.variations`)** Reported: outside_tools writer 6.
48. `jax.flatten_util.ravel_pytree(x)` is float32 when x64 is off; on a tangent it includes the
    frame (390 entries against 152), on a uniform T3 the padding (315 against 152). **(on a page:
    `outside_tools.md`)** Reported: outside_tools writer 8; critique r1 #5.

### NumPy and JAX

49. `x.to_jax().to_numpy()` stays float32 (`common.to_numpy` is `np.array`). **(on a page:
    `numpy_jax.md`)** Reported: numpy_jax writer 1.
50. Errors under `jit` that do not say why. A traced rank cap,
    `jax.jit(lambda x, r: x.t3svd(max_tt_ranks=r)[0])(x, 2)`, raises `TypeError: iteration over a
    0-d array` (ragged and uniform); a tolerance, `jax.jit(lambda x: x.t3svd(rtol=1e-2)[0])(x)`,
    raises jax's raw `ConcretizationTypeError` ("the `int` function"). The uniform `t3svd` has no
    `rtol` (`TypeError`). **(on a page: `numpy_jax.md`)** Reported: numpy_jax writer 2, 3;
    critique r1 #6.
51. `jax.vmap(lambda x: x.norm())(xs)` on a stacked `TuckerTensorTrain` (also `T3Variations`)
    raises `AttributeError: 'object' object has no attribute 'shape'` on jax 0.4.30, from
    `validate` in the pytree unflatten (old jax passes `object()` placeholders); it works on jax
    0.10.2. Reproduced on both exports. `jax.vmap` over `xs.data`, rebuilding inside, works on both.
    **(on a page: `numpy_jax.md` teaches the `.data` route)** Reported: numpy_jax critique r1 #1.
52. Smaller: `tree_to_jax(u.data)` on a `T3Tangent` raises `TypeError` (the data is a pair of
    objects; `(frame.data, variations.data)` works); there is no backend `tree_to_numpy`;
    `common.to_numpy` and `common.is_jax_ndarray` are lambdas, so the API reference cannot link
    them. (Under `jit`, `MANIFOLD.inner` on ungauged variations returns the coordinate inner
    product with no error: by design, checks skip under a trace; shown on `numpy_jax.md`.)
    Reported: numpy_jax writer 5, 6; critique r1 #7.

### Checking and comparing

53. Comparing uniform and ragged: `ux.allclose(x)` raises `AttributeError: 'TuckerTensorTrain'
    object has no attribute 'supercores'`; `x.allclose(ux)` raises numpy's `UFuncTypeError`
    ("Cannot cast ufunc 'svd_s' input from dtype('O')"). Related to item 3. **(on a page:
    `checking.md`)** Reported: checking writer 3.
54. The default comparison tolerance follows jax-ness, not dtype: with float32 numpy cores,
    `x32.allclose(x)` is `False` (rtol 1e-9 against a 1e-7 difference). `to_dense()` of float32
    numpy cores returns float64. Reported: checking writer 5.
55. `T3Frame.allclose` and `T3Variations.allclose` are each defined twice in
    `frame_variations_format.py`; the one in effect has a fixed `rtol=1e-9` (not the jax-aware
    default) and the reference `‖other‖`, not the larger norm. `UT3Frame.allclose` uses the
    jax-aware default. Reported: checking writer 6; critique r1 #1.
56. `T3Tangent.allclose` / `UT3Tangent.allclose` compare coordinates, so one tangent vector in two
    gauges is not `allclose` (`g.allclose(MANIFOLD.project_oblique(g))` is `False`); documented as
    "same tangent vector". **(on a page: `checking.md`)** Reported: checking writer 4.

### Tangent vectors

57. The variations from `t3_orthogonal_representations(x)` (and the uniform twin), paired with the
    frame, represent `2d * x` and are not gauged: `T3Tangent(*t3_orthogonal_representations(x))
    .to_dense()` is `6 * X` at d = 3. The glossary says they include the base-point term; a user who
    takes both outputs as "x as a tangent vector" gets the wrong tensor. **(on pages:
    `tangent_vectors.md`, `orthogonalize.md`)** Reported: tangent_vectors writer 2, critique r1;
    orthogonalize critique r2.
58. `MANIFOLD.retract(0.01 * MANIFOLD.randn(MANIFOLD.frame(xn)))` at the non-minimal
    `xn = randn((6,6,6), (4,4,4), (1,2,2,1))` returns Tucker ranks `(4, 4, 2)`, neither the frame's
    `(4, 4, 4)` nor the minimal `(2, 4, 2)`, while the docs say it "drops the numerically redundant
    rank". (Writer's observation; not re-run.) Reported: tangent_vectors writer 4.
59. `UNIFORM_MANIFOLD.project_ambient(frame, Y)` with a dense `Y` raises `TypeError`; the ragged
    one accepts dense arrays (documented). **(on a page: `tangent_vectors.md`, the route through
    the ragged layer)** Reported: tangent_vectors writer 3.
60. `T3Frame.is_consistent` differs between the exports (released: densifies, `<= rtol * ‖right‖`;
    branch: a cached core-wise residual with `max(1, ‖right‖)`); `consistency_residual` is
    branch-only. The pages avoid both. Reported: tangent_vectors and checking writer notes.

### Ranks and rank growth

61. `T3Frame.padded`'s orthonormal completion is the same on every call and ignores `np.random`;
    only `seed=` changes it. Reported: ranks critique r1 #6.
62. `ufv_aligned_padded_frame` compacts by default to the widths of the grown point padded to its
    own ranks, not to `x_old`'s padding; a grown point kept at wider padding needs
    `level_widths=ufv_frame_widths(N, n_pad, r_pad)`. **(on a page: `ranks.md`)** Reported: ranks
    writer 8; critique r1 #3.
63. The signature comment of the frontend `ufv_aligned_padded_frame` gives `level_widths` as
    `(WU, WD, WL, WR)`; `ufv_frame_widths` and the backend use `(WD, WU, WL, WR)`. The ragged
    `fv_aligned_padded_frame` and its uniform twin are module functions in
    `frame_variations_format`, not re-exported and not beside `T3Frame.padded`. Reported: ranks
    writer 4, 5.
64. `TuckerTensorTrain.zeros((10,11,12), (0,0,0), (1,0,0,1)).has_minimal_ranks` is `False`: its
    `minimal_ranks` is `((0,0,0), (1,0,0,0))` (last boundary rank 0, first 1). The padded-frame code
    uses this T3 as the zero tensor. Reported: ranks writer 1.
65. `resize` to smaller ranks truncates the cores (documented): relative error 0.21 for
    `x.resize(x.shape, (2,5,2), (1,3,2,1))` against 0.06 for `x.t3svd(max_tucker_ranks=(2,5,2))`.
    The name gives no hint. **(on a page: `ranks.md`)** Reported: ranks writer 2.
66. `continuation_ranks` grows every edge when no edge stands out (the documented fallback), so
    `tau=100` grows all of them, the opposite of what a larger `tau` suggests; on generic random
    points this is the usual case. **(on a page: `ranks.md`)** Reported: ranks writer 3; critique
    r1 #4.
67. `compute_manifold_dim(shape, ux.tucker_ranks, ux.tt_ranks)` with a uniform stack's rank arrays
    raises `TypeError: only 0-dimensional arrays can be converted to Python scalars`; one call per
    element is needed. No uniform `resize` or `continuation_ranks` (deliberate,
    `rank_continuation.md`). Reported: ranks critique r1 #8; writer 6.

### Marginals

68. `x.sum(axis=3)` on a 3-mode T3 raises `ValueError: axis 3 out of range for 3 stack axes`: the
    axis counts modes, the message says stack axes. Reported: marginals writer 1.
69. `UniformTuckerTensorTrain.sum(axis=1)` raises `NotImplementedError` (documented); no uniform
    partial sum exists, frontend or backend. `T3Tangent` / `UT3Tangent` have no `sum`
    (`AttributeError`; go through `to_t3` / `to_ut3`). **(on a page: `marginals.md`)** Reported:
    marginals writer 2, 4.
70. `xs * W` with `xs` stacked `(4,)` and `W` unstacked raises `ValueError: t3m stack_shape
    mismatch: (4,) vs ()`, naming `t3m`, which the user did not call. Reported: marginals writer 3.
71. No function weights a mode's index (scales Tucker core `i` along its `N` axis); the page does it
    by hand (`B * w`; the uniform spelling needs a reshape to broadcast over a stack). A helper such
    as `t3_scale_modes(x, ws)` was suggested. Reported: marginals writer 5; critique r1 #2.
72. NaN or inf in uniform padding is not "don't care". Weights padded with `nan` or `inf` and
    multiplied into the Tucker supercore: `ut3_sampling.ut3_full_sum` returns `nan` on the released
    library, the right value on the branch (main masks by multiplying, the branch selects). With
    `nan` in a supercore's rank padding, `ut3_to_dense` is all `nan` and `ut3_norm` raises
    `LinAlgError`, on both exports. Finite garbage is fine. The wrong value is a visible `nan`, so
    not counted as silent. **(the page says "pad with zeros": `marginals.md`)** Reported: marginals
    critique r1 #1; widened here.

### Orthogonalizing

73. `is_left_orthogonal()` is `True` with boundary TT ranks above 1, but the center core then does
    not hold the norm: `s = x + x` (TT ranks `(2,6,4,2)`), `y = s.orthogonalize_relative_to_tt_core(2)`
    gives `‖y.tt_cores[2]‖` 1082.9 against `s.norm()` 1531.4. No orthogonalization squashes the
    tails (`t3svd` and `norm` do). **(on a page: `orthogonalize.md`, with `squash_tails`)**
    Reported: orthogonalize writer 1; critique r1.
74. The frontend has no single call for the left or right form (the backend has
    `t3_left_orthogonalize` / `t3_right_orthogonalize`), and `left_orthogonalize_tt_cores()` alone
    does not give it (`is_left_orthogonal()` is `False`). The uniform layer has no
    `orthogonalize_relative_to_*` and no single SVD steps (`ut3_orthogonal_representations` gives
    every relative form's core). Reported: orthogonalize writer 3, 4; critique r1 #1.
75. Docstrings: `T3Frame.orthogonalize` opens with "Orthogonal, minimal-rank representation", but
    `COREWISE.frame(randn((4,5,6), (6,6,6), (1,9,9,1))).orthogonalize().has_minimal_ranks` is
    `False`. `down_svd_tucker_core`'s `ii` says "index of TT core" and its `ss` says `ss[ii].shape`;
    `up_svd_tt_core`'s See Also lists itself, not `right_svd_tt_core`. Reported: orthogonalize
    writer 5, 6.

### Tensor trains

76. A transposed Tucker factor is caught only when it is not square: `TuckerTensorTrain((S, B1),
    tt)` and `((S.T, B1), tt)` with square `S` both construct and give different tensors. Not
    detectable from shapes; a docstring note was suggested. **(on a page: `tensor_trains.md`)**
    Reported: tensor_trains writer; critique r1.
77. `from_tensor_train` on tensor-ring cores (`r_0 = r_d > 1`) gives the open-boundary sum, not the
    trace (documented as "vectors of ones"); no ring helper. **(on a page: `tensor_trains.md`, a
    slice-and-sum recipe)** Reported: tensor_trains writer; critique r1 #7.
78. Argument order differs: frontend `x.t3svd(max_tucker_ranks, max_tt_ranks, ...)`, backend
    `t3svd(x, max_tt_ranks, max_tucker_ranks, ...)`. Reported: tensor_trains writer.
79. Stale docstrings: the See Also of `dense_tucker_svd` names `tt_svd_dense`, `t3_svd_dense`,
    `t3_svd`, and of `dense_ttsvd` `t3_svd_dense`, `t3_svd` (now `dense_ttsvd`, `dense_t3svd`,
    `t3svd`); `tt_change_core_shapes(tt, new_tucker_ranks, new_tt_ranks)` takes mode sizes second on
    a plain train; `tt_right_orthogonalize` has no docstring; `t3_to_ut3` does not say that it makes
    the boundary TT ranks 1 (it does). Reported: tensor_trains writer; critique r2.

## From the check of the orthogonalize page's claim at non-minimal ranks (2026-12-04)

80. `has_numerically_minimal_ranks()` returns `True` on a zero tensor (found by the agent that
    checked the orthogonal-core claim; not reproduced a second time).
81. Not a wart, a fact worth knowing: for structurally non-minimal input, the variation core
    `t3_orthogonal_representations(x)[1].tt_variations[k]` can be smaller than the core
    `x.orthogonalize_relative_to_tt_core(k).tt_cores[k]` (shapes `(1, 3, 3)` against `(1, 3, 6)`;
    141 of 1992 pairs). Both are valid relative forms.

The claim itself ("after orthogonalizing relative to one core, with boundary TT ranks 1, that
core's norm is the tensor's norm and its SVD at each edge gives the tensor's singular values")
holds for every T3, minimal ranks or not: 7968 norm checks and 15936 singular-value comparisons
on both exports, no failures. The orthogonalization never pads; a rank the shapes cannot support
shrinks. Numerically redundant rank is kept and appears as trailing zero singular values.
