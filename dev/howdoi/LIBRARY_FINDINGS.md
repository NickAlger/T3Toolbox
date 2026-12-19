# Library behaviours found while writing the "How do I ...?" pages

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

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
`tree_map` / optax). Found in wave 3, on both exports: items 82 (`from_t3` with `n` / `r` below
the ranks truncates), 83 (`randn` with rank sequences of the wrong length), 84 (`x + ux`, a ragged
T3 plus a uniform one) and 85 (`MANIFOLD.frame(ux)`). **High-priority bug fixes** (Nick,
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

_Both A and B are fixed (2026-12-12, slice 2b of the redesign, `dev/archive/simplification_redesign_2026-12-14/design/PLAN.html`): the uniform orthogonalization
keeps its input end masks and the uniform norm closes the legs before orthogonalizing. Checked on A's input: `norm()`
now equals the dense norm. The pages' squash-first advice was removed in the same change._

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
   *Wave 3 (reproducible critique r2 #1; re-run on both exports):* two uniform tangent vectors
   that are one tensor compare unequal: `x` of shape `(6, 7, 8, 9)`, `z = x.t3svd()[0]`,
   `u = UNIFORM_MANIFOLD.randn(frame(ux))`, `m = UNIFORM_MANIFOLD.transport(u, frame(uz))`:
   dense equal, `u.to_ut3().allclose(m.to_ut3())` is `False`, after `squash_tails()` `True`.
   **(on a page: `reproducible.md`, the squashed spelling)**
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
   *Wave 3 (errors writer 6):* `ux + x` and `ux.inner(x)` give `AttributeError: 'TuckerTensorTrain'
   object has no attribute 'N'`; `x.inner(ux)` a clear `NotImplementedError`. More in item 109.
6. Uniform `inner` does not check `stack_shape`: a stacked `.inner(unstacked)` silently
   broadcasts. The ragged `inner` raises.
7. `UT3Tangent` and `T3Variations` (and `UT3Variations`) have no `/`; `T3Tangent` does. The pages
   use `0.25 * u` everywhere for this reason.
8. Ragged `+` leaves the boundary TT ranks at 2; uniform `+` squashes them to 1.
   `ut3_add` and `ut3_sum_stack` (backend) do not squash; the frontend does.
9. Stacked `xs * np.array([2., 3.])` (one scalar per stack element) raises: the frontend wants a
   dense array of shape `stack_shape + shape`. The backend `t3_scale(xs.data, s[:, None, None])`
   does scale per element, by broadcasting, undocumented.
   *Closed (matcher arc, 2026-12-15):* `s` of shape `()` or `C` on both layers (`*`, `/`, ragged `+`, `-`;
   `t3_scale`, `t3_plus_scalar`, `ut3_scale`), lined up with the stack axes; `s[:, None, None]` is refused.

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
    *Wave 3 (compress writer; critique r1 #3):* a tolerance with a cap is not minimal either:
    `t3svd_dense(T, rtol=1e-8, max_tt_ranks=4)` on the compress page's 4-mode function gives Tucker
    ranks `(5, 5, 5, 4)`, TT `(1, 4, 4, 4, 1)`, `has_minimal_ranks == False` (writer's run, not
    re-run). With both, each edge gets at most the smaller of the two ranks, sometimes less.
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
    *Wave 3 (errors writer 12, 14; critique r1 #2; re-run on both exports, both envs):* the message
    depends on numpy and on the input. numpy 2.4: always `inhomogeneous shape`. numpy 1.22 (`tttt`):
    `stack((x, x + x))` gives `Inconsistent TuckerTensorTrain. tt_cores[0] has less than 3 indices.
    shape=(2,)`; `stack((x, y2))` (ranks `(2,3,2),(1,2,2,1)`) gives `could not broadcast input array
    from shape (3,3) into shape (1,)`; a stacked 4-mode pair `... from shape (2,3,5) into shape
    (2,)`. **(on a page: `errors.md`, the table quotes all three)**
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
    *Wave 3 (modes critique r1 #1; re-run on both exports):* so the ragged route for segmenting or
    joining a stacked uniform T3 fails: `ux.to_t3().segment(1, 3)` gives `AttributeError: 'tuple'
    object has no attribute 'segment'`, `t3_to_ut3(t3_concatenate([ut3_to_t3(x), ut3_to_t3(y)]))`
    `... no attribute 'shape'`. There is no uniform segment or join. **(on a page: `modes.md`, a
    supercore slice and a supercore join)**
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
    *Wave 3:* `TuckerTensorTrain.ones` takes no ranks either. Rank sequences of the wrong length:
    item 83. Numbers: `randn(shape, (3,5,2), 3)` gives `'int' object is not subscriptable`;
    `stack_shape=4` gives `unsupported operand type(s) for +: 'int' and 'tuple'` (`randn`, `ones`)
    and `'int' object is not iterable` (`MANIFOLD.randn`). (errors writer 3; critique r1 #11)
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
    *Wave 3 (safety writer 4; critique r1 #2, r2):* under `grad` / `vmap` a check is skipped if any
    one operand is traced: with `g = COREWISE.randn(frame)` (ungauged),
    `jax.grad(lambda s: MANIFOLD.inner(s * u, g))(1.0)` returns, while
    `jax.grad(lambda c: c * MANIFOLD.inner(u, g))(1.0)` raises. As documented in
    `safety._inside_jax_trace`. **(on a page: `safety.md`, in prose)**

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

## Wave 3: the seven pages written after wave 2 (2026-12-04)

From the writer notes, critiques and responses of `weights`, `safety`, `shared_factors`, `modes`,
`errors`, `compress` and `reproducible`. Every candidate silent wrong answer was re-run on both
exports (scripts in the session scratchpad, `findings3/`); results were identical on both unless
noted. Items 86, 87, 95, 102, 103 and 115 are silent too, but are the caller's contract or by design,
so they are not in the promoted set.

### Silent wrong answers

82. **`UniformTuckerTensorTrain.from_t3(x, n=3)` with a Tucker rank 5 truncates the cores, no
    error.** Ranks `[3 3 2]`, dense not equal to `x`; `from_t3(x, r=2)` likewise (`[1 2 2 1]`).
    Backend `t3_to_ut3` is the same (its signature comment says "pass to force a larger pad").
    `N` too small does raise. The `stack` error message suggests `from_t3(x, n=, r=)`. **(on a page:
    `errors.md`, prints `False`)** Reported: errors writer 15; critique r1 #8.
    **Fixed 2026-12-06:** `t3_to_ut3` and every ragged-to-uniform converter (weights, frame,
    variations, frame weights, tangent) raise `ValueError` on a padded size below what it pads;
    `errors.md` now shows the refusal.
83. **`TuckerTensorTrain.randn` with rank sequences of the wrong length makes another T3.** It takes
    `d` from the Tucker ranks: `randn((10,11,12), (3,5), (1,3,2,1))` has shape `(10, 11)`, TT ranks
    `(1, 3, 2)`; an extra TT rank or a longer shape is dropped. `IndexError: tuple index out of
    range` for `d` TT ranks, a shorter shape, or Tucker and TT ranks swapped. `zeros` checks all of
    these (`Wrong number of TT ranks.` / `Wrong number of Tucker ranks.`); the uniform `randn` gives
    `rank spec has shape (3,), expected ...`. **(on a page: `errors.md`)** Reported: errors writer
    1, 2; critique r1 #1.
84. **`x + ux`, `x - ux`, `x * ux` (ragged T3 with a uniform one) return a broken T3.** The scalar
    branch: `x + ux` has ranks `((4,6,3),(2,4,3,2))`, as `x + 1.5`; `x * ux` keeps `x`'s ranks; one
    Tucker core has dtype `object`. Fails later: `to_dense()` `TypeError: unsupported operand
    type(s) for +: 'float' and 'UniformTuckerTensorTrain'` (numpy 1.22: `invalid data type for
    einsum`), `norm()` `UFuncTypeError`. Same mechanism as item 3. **(on a page: `errors.md`)**
    Reported: errors writer 4; critique r1 #5, r2.
85. **`MANIFOLD.frame(ux)` returns the frame of `x` zero-padded to the padded size.** For `x` of
    shape `(10, 11, 12)`, the frame has shape `(12, 12, 12)`; its T3 equals `X` zero-padded, and
    `MANIFOLD.randn` on it runs. The reverse, `UNIFORM_MANIFOLD.frame(x)`, raises `ValueError: not
    enough values to unpack (expected 4, got 2)`. **(on a page: `errors.md`)** Reported: errors
    writer 5; critique r1 #5.

### Weights

86. Reciprocal weights after a lossless `t3svd()` that kept a zero singular value. With
    `zr, a, b = z.t3svd()`, `t3_weighted_norm(zr, T3Weights(a, b).reciprocal())`: for `z = x` it is
    8.17e-14; for `x.resize(..., (4,6,3), (1,4,3,1))` and `x + 0*y` it raises `LinAlgError: SVD did
    not converge` (inf weights); for `0.5*(x + x)`, the same tensor as `x`, it returns 5.2e69 (min
    σ 6.6e-32), no warning. `t3svd(rtol=1e-10)` first gives 8.17e-14 in all three; `σ` and `sqrt(σ)`
    are unaffected. The page's advice (round with a tolerance first) makes this the caller's
    contract. **(on a page: `weights.md`)** Reported: weights critique r1 #4, r2 #7, r3.
87. `from_t3svd(x)` weights on the cores of an unrounded `x`. On a minimal-rank random `x`,
    `s.is_consistent_with(x)` is `True` and `t3_weighted_norm(x, s)` is 9.0e20 against 9.6e22 on
    `x.t3svd()[0]` (same tensor). The checks compare only the widths and the stack: a non-minimal
    `x + y` raises (`weight widths do not match the train ranks`), a wrong gauge passes. Caller's
    mistake; the `from_t3svd` docstring speaks of the gauge only for the tangent metric. **(on a page:
    `weights.md`)** Reported: weights critique r1 #2; writer 7. Docs that model it: item 91.
88. Weight stacks. `T3Weights.from_t3svd(xs).unstack()[1].is_consistent_with(xs)` is `False`, while
    `t3_weighted_norm` / `t3_absorb_weights` accept and broadcast it (the frontend guard allows stack
    `()`, the backend `t3_weights_consistent` wants the exact stack; reproduced). An unstacked
    `T3FrameWeights` on a `C`-stacked tangent raises instead. `fv_absorb_weights` on bare variations
    accepts a `K + C` metric (nothing to check against). **(on a page)** Reported: weights writer 1;
    critique r1 #8, #9.
89. `uw.concatenate(uwy).is_consistent_with(ux + uy)` is `False`: the frontend uniform `+` squashes
    the boundary TT ranks, the concatenated weights keep 2; they fit the backend `ut3_add`. So the
    `+` / `concatenate` duality holds on ragged only. **(on a page)** Reported: weights writer 2.
90. Uniform weights divided by hand (`1.0 / uwpad.tucker_weight_supercore`, so inf in the padding)
    make `ut3_weighted_norm` raise `LinAlgError: SVD did not converge`, not give `nan` (writer's run).
    The ragged backend has no reciprocal or square-root function for weights; the uniform one has
    `ut3_reciprocal_weights` / `ufv_reciprocal_weights`. Reported: weights writer 4, 5.
91. Docs and docstrings that model the pairings item 87 and the weights page warn against:
    `docs/weighting.md` lines 33-34 (`from_t3svd(x)` absorbed into an unrounded `x`, commented "a
    minimal-rank point") and its uniform example; the `T3Weights` and `UT3Weights` class docstrings;
    the `T3Tangent.absorb_weights` and `UT3FrameWeights` docstrings (a singular-value metric on the
    default frame, `t3_orthogonal_representations(x)`, which weighting.md calls the wrong gauge);
    `docs/howdoi/ragged_uniform.md#weights`. On `MANIFOLD.frame(x)` the plain-σ weighted norm differs
    from the `t3svd` frame's by 7-40%, the reciprocal's by 7.8e-9 to 2e-2. Reported: weights writer
    3, 7, 8; critique r1 #1, r2.

### Safety

92. The gauge-scale surprise. `u, v = MANIFOLD.randn(fr), MANIFOLD.randn(fr)`, `un = u + 1e-10 * v`,
    then `with t3t.unsafe(): d = un - u`: back in safe mode `d.is_gauged()` is `False`
    (`gauge_residual` 8.4e-8, against 8e-18 when built in safe mode, same coordinates) and
    `MANIFOLD.norm(d)` raises. At `1e-8` it passed here (residual 6.6e-10) and fails on 4 of 9
    inputs (critique); at `1e-6` never. Also for a difference built under `jit` or rebuilt by
    `tree_map`. Documented (numerical_contracts.md, "The gauge-check scale"); a false refusal, not a
    wrong value. **(on a page: `safety.md`)** Reported: safety writer 1; critique r1 #5, r2.
93. `is_orthogonal` / `is_gauged` keep `atol=1e-9` inside `safe(rtol_numpy=1e-6)` and on jax
    arrays, while `allclose` and the safe-mode checks follow the ambient tolerance: `MANIFOLD.project`
    succeeds on a frame with orthogonality residual 3.6e-7 and its result is not `is_gauged()`.
    `has_shared_tucker_factors` has its own `rtol=1e-9`. **(on a page)** Reported: safety writer 2;
    critique r1 #3.
94. The controls. `safe()` with no arguments resets to the defaults, not to an enclosing
    `safe(rtol_numpy=1e-6)`. `safe(None, None)` is not unsafe mode: `current_safety()` shows `None`
    tolerances and the first check raises `TypeError: '<=' not supported between instances of
    'float' and 'NoneType'` (reproduced). `set_default_safety` inside a `with` block is undone on exit;
    a thread started inside `unsafe()` runs in safe mode (documented). **(on a page)** Reported:
    safety writer 3, 5; critique r1 #7.
95. In unsafe mode `u + v` at frames of two points with the same ranks returns
    `T3Tangent(u.frame, u_var + v_var)`, not `U + V`; by design. **(on a page: `safety.md`)**
    Reported: safety writer 6.
96. `docs/numerical_contracts.md` line 169 lists `resize(…, sharing=…)` as "(ragged and uniform)";
    `UniformTuckerTensorTrain` has no `resize` (nor `continuation_ranks`, `share`) in either export.
    Reported: safety writer 7; critique r1 (disagreements).

### Shared factors

97. `minimal_ranks` / `has_minimal_ranks` ignore sharing:
    `randn((10,10,12), (3,3,2), (1,2,2,1)).share((0,0,1), max_tucker_ranks=3)` has ranks
    `((3,3,2),(1,2,2,1))` and `has_minimal_ranks == False`, while
    `get_minimal_ranks(..., sharing=)` returns those ranks. No `sharing=` on the property. **(on a
    page: `shared_factors.md`)** Reported: shared_factors writer 2; critique r1.
98. `u.tangent_space_dimension` of a tangent of `shared_manifold((0,0,1))` at that point is 69, the
    unshared count; `manifold_dim(x.structure, sharing=)` and the span of 150 random tied vectors
    are 55 (reproduced). The docstring says "the fixed-rank manifold dimension", and the tangent
    does not carry the sharing, so not counted as wrong. **(on a page)** Reported: shared_factors
    writer 5; critique r1.
99. `u.to_t3()` (and `include_shift=True`) of a tied vector is the right tensor with untied factors:
    here Tucker ranks `(5, 6, 4)`, so `has_shared_tucker_factors` raises `ValueError` (group ranks
    differ); on other inputs the ranks agree and it returns `False`. `T3Tangent.to_t3` has no
    `shared_data`; the backend `tv_to_t3(..., shared_data=geom.shared_frame_data(frame))` ties.
    **(on a page)** Reported: shared_factors writer 8; critique r1 #3, r2.
100. Silent ties and unties (documented or by design): `shared_manifold(s).frame(y)` ties an untied
    `y` by group mean (`frame.to_t3().allclose(y)` is `False`); plain `t3svd()`,
    `rank_adjustment_sweep()`, `resize()` and `MANIFOLD.retract` untie a tied T3;
    `shared_corewise(s).retract` ties an untied vector without a check.
    `has_shared_tucker_factors` raises rather than returning `False` when group ranks differ.
    **(on a page)** Reported: shared_factors writer 1, 3, 4; critique r1 #9; safety critique r1 #1.
101. `shared_corewise(s).transport` exists as an attribute (`hasattr` is `True`) but calling it
    raises `AttributeError: transport is a manifold-geometry operation` (the safety critique and
    response each saw half of this).
102. The backend's grouped `t3_svd.t3svd(y.data, sharing=(0,0,1))` on an untied `y` returns a
    different tensor, no error (reproduced): the backend never checks, by design; the check is
    `backend.sharing.t3_sharing_residual`. **(on pages: `shared_factors.md`, `safety.md`)**
    Reported: shared_factors writer 6; safety critique r1 #4.
103. `fv_share_tucker_variations_corewise(u.variations.data, groups)` with manifold variations
    raises numpy's `operands could not be broadcast together with shapes (4,10) (2,10)`; the
    uniform twin runs silently (the padded shapes agree) and averages slices of different real
    widths (reproduced). Both want corewise variations; neither says so. Reported: shared_factors
    writer 7.
104. No uniform `share`, `resize` or `continuation_ranks`; no frontend tie for uniform T3s:
    `UniformTuckerTensorTrain(*ut3_tie_tucker_factors(ux.data, s))` raises `AttributeError: 'tuple'
    object has no attribute 'data'` (the masks must be wrapped in `UT3Masks`; item 110).
    Reported: shared_factors writer 9; critique r1 #5.

### Modes

105. `UniformTuckerTensorTrain.from_t3(s)` / `t3_to_ut3(s)` squash by default: a segment
    `x.segment(0, 2)` with TT ranks `(1, 3, 2)` becomes `[1 3 1]`. The dense tensor is unchanged
    (reproduced), but the open bond is summed and the piece no longer joins;
    `squash_tails=False` keeps `[1 3 2]`. **(on a page: `modes.md`)** Reported: modes writer 1.
106. A reversed tangent vector is not gauged: `MANIFOLD.randn(MANIFOLD.frame(x)).reverse()
    .is_gauged()` is `False` (residual 0.16; 0.16 to 0.30 in the critique), so `MANIFOLD.norm`
    raises in safe mode; `UT3Tangent.reverse` the same. Yet under `unsafe()` its coordinate
    `MANIFOLD.inner` / `norm` match the dense values to 5e-16 (8 cases, d = 3, 4, reproduced): the
    refusal is stricter than needed here. **(on a page: `modes.md`, `project_oblique`)** Reported:
    modes writer 2; critique r1.
107. `x.segment(1, 10)` on 3 modes clamps to modes 1..2 (slice semantics); `x.segment(5, 10)`
    raises `Empty TuckerTensorTrain not supported. 0 = len(tucker_cores)`. The frontend `segment`
    needs both arguments, the backend `t3_segment` accepts `None`. `t3_concatenate`'s message names
    the pieces `x` and `y` for any number of pieces. Reported: modes writer 5, 6, 7.
108. Missing or mismatched: no backend reverse for ragged T3 data or variations; no `reverse` on
    `UT3Weights` / `UT3FrameWeights`; `T3Weights.concatenate` (direct sum, the weights of `x + y`)
    shares its name with mode concatenation; `T3Frame.reverse()` of the frame at `x` is `allclose`
    but not `corewise_equal` to `MANIFOLD.frame(x.reverse())`. Stale docstring:
    `UT3Tangent.reverse` says it "will commute with `to_dense` ... once the doubled-rank conversion
    lands"; it already does. Reported: modes writer 3, 4, 8, 9.

### Errors and messages

109. Mixing ragged and uniform (extends item 5): `uu + u` (uniform tangent plus ragged) gives
    `'T3Variations' object has no attribute 'masks'`; `u + uu` `'int' object has no attribute
    'shape'`; `MANIFOLD.randn(uframe)` `'UT3Frame' object has no attribute 'variation_shapes'`;
    `UNIFORM_MANIFOLD.randn(frame)` `'T3Frame' object has no attribute 'masks'`; `ux * x` `Cannot
    multiply: the array has shape (1, 5, 12), expected stack_shape + shape = (10, 11, 12)`
    (reproduced), which reads like `x * X` with a wrong-shape `X` (that call: `... has shape
    (12, 11, 10) ...`; `x + X.T` says `inconsistent shapes`). **(on a page: `errors.md`)** Reported:
    errors writer 6; critique r1 #11, r2 #1.
110. Constructors given the wrong things: `T3Tangent(frame, x)` gives `'TuckerTensorTrain' object
    has no attribute 'variation_shapes'`; `T3Tangent(frame.data, v.data)` `'tuple' object has no
    attribute 'validate'`; `UniformTuckerTensorTrain(*ux.data)` `'tuple' object has no attribute
    'data'` (needs `UT3Masks`, which is not exported as `t3t.UT3Masks`; it is
    `t3toolbox.uniform_tucker_tensor_train.UT3Masks`; same for `UT3Frame`, `UT3Variations`);
    `TuckerTensorTrain(x.tt_cores, x.tucker_cores)` `tt_cores[0] has less than 3 indices.
    shape=(3, 10)`. **(on a page: `errors.md`, `modes.md`)** Reported: errors writer 7, 9; critique
    r1 #4; modes critique r1 #7.
111. Tangent messages: vectors at frames of other ranks give `different tangent spaces: their
    frames have different core shapes` followed by every core shape of both frames (one very long
    line); the same as a `K` / `C` stack mix-up (`u_k + u_c`). **(on a page: `errors.md`)**
    Reported: errors writer 8; critique r1 #3.
112. The backend validates almost nothing: `t3_from_tensor_train` accepts cores stored as
    `(N, r_left, r_right)` and returns cores the frontend rejects; `t3_to_dense` of transposed Tucker
    cores and `t3_add` of different shapes raise numpy's errors. `t3_add` / `t3_inner_product` of
    different stacks do raise the library's `stack_shape mismatch`. No backend validator; building
    the class is the check. **(on a page: `errors.md`)** Reported: errors writer 10; critique r1 #9.
113. Smaller: `x == x` is `True` (identity shortcut in `ExplicitEquality.__eq__`, deliberate) while
    `x == y` raises; `T3Tangent.structure` reports the frame stack `C`, not the tangent's `K + C`.
    Reported: errors writer 11, 13.

### Compressing

114. No frontend for a dense TT-SVD or Tucker SVD (`dense_ttsvd`, `dense_tucker_svd` are backend
    only), and their rank arguments are `min_ranks` / `max_ranks`, while `dense_t3svd` takes
    `max_tucker_ranks` / `max_tt_ranks` and no minimum. Nothing warns when a tolerance below the
    noise gives a T3 larger than the array (`t3svd_dense(T + 1e-3 * noise, rtol=1e-4)`: `data_size`
    348181, `T.size` 212520). **(the last on a page: `compress.md`)** Reported: compress writer.

### Reproducibility

115. No random constructor takes a `seed` or `rng`: all draw from numpy's global state through
    `backend.common.randn`, also with `use_jax=True` (numpy draws, then converted; source comment
    "should convert this to pure jax"). One seed gives a different tensor per layout (uniform and
    stacked `randn` draw whole padded or stacked cores). `T3Tangent(MANIFOLD.frame(x.t3svd()[0]),
    u.variations)` with `u` at `MANIFOLD.frame(x)` is silently another tensor (the two frames differ
    by an orthogonal change of basis per edge, not only signs; `frames_equal` is `False`): the
    constructor cannot know, so the caller's contract; `transport` is the fix, and `u.allclose` of
    the transported vector raises (compare with `to_t3()`). **(on a page: `reproducible.md`)**
    Reported: reproducible writer; critique r1 #3, #5, #7.

## Open design question: a guard on reciprocal weights (recorded 2026-12-04; NOT in the promoted set)

`T3Weights.reciprocal()` is `1.0 / w` on every edge, and the uniform and frame-weight versions
(`ut3_reciprocal_weights`, `ufv_reciprocal_weights`) guard only the padding. Their docstrings say
the real slots are deliberately unprotected: a zero singular value gives `inf`, and clamping it
silently would hide a rank-deficient point. The consequence, found by the weights page's critic:
after a lossless `t3svd()` that keeps a zero singular value, the reciprocal weighted norm raises
`LinAlgError` (input padded with `resize`, or `x + 0*y`) or is off by an enormous factor
(`x + x`). The page shows this and tells the reader to round with a tolerance first.

Nick recalled the intended form as `1 / max(eps, sigma)`. That is not implemented. Candidates:

| Guard | At `sigma = 0` | Character |
|---|---|---|
| `1 / max(eps, sigma)` | `1 / eps` | a hard cap; the metric stays positive definite |
| `1 / sqrt(sigma^2 + eps^2)` | `1 / eps` | a smooth version of the same |
| `sigma / (sigma^2 + eps^2)` | `0` | Tikhonov; `backend/linalg.py::filtered_reciprocal` already computes it (used by `damped_pseudo_inverse` in the lift and tied-solve code), but it sends null directions to zero weight, which makes a metric singular |

**Nick's ruling (2026-12-04): record it as an open design question for now.** How to use
singular-value regularizers properly is still an open research question. The original
Grasedyck-Kramer paper has a very specific approach, for tensor completion inside a rank-adaptive
ALS scheme. Nick has ideas for making it work more generally, but that is a big task and low
priority at present. The `SingularValueRegularizer` remains deferred.

If a guard is added, `docs/howdoi/weights.md` will fail its drift guard where it shows the
blow-up, which is the prompt to update it.

Addition to item 92 (the gauge-scale surprise), measured 2026-12-04 over 20 seeds on both exports,
shape `(10, 11, 12)`: the difference `un - u` built in unsafe mode, with `un = u + eps * v`, fails
`is_gauged()` in 0 of 20 seeds at `eps = 1e-7`, 9 of 20 at `1e-8`, and 20 of 20 at `1e-9` and
`1e-10`. It is a false refusal in safe mode, not a wrong value.

## The gauge an operation needs against the gauge it checks (scout, 2026-12-04)

Full catalogue: `dev/howdoi/reviews/gauge_requirements_scout.md` (every operation that takes a
tangent vector or a frame-and-variations pair, classed as needing no gauge, any gauge, or the
library's own gauge, with what safe mode checks). Asked for by Nick after `T3Tangent.reverse()`
turned out to give a vector in the MIRRORED gauge: the library's gauge makes each TT variation but
the last orthogonal to the left core; the mirrored one makes each but the first orthogonal to the
right core; the Tucker condition is the same in both. Nick confirmed the explanation.

Mismatches between need and check, none decided:

116. **Stricter than needed:** `MANIFOLD.inner` / `norm` (and the uniform and shared twins) need
     only that both operands are in the same gauge, library or mirrored, but refuse a
     mirrored-gauge vector in safe mode. (Extends item 106.)
117. **Looser than needed:** an inner product of a library-gauged vector with a mirrored-gauged one
     is wrong by 8 to 83 percent. Safe mode refuses it (correctly, though for the wrong stated
     reason); in unsafe mode it is silent.
118. **Looser:** tangent `allclose` checks only that the frames match, so it says `False` for one
     tangent vector held in two gauges. (Extends the note on tangent `allclose` in item C's area.)
119. **Looser:** the weighted metrics (`weighted_norm`, `weighted_inner`, `absorb_weights`) check
     nothing about the gauge, and their value changes with the representative.
120. `tv_align_padded_frame`'s docstring says "gauged or not", but its result depends on the
     representative (its loop is unaffected). Needs Nick's call on which is meant.
121. `MANIFOLD.project` (the orthogonal gauge projection) is the identity only on the library's
     gauge: it changed a mirrored-gauge vector by 22 to 57 percent. Correct by definition, but a
     trap after `reverse()`.

A check that accepts both gauges would cost the same as `tv_gauge_residual`. The two gauges are
the ends of a family of "centre-k" gauges; all five at `d = 5` gave correct inner products. The
library has no notion of this today.

## Found by the simplification arc and the redesign of frames, tangents and geometries, and still open (recorded 2026-12-14)

Lifted from that arc's notes when the redesign was closed out, so that they sit with the other findings. The arc's
record is `dev/archive/simplification_redesign_2026-12-14/`; the surveys that found most of them are still live in
`dev/simplification/survey2/` (written against the names of before the redesign: `dev/names_after_the_redesign.md`).
None is scheduled. "Checked" means run or read against the library on 2026-12-14.

**The redesign also fixed things on this page** without the page being revised: A and B above; item 32
(`assume_orthogonal` with a boundary TT rank above 1 now raises on a wide closed leg); and anything that names
`MANIFOLD.frame`, `UNIFORM_MANIFOLD`, `project` or a tangent's "variations" describes an interface that was replaced.
Re-run an item before acting on it.

### Wrong answers and wrong refusals

| # | What | Where | Status |
|---|---|---|---|
| S1 | **A shared companion (`shared_data=`) computed at another base point of the same layer is accepted and gives a wrong answer** (7% in one case, 50% in another). It carries no identity; a cheap check is possible | the shared manifold geometry's members | open; found in the redesign's reviews |
| S2 | `truncated_svd` floors the rank at 1, so a rank-0 cap does not give the zero tensor on the ragged layer (`t3svd(max_tt_ranks=(1, 0, 0, 1))` returns ranks `(1, 1, 1, 1)`), while it does on the uniform layer | `backend/base/linalg.py` | checked: still so. Tied to the maintainer's open question on rank 0 (`dev/simplification/README.md`, T3) |
| S3 | With `alternate=False` the alignment loop can stop right after the truncating pass, which the user page and the math note say never happens | `backend/algebra/padded_frames.py`, the schedule | read: the stop is still tested after the truncating pass; the docs were not re-read |
| S4 | `contract('XaY,XaY->', a, a)` raises as underdetermined although every split of the groups gives the same value | `backend/base/contractions.py` | checked: still raises |
| S5 | `left_orthogonalize_tt_cores()` returns a tensor for which `is_left_orthogonal()` is False | `tucker_tensor_train.py` | checked: still so; whether the two mean different things was not looked into |
| S6 | `T3Weights.is_consistent_with(x)` is False for a stacked tensor and unstacked weights, yet `t3_weighted_norm(x, W)` accepts the pair | `tucker_tensor_train.py`, `t3_operations.py` | not re-run; the code is unchanged |
| S7 | The uniform orthogonal representation's `U` store differs between `jit` and eager (a legitimate other frame, probably a sign choice in an SVD), so frames made the two ways do not combine | `ufv_conversions.py` | open |
| S8 | `adam` on the manifold gives different results on the two layers (relative 2e-3): its moments live in coordinates and the layers use different gauges | the optimizers | open |
| S9 | In unsafe mode on a non-orthonormal start frame the Riesz map is not a projection, and re-applying it grows the residual (overflow warnings in one test) | `backend/optimization/optimizers.py` | open |
| S10 | Rank continuation still reduces the old point to minimal ranks on a corewise geometry, which the optimizers no longer do for `x0` | `optimizers._padded_from` | open |

### Messages, comments and statements that are false or unhelpful

| # | What | Where | Status |
|---|---|---|---|
| S11 | Fourteen signature comments on the SVD functions state a per-singular-value cut ("removes singular values satisfying …"); the code uses the tail-Frobenius rule. Five rank bounds and two return shapes there are also wrong | `backend/base/linalg.py` | `truncated_svd`'s own comment is fixed; the other fourteen are not |
| S12 | The regularizer's guard against a stacked point gives a reason that is no longer true; whether a regularizer on a stack can now work is not known | `backend/optimization/regularization.py`, `require_unstacked_for_regularizer` | open |
| S13 | A `c` of the wrong shape to `probe_transpose` raises from inside the engine, naming an internal variable (`the held JtJp_seed[0] has shape …`) | the frame's transposes | checked: still so |
| S14 | The message of the uniform `from_point` on a point with wide boundary legs speaks of minimal rank, not of the boundary | the uniform frontend | not re-checked |
| S15 | The uniform tangent and `project_ambient` at `d = 1` are not implemented (the maintainer's ruling), and the error says little | `utv_operations.py` | open by decision; the message could improve |
| S16 | `UT3Masks` and some `ut3_` docstrings still say masks are "canonically a prefix" | the uniform frontend and backend | open |

### Not independent, or chosen by a stand-in

| # | What | Where | Status |
|---|---|---|---|
| S17 | The dense reference calls the library's `dense_probe`, `dense_apply`, `dense_entries`, so it is not independent of what it checks | `backend/reference/sampling_definitions.py` | read: still so. Also candidate T16 of `dev/simplification/README.md` |
| S18 | The safe-mode tolerance is chosen by "is this a jax array" as a stand-in for float32 | `safety.py` | read: still so |
| S19 | The uniform manifold geometry in the backend reads masks from two places: `inner` from the masks the geometry object holds, `riesz`, `retract` and `lift` from the frame in the call. They agree on every path the optimizers reach; a direct backend caller who passes another frame gets them on different masks | `backend/optimization/geometry.py` | open; a check in the geometry, or `inner` taking the masks, would close it |

## Found during the matcher arc, 2026-12-18 (open)

- **`T3Tangent.stack_frame` and `UT3Tangent.stack_frame` (and the cotangents') fail on leaves whose frames are already stacked.** It is
  written as the inverse of `unstack_frame`, whose leaves are at unstacked frames; `tv_stack_frame_stack` counts a leaf's own frame axes as tangent
  axes, so the new axes land after them in the coordinates and before them in the frame, and the constructor refuses the result ("disagree on
  C"). Three tangents at a frame with `C = (4,)`, with `K = ()` or `(2,)`: raises on both layers, before the arc too. Either a limitation to state
  in the docstring or a case to support.

