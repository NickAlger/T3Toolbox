# Carried frame: the look (2026-12-05, no library edits)

The question: when a caller passes `local_model(frame=F)`, can `model.frame` be `F` itself, with the model's tangents
at `F`? (Survey finding 5, `JUNK_RULE_SURVEY.md`.)

## Why the frame is derived today

The P16 design note proposed fields `(geometry, frame, backend)` (D6). The design review
(`P16_DESIGN_REVIEW.md:91-98`) said the frame would then be stored twice, once in each form, and traced twice as jax
leaves, against "prefer minimal dataclasses". So the model got fields `(geometry, backend)`, and `frame` became a
`cached_property` that rebuilds the frontend frame from `backend.frame` (`fitting.py:926-930`, `_frontend_frame`).
The pytree has `backend` as its one child, so the frame stays a leaf and the model compiles once across frames.

## The smallest change

This is 3 lines in `fitting.local_model` (`fitting.py:1247`), plus about 2 lines of docstring and comment. It covers
both layers, because the one function builds both:

```python
    model = LocalModel(geometry, bmodel)
    if frame is not None:                 # the caller's frame, carried: seed the cached property with the object
        model.__dict__['frame'] = frame
    return model
```

- **No new field.** A `cached_property` stores its value in the instance `__dict__`, and a frozen dataclass does not
  block that. The dataclass, its eq and hash, and the pytree flatten and unflatten are unchanged. The backend frame is
  `frame.data` as given (the backend stores it as is), so the seeded object and the backend tuple are the same arrays.
  The design review's "one source of truth" still holds.
- **The default path is untouched.** With no frame given, the `if` is skipped and `frame` is derived as today. The
  corewise path is untouched too, because `frame=` raises there.
- **After a `jit` round trip,** unflatten builds `LocalModel(geometry, backend)` again, so the cache is empty and
  `frame` is derived from the leaves. The user sees a new frame object, exactly as today. Under a trace the guard runs
  only its structural checks, as today.
- **Other paths that rebuild a frontend model:** `dataclasses.replace` and the pytree. Both give today's derived
  frame, and that is right.

I checked this with a monkeypatched prototype
(`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/carried_frame/proto.py`),
on both the ragged and uniform layers:
- `model.frame is F`, and the frames of `gradient` and `gn_hessian(p)` are `F`. Today all three are False.
- `H p` and `f` are bitwise equal to today's.
- The guard now takes the `is` path. `gn_hessian` of a tangent at `F` took 3.7 ms before and 2.4 ms after on the
  ragged layer, and 3.1 ms before and 3.0 ms after on the uniform layer. The machine was loaded.
- After the pytree round trip, the frame is derived again and the guard still passes.

## What else holds a user frame

- **`newton_cg(start_frame=)`:** nothing to do. The frontend passes `start_frame.data` to the backend, converted to
  jax under `use_jit`, and builds no frontend model. `stats['start_frame']` is the string `'given'`. `NewtonInfo`
  carries the backend model, which holds raw data. No frontend frame object is exposed, and from iteration 1 on the
  frame is a new one anyway.
- **`model.batch`:** the same change does not cover it. `batch` is a plain `property` that builds a new frontend
  batch on every access. On the uniform layer `prepare_batch` converts the packed batch, so the given object is not
  what the backend holds. Carrying it would mean making `batch` a cached property and seeding it the same way, about
  3 more lines. It should be its own decision, and I left it alone as asked.

## Against

- Writing to `model.__dict__` is a slightly unusual idiom. The alternative is a field with `compare=False` that is
  not a pytree child, which brings back the second stored frame the review rejected. I recommend the seed.
- There is no cache-key change, because the pytree is unchanged, and no added cost; the guard gets faster. The
  docstring of `LocalModel.frame` ("derived from the backend frame") and the pytree comment at `fitting.py:1253-1256`
  need one clause each: "the caller's frame when `local_model` was given one".
- It only matters while the model stays eager. A model passed through `jit` comes back with a derived frame, as
  today.

## Tests (in `tests/test_fitting.py` or wherever `local_model(frame=)` is tested)

1. On both layers, `model.frame is F`, `model.gradient.frame is F`, and `model.gn_hessian(p).frame is F`.
2. The guard takes the identity path. Under `safety.unsafe()`, put junk (`inf`) in a given uniform frame's padding.
   `gn_hessian(p)` with `p` at `F` should pass, where today the masked compare refuses it. If that is too niche, use
   a spy on `safety.frames_equal_or_skip` and assert it is not reached.
3. Values are bitwise unchanged. With and without the seed (that is, `frame=F` against a model built with the frame
   derived), `objective_value`, `gradient` and `gn_hessian(p)` are equal.
4. After a `jit` or pytree round trip, the rebuilt model's `frame` is derived (`is not F`, `corewise_equal` to `F`),
   and a tangent at `F` still passes the guard.
5. The default path is unchanged: with no frame given, `model.frame` is a `T3Frame` or `UT3Frame` built from the
   backend.

## Done (2026-12-05)

- **Diff:** `t3toolbox/fitting.py`, +8/-4. The 3-line seed is at the end of `local_model`, plus one clause in the
  `LocalModel.frame` docstring and one in the pytree comment. `tests/test_fitting.py`, +72: the new class
  `TestTheCallersFrameIsCarried` has four tests, each on both layers:
  - `test_the_model_and_its_tangents_are_at_the_callers_frame`;
  - `test_values_bitwise_those_of_a_derived_frame` (`f`, the gradient and `gn_hessian(p)`);
  - `test_no_frame_given_the_frame_is_derived`;
  - `test_rebuilt_from_its_pytree_the_frame_is_derived` (a pytree round trip, plus one `jit` call of
    `gn_quadratic` at a tangent at `F`).
  `model.batch` and `tests/test_junk_coverage.py` are untouched.
- **Gate:**
  - `fitting.py` doctests: 6 passed.
  - `tests/test_fitting.py`: 54 passed, 257 subtests.
  - Full suite (`-n 2`): 2,092 passed, 7 skipped, 1 xfailed, 96,237 subtests, in 36 min. Against the last recorded
    run (2,088 passed and 96,229 subtests, `allclose_fix/NOTES.md`), the only differences are the 4 new tests and their
    8 subtests.
  - Floor (`tttt`): `tests/test_fitting.py`, 54 passed.
- **Release notes:** `local_model(..., frame=F)` now keeps the caller's frame: `model.frame is F`, and the gradient
  and Hessian products are tangents at `F` (before, a new frame object over the same arrays). Values are unchanged.
  A model rebuilt through jax (`jit`, a pytree round trip) still derives its frame.
