# Writer notes: docs/howdoi/marginals.md

## Proposed landing-page entry (for docs/howdoi/index.md, not edited)

```markdown
**... sum, average or marginalize over modes, or integrate against weights?** → [Marginals and integrals](marginals.md)

- [sum over some modes, or all of them](marginals.md#sum-over-modes)
- [take a mean](marginals.md#averages)
- [integrate against quadrature or probability weights](marginals.md#weighted-sums-and-integrals)
- [marginals and expectations of a probability table](marginals.md#marginals-of-a-probability-table)
- do the same with [stacked T3s](marginals.md#stacked-tucker-tensor-trains),
  [uniform T3s](marginals.md#uniform-tucker-tensor-trains) or
  [tangent vectors](marginals.md#tangent-vectors)
- do it all with the [backend functions](marginals.md#backend)
```

toctree entry: `marginals`.

## Programs

All six need only numpy and t3toolbox (no jax, scipy or optax):
`marginals_t3.py`, `marginals_stacked.py`, `marginals_uniform.py`, `marginals_tangent.py`,
`marginals_backend_t3.py`, `marginals_backend_uniform.py`.

## Left out, and why

- `apply` / `probe` / `entries` (contracting modes with vectors): sampling layer, under change. One
  pointer line to `entries_apply_probe.md`.
- `ut3_full_sum` lives in `backend/ut3_sampling.py`, a sampling module. It exists and behaves the same
  in both exports (it is the only backend spelling of the uniform sum), so the page uses it; the
  maintainers may want to recheck it after the refactor (its implementation goes through the apply
  engine on the branch).
- `jax.grad` of a sum: not mentioned.
- `sum_stack` / `sum_stack_corewise`: a one-line contrast plus a link to stacking.md.
- Edge weights (`T3Weights`, `t3_absorb_weights`): these weight the internal rank edges, not the
  mode indices, so they are not quadrature weights; not mentioned, to avoid the confusion.
- Conditional distributions: one sentence (no elementwise division).

## Surprises (not called bugs)

1. `x.sum(axis=3)` on a 3-mode T3 raises `ValueError: axis 3 out of range for 3 stack axes`. The
   axis counts modes, not stack axes; the message says "stack axes" (`t3_operations.t3_sum`).
2. `UniformTuckerTensorTrain.sum(axis=1)` raises `NotImplementedError` (by design, documented in the
   method). No uniform partial sum exists anywhere, frontend or backend.
3. `xs * W` with `xs` stacked `(4,)` and `W` unstacked raises
   `ValueError: t3m stack_shape mismatch: (4,) vs ()`. The message names `t3m`, which the user did not
   call. (`xs.inner(W)` raises a clear message.)
4. No `sum` on `T3Tangent` / `UT3Tangent` (`AttributeError`); the route is `to_t3()` / `to_ut3()`.
5. No function weights a mode's index (scales Tucker core `i` along its `N` axis); the page does it
   by hand with `B * w`. A one-line helper (e.g. `t3_scale_modes(x, ws)`) might earn its place.
6. `ut3_full_sum` is correct on an unsquashed `ut3_add` result and on garbage padding (checked),
   unlike `ut3_norm` / `ut3_inner` (see arithmetic.md). Nothing to show; noted for the record.
7. `x.sum(axis=(1, 3))` on a 5-mode T3 keeps the Tucker ranks of the remaining modes but merges TT
   edges; the result is not always at minimal ranks (`t3svd()` trims it), which the page shows.
