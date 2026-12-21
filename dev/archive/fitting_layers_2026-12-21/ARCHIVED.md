# Archived 2026-12-21: U1, fitting below, the optimizers above

This folder is history: the unit's page, its carried-over notes, the proposal it came from and the T3Polynomial dry port,
moved here whole from `dev/units/fitting_layers/`. Nothing here is kept up to date. Planned with the maintainer on
2026-12-20, built 2026-12-20 and 21 on `matcher-arc` (`6771d82a` to `b6649a8c`).

**Read first:** `README.md`, "Decided in the planning session" (his decisions, with his words) and "Where U1 stands" (what
each piece built).

What it built:

- **The layers.** The batches, the model at a point, the default draw, the padded start and the reduction to minimal ranks
  are on the fitting side; `optimizers.py` holds the algorithms. The oracle argument is gone: `newton_cg(MANIFOLD, batch,
  x0)`. No user-written geometry, oracle or batch; `Regularizer` and `draw` stay.
- **The scale of a drawn batch** belongs to the optimizer: a draw returns `(batch, gamma)`; the data metric is the user's
  weights alone; `y_norm_sq` and `y_block_norm_sq` are engine variables.
- **Three batch classes**, `ProbeBatch`, `ApplyBatch`, `EntriesBatch`, that check themselves; the `check_*` functions of
  `packing` are gone. The matcher tells an object from a sequence of arrays by its class ("not precedent to start adding to
  the language lightly").
- **Types**: the optimization signatures; `GeometryOps`, the base class of the four geometries.
- **Docs**: the fitting guide's structure, the glossary, the README's example, the guide's line on optimization.

Closed without a build: item 9 (`T3BasePoint.padded` stays, taking the point), item 10 (the alignment step depends on the
tangent only; the old finding was wrong), item 11 (the regularizer is not scaled on a draw), item 14 (fitting may require
minimal ranks), item 15 (a batch has no ranks, so it needs no rank guard; `UniformManifoldGeometryOps.from_point` refuses a
non-minimal point).

Where the live parts went:

| What | Where |
|---|---|
| Item 12, one objective value per point (agreed 2026-12-21); the cone reference as an option again | U12, items 11 and 12 |
| The backend model's `batch` field; a `Union` that mixes classes stating field types with ones that do not | U2, item 19 |
| One-call scoring in derivative form; the validation batch built by hand | U18, items 15 and 16 |
| The backend recognises `PackedVectors` by its name, for messages | U17, item 15 |
| The upgrade note for the new call, the batches, the draws | U22, item 7 |
| What the dry port did not measure (memory, a zero block weight cell, the `uniform_jax` compile cost) | U6, its items |
