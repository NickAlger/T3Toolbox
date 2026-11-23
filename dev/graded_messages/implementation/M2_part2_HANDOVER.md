# M2 part 2 handover (IN PROGRESS: not ready for review)

Implementer, 2026-11-22, on `m2-wip` at `e4e98c64`. This is a stop point, not a finished part. The library changes
are in; the engine tests are partly converted. Nothing has been committed.

## Done (library)

- **`backend/sampling_steps.py`.**
  - New `_modes` (it pairs each array with its weight's array: a tuple, or a mode-leading array) and `_with_K`
    (`lens.K` size-1 axes at `lead + m + len(W)`).
  - New `_weighted_sum` (`sum v * data_metric(v, omega, None)` over `F`, `W` and the edge).
  - `r_step` is `z - y` by position. `f_step`, `Jp_norm_sq_step` and `w_tilde_step` go through `data_metric`;
    `w_tilde_step` turns the result with `jets._flipped` and no longer calls `jet_to_dual_jet`.
  - The `r_block_sumsq` comment now says "the block shape".
- **`backend/sampling_variables.py`.**
  - New `_check_data_space` (correction a): `y` and the weight are of the type of `z`, with an exact mode count, the
    rank of `z`, each axis 1 or `z`'s size, and edges `N_i` (ragged) or `N` (packed). It is checked on the object as
    given.
  - On the uniform layout, the probe `y` and weight are packed with the data-space rule.
  - Masks (correction b): the probe `y` is always masked; the weight only when its edge is `N`; apply and entries
    are not masked.
  - The docs of `y`, the weight, the masks and the block shape are updated.
- **`backend/ut3_operations.py`.** New private `_pack_data_space(value, N)`: the join of `F+W+C` across the modes.
  An edge of 1 is kept when every mode has 1; otherwise an edge of 1 is broadcast to `N` and a full edge is
  zero-padded.
- **A smoke script** (`scratchpad/m2impl/smoke2.py`):
  - The engine matches the part-1 reference to `2e-15` on `small` for three kinds and three jet cases.
  - With a uniform frame, a stacked `x`, a `y` with an edge of 1 and size-1 `C`, and a weight per entry and per
    element, ragged, uniform and a hand loop give the same `f`.
  - A `y` without `C` on a stack raises.

## Done (tests), not yet run green

- `test_sampling_definitions.Problem`:
  - `data()` now returns the full-form weight;
  - new `blocks()` returns the blocks;
  - the refusal test uses `blocks()`.
- `test_sampling_identities` and `test_sampling_apply`: the weight is used positionally; the block-shaped reshapes
  are gone.
- `test_sampling_uniform.UniformCase`: `y` and the weight are per entry and per element of `C`. On probe they are
  packed with finite garbage in the mode padding. The ragged twin gets its element (`at_element`).
- `test_sampling_stacks.Case`: `y` and the weight are per entry and per element of `C`; `arguments(k, c)`,
  the reference anchor and the per-sample blocks take the element.
- The bridge: the engine gets `placed(...)`, which is `blocks_to_weight` on a rank template.
- New `tests/test_engine_data_space.py`. It has not been run yet. It covers:
  - the check, including the silent `W = C` case;
  - a zero weight equals deleting the sample, ragged and uniform;
  - per-element stacked data equal separate calls;
  - the uniform edge of 1;
  - the jet and input laws on the engine.

## Left

1. **Read the result of the engine rerun** (`scratchpad/m2impl/p2_eng2.log`). Its first run, before these test
   conversions, had failures in:
   - `test_sampling_stacks` and `test_sampling_uniform`;
   - `test_contractions_sharding` (it uses `UniformCase`);
   - the bridge.

   Fix what remains, then run `test_engine_data_space.py` and fix it.
2. **Other engine-level users of block weights.** `test_dispatch`'s engine rows and `test_jax_absent` may still
   pass block weights.
3. **A mutation pass.** Candidates:
   - drop the data-space check;
   - drop the `y` mask;
   - place `_with_K` at the wrong index;
   - drop the square in `_weighted_sum`;
   - leave `w_tilde` unturned;
   - pad an edge of 1 instead of broadcasting it.
4. **The full suite at `-n 2 -v`, recorded as `M2_part2_EXPECTED_RED.txt`.** Each red id needs its reason. The
   expected red is the oracle, fitting, frontend, pages and examples paths that pass block weights or a stacked `y`
   without `C`, plus `test_zero_reference.py:415`.
5. **This handover in full,** with the tally against part 1's `-v` log.
