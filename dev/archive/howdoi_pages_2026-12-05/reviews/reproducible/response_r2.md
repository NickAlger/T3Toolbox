# Response r2: docs/howdoi/reproducible.md

1. MUST FIX, uniform tangent comparison: fixed.
   - Frontend cell: added "uniform: `u.to_ut3().squash_tails().allclose(v.to_ut3().squash_tails())`", linked to `UT3Tangent.to_ut3`. The ragged "more" link to checking.md#compare-two-tangent-vectors now sits with the ragged spelling.
   - Uniform backend cell: "through `utv_to_ut3`, then `ut3_squash_tails`", with the link pointing at checking.md#uniform-tangent-vectors.
   - API reference: added `UT3Tangent.to_ut3` and `ut3_squash_tails`.

   Verified with your 4-mode test (`UNIFORM_MANIFOLD.transport` to the frame of the rounded point, then the squashed comparison). It prints True on both exports under both the t3toolbox and tttt environments.

The guard prints "ok" in all four check runs.
