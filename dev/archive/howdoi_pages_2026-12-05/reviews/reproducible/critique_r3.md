# Critique r3: docs/howdoi/reproducible.md

The guard prints "ok" in all four check runs (branch and main exports, under the t3toolbox and
tttt environments).

## Earlier findings, verified

- **r2.1 (MUST FIX, comparing uniform tangent vectors): fixed.** I used the r2 test: a 4-mode
  `(6, 7, 8, 9)` T3, `u = UNIFORM_MANIFOLD.randn(frame(ux))`, `v`, which is `u` transported to
  the frame of the rounded point, and `w`, which is `u`'s variations placed in that frame without
  transport. On both exports, under both environments:
  - Frontend, `u.to_ut3().squash_tails().allclose(v.to_ut3().squash_tails())`: True for `v`,
    False for `w`.
  - Backend, `utv_to_ut3`, then `ut3_squash_tails`, then the squashed relative distance with
    `ut3_norm` / `ut3_add` / `ut3_scale`: True for `v`, False for `w`.

  The new links resolve (the guard checks them). The uniform "more" link now points to
  `checking.md#uniform-tangent-vectors`.

The only other changes are the API reference entries for `UT3Tangent.to_ut3` and
`ut3_squash_tails` (469 to 472 lines). Nothing else changed, and there are no new findings.

VERDICT: SIGN OFF
