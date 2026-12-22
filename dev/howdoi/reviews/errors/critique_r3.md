# Critique r3: `docs/howdoi/errors.md`

Guard: "ok" in all four runs (t3toolbox env and tttt env, each against `t3_branch` and `t3_main`).

## Round-2 finding, verified by running code

1. SHOULD FIX (`x * dense`): fixed. Row 29 now quotes `Cannot multiply: the array has shape`
   (from `x * X`). In all four configurations, `x * x.to_dense().T` gives `ValueError: Cannot
   multiply: the array has shape (12, 11, 10), expected stack_shape + shape = (10, 11, 12)`, and the
   page now prints it in the "Different shapes or stack shapes" loop, so the guard covers it. Row 32
   marks its `Cannot multiply ... (1, ...` as coming from `ux * x`, which in all four gives `... the
   array has shape (1, 5, 12) ...`. The two rows can now be told apart.

2. CONSIDER (duplicated frame and variations demonstration): not taken, with a reason. Accepted.

## Regression check

My round-2 script, which checks every table row's quoted fragment against the message from its
stated cause, gave the same results in all four configurations as in round 2. The only line that
did not match is the script's own old expectation for `x * X` (`inconsistent shapes`), which is
exactly what this round fixed. The rewrapped paragraph in "Stack T3s of different ranks" reads
correctly. The page is 961 lines, one more than in round 2 (the new loop entry). Nothing else
changed for the worse.

No MUST FIX or SHOULD FIX remains.

VERDICT: SIGN OFF
