# Critique, round 3: checking.md

Guard: `check_howdoi.py docs/howdoi/checking.md` prints `ok` on both exports (main and branch).

## Status of round 2

1. **MUST FIX (float32 advice): resolved.** I swept the page's recipe on 8 seeds per row, with
   identical results on both exports. The recipe casts the cores of `z = (xj + yj).t3svd()[0]`
   to float64 and compares with the float64 `s = x + y`.

   | modes | float64 `‖z64 − s‖/‖s‖`, seed 0 / max | `z64.allclose(s, rtol=1e-5)` fails | float32 `‖z − s‖/‖s‖`, seed 0 / min |
   |---|---|---|---|
   | 3 | 9.8e-7 / 1.7e-6 | 0 / 8 | 1.5e-6 / 1.4e-6 |
   | 4 (the page's) | 1.5e-6 / 2.4e-6 | 0 / 8 | 7.9e-5 / 3.5e-5 |
   | 5 | 2.2e-6 / 2.2e-6 | 0 / 8 | 4.0e-4 / 1.9e-4 |
   | 6 | 1.8e-6 / 2.7e-6 | 0 / 8 | 3.0e-3 / 2.3e-4 |

   The page's own example has wide margins:
   - `z.allclose(s.to_jax())` fails at 7.9e-5 against `1e-5`, about 8x over.
   - `z64.allclose(s, rtol=1e-4)` passes at 1.5e-6, about 67x under.
   - `< 1e-5` passes at 1.5e-6, about 7x under.
   - `is_orthogonal(atol=1e-5)` passes with residuals at most 1.2e-6 up to 6 modes, as measured
     in round 2.

   The prose figures ("about `1e-6` of the norm at three modes to `1e-3` at six"; "correct to a
   few `1e-6`"; "about 2e-6") agree with the table.
2. **SHOULD FIX (stray output block): resolved.** The ragged-variations section now reads code,
   output, notes. The output block is the program's real output, and there is no duplicate.

## New findings

None. The `rtol=1e-4` advice and the `safe(rtol_jax=…)` block are gone without loss. The checker
advice is kept and is accurate. The `comparison_rtol` link and the sentence on the jax-versus-dtype
default are correct. I checked the length (897 lines) section by section in round 2, and the
revisions did not change that judgement.

VERDICT: SIGN OFF
