# Critique, round 2: checking.md

Guard: `check_howdoi.py docs/howdoi/checking.md` prints `ok` on both exports (main and branch).
Every experiment was run on both exports, with identical results.

## Status of round 1

| R1 | Status | Verified by |
|---|---|---|
| 1 MUST FIX (float32) | **Partly resolved.** The checker half is right; the `allclose` prescription is not (finding 1 below) | the sweep below |
| 2 (`to_ut3` wording) | Resolved | d = 2, 3, 4: `norm` 0.0, 1.2e-15, 0.0; `t.allclose(t)` False; `to_dense`, `-` and `t3svd` right in every case. "zero (up to roundoff)" is exact |
| 3 (backend wording) | Resolved | the narrow conditions on lines 625-633 match the round-1 experiments: boundary masks, interior gaps, prefix for `ut3_inner`, `use_orthogonalization=False`, and `from_t3` / `ut3svd` squashing |
| 4 (`frames_equal` cell) | Resolved | |
| 5 (stack answers) | Resolved | the sentence matches the round-1 measurements |
| 6 (`MANIFOLD.norm` raises) | Resolved | |
| 7 (roundoff output) | Resolved | `np.isclose(expanded, exact, rtol=0.5)` fails on 200 of 200 seeds |
| 8 (stacked backend distance) | Resolved in prose, but the edit left a stray output block (finding 2) | |
| 9 (minimal ranks) | Resolved | |
| 10 (`writer_notes.md`) | Resolved | items 1, 2, 6, 6a and 6b are accurate |
| 11-16 | Done or reasonably declined | |

## Findings

1. **MUST FIX. "Pass `rtol=1e-4` to `allclose` on jax results" is the same problem one size up.**
   The page itself says the roundoff "grows with the number of modes", then prescribes a fixed
   `1e-4`. I swept the page's recipe, `z = (xj + yj).t3svd()[0]`, over 10 seeds per row:

   | modes (shape; ranks) | dense relative error of `z` | compressed-form `‖z − s‖ / max‖·‖` in float32 | `allclose(rtol=1e-4)` fails |
   |---|---|---|---|
   | 3, the page's (10,11,12) example | ≤ 1.7e-6 | 1.4e-6 to 4.3e-6 | 0 / 10 |
   | 4, the page's (8,9,10,11) example | ≤ 2.4e-6 | 3.5e-5 to **1.4e-4** | 1 / 10 |
   | 5, (6,7,8,7,6); Tucker (4,5,5,5,4), TT (1,4,6,6,4,1) | ≤ 2.5e-6 | 1.9e-4 to **1.3e-3** | 10 / 10 |
   | 6, (5,6,5,6,5,6); Tucker (3,4,4,4,4,3), TT (1,3,5,6,5,3,1) | ≤ 2.7e-6 | 2.3e-4 to **3.5e-3** | 10 / 10 |

   The results are correct to about 3e-6 at every size. A float32 compressed-form distance can't
   confirm that, and no fixed `rtol` fixes it. The page's own `z.allclose(xj + yj, rtol=1e-4)`
   prints `True` at a ratio of 7.9e-5 on seed 0, so the margin is 1.27x, and one seed in ten at
   the same size is over. That output is also fragile across machines. The
   `safety.safe(rtol_jax=1e-4)` block has the same margin.

   What works: compare in float64. Cast the float32 result's cores to float64 and use the
   float64 `allclose` against the float64 reference:

   ```python
   z64 = t3t.TuckerTensorTrain(*[tuple(np.asarray(c, np.float64) for c in cores) for cores in z.data])
   z64.allclose(x + y, rtol=1e-5)    # True on every seed, d = 4 and 6
   (z64 - (x + y)).norm() / (x + y).norm()   # at most 2.4e-6 (d=4) and 2.7e-6 (d=6): the true error
   ```

   I checked this construction on both exports. It recovers the real error, and the result
   passes with a 4x margin. Suggest:
   - Keep the demonstration that `allclose` at `1e-5` fails.
   - Replace "pass `rtol=1e-4`" with "compare in float64: cast the cores, as above". The printed
     `True` is then robust.
   - Drop the `rtol=1e-4` print and the `safe(rtol_jax=1e-4)` block, or keep the block with a
     clause saying it helps only on small trains.
   - Change lines 442-444: the **checkers** do not compute a compressed-form distance. Their
     residuals stayed at or below 2.1e-6 up to 6 modes: frame orthogonality ≤ 1.2e-6, gauge
     ≤ 1.7e-7, left-orthogonality of `z` ≤ 2.1e-6. So "`atol` of about `1e-5`" for
     `is_orthogonal`, `is_gauged` and `is_left_orthogonal` is right and should stay; only the
     `allclose` advice changes. This also shortens the section.

2. **SHOULD FIX. A stray output block, lines 731-738.** After the new `corewise_stack_dot`
   sentence, a ```` ```text ```` block repeats the output of the program above it (`True / True
   False / True / False / True False / True`), separated from its code by prose. No python block
   prints it, the program file does not contain it, and the guard does not catch an orphaned text
   block. A reader will take it as the output of the sentence. Delete it. While there, consider
   moving the `corewise_stack_dot` sentence after "For vectors in different gauges…" so the
   section reads code, output, notes.

3. **CONSIDER. Length (911 lines).** Finding 2 removes 8 lines, and finding 1's float64 recipe
   should replace the `rtol=1e-4` and `safe(...)` material at about equal length. Section by
   section, what remains earns its place: the tables, a frontend section per object, the two
   silent-wrong-answer traps, the float32 section, and backend sections that mirror the frontend.
   The round-1 cuts were made where they mattered (the gauge repeat, minimal ranks, the structural
   block, the `==` rationale). I do not ask for more.

VERDICT: REVISE
