# Critique, round 1: checking.md

Guard: `check_howdoi.py docs/howdoi/checking.md` prints `ok` on both exports (main and branch).
Every experiment below was run on both exports, with the same results unless noted.

## The two reported silent wrong answers

### (a) `UT3Tangent.to_ut3().norm()`: reproduced. It happens every time, not only "here"

```python
ux = UniformTuckerTensorTrain.from_t3(TuckerTensorTrain.randn(shape, tk, tt))
u = UNIFORM_MANIFOLD.randn(UNIFORM_MANIFOLD.frame(ux)); t = u.to_ut3()
```

| shape, Tucker ranks, TT ranks, seed | dense norm | `t.norm()` | `t.norm(use_orthogonalization=False)` | `t.squash_tails().norm()` | boundary TT masks |
|---|---|---|---|---|---|
| (10,11,12), (3,5,2), (1,3,2,1), 0 | 9.771 | 0.0 | 9.771 | 9.771 | `[0,0,0,1,0,0]` / `[1,0,0,0,0,0]` |
| same, seed 1 | 9.657 | 0.0 | 9.657 | 9.657 | same |
| (4,5,6,7), (2,3,3,2), (1,2,3,2,1), 3 | 7.807 | 0.0 | 7.807 | 7.807 | same |
| (6,7), (2,3), (1,2,1), 5 | 5.592 | 0.0 | 5.592 | 5.592 | `[0,0,1,0]` / `[1,0,0,0]` |
| (5,5,5), (2,2,2), (1,2,2,1), 7 | 5.329 | 0.0 | 5.329 | 5.329 | same |
| (10,11,12), stack (2,) | [8.865 10.029] | [0. 0.] | right | right | same per element |

`to_ut3(include_shift=True).norm()` is also 0.0. On the seed-0 example:

```text
t.inner(v.to_ut3()) right?     False      t.inner(ux) right?  False
(t - v.to_ut3()).norm() right? True       (frontend - squashes)
t.allclose(t)                  False      t.allclose(1.0 * t) False
t.t3svd()[0].norm() right?     True       t.to_t3().norm() right? True
```

Why: `to_ut3` lays the doubled-rank TT cores out so that the leading boundary edge has its one
real slot in the middle (index `r/2`), not in slot 0. The default `ut3_norm` / `ut3_inner`
left-orthogonalizes first (`ut3_left_orthogonalize_tt_cores`), which computes the new ranks from
mask counts and writes prefix masks (`prefix_mask(new_tt_ranks, ...)`). The real slot is treated
as padding and dropped, so the result is exactly zero. `allclose` is then
`diff <= rtol * max(0, 0)`, which is False even for `t.allclose(t)`, because `(t - t).norm()` is
roundoff, not zero.

### (b) `ut3_norm` on unsquashed output: reproduced for `ut3_add`, NOT for `ut3svd`

| input (seed 0, the page's x and y) | boundary TT masks | true norm | `ut3_norm` | `use_orthogonalization=False` | after `ut3_squash_tails` |
|---|---|---|---|---|---|
| `x` (from_t3) | `[1,0,0]` | 765.709 | 765.709 | 765.709 | 765.709 |
| `ut3_add(x, y)` | `[1,0,0,1,0]` | 770.185 | **561.103** | 770.185 | 770.185 |
| `ut3_add(x, ut3_scale(x, -1))` (x − x) | `[1,0,0,1,0,0]` | 0.000 | **662.673** | 0.000 | 0.000 |
| `ut3svd(ut3_add(x, y))` | `[1,0,0,0,0]` | 770.185 | 770.185 | 770.185 | 770.185 |

The same holds on seed 4 (315.7 true vs 14.96), on (4,5,6,7) (127.3 vs 78.2), on (6,7) (11.26 vs
7.43), and stacked ((3,) stack: `[9.83 0. 2.24]` vs `[55.21 75.8 96.89]`). `ut3svd` squashes
first (`ut3svd_supercores(..., squash_tails_first=True)`). Its output has boundary masks
`[1,0,...]` and a correct `ut3_norm` in every case I tried: default, `max_tt_ranks=2`,
`max_tucker_ranks=2`, `assume_orthogonal=True`, and stacked. **The writer's note that `ut3svd(s)`
keeps unsquashed boundaries (norm 913.8) does not reproduce.**

The narrowest statement, found by permuting mask slots by hand on `from_t3` data:

- The default `ut3_norm` is wrong whenever a **boundary** TT edge mask is not `[T, F, ..., F]`.
  That covers a real slot moved off slot 0 on either boundary, and also a prefix of rank 2
  (`[T, T, F, F, F]`): the norm-of-the-last-core shortcut needs leading boundary rank 1.
- Gaps on **interior** edges are harmless (an interior edge permuted, or frontend `+` output: norm
  right).
- The default `ut3_inner` is wrong when a boundary mask is not a prefix. With a prefix of rank 2 it
  was right.
- `use_orthogonalization=False` is right in every case.

Producers of such boundaries: backend `ut3_add` (and so the backend difference) and
`utv_to_ut3` / `UT3Tangent.to_ut3`. The frontend `+` / `-`, `ut3svd`, `from_t3` and frame
`to_ut3` all squash.

The page's framing (show the trap, then `squash_tails`) is right, and the page calls neither a
bug. Findings 2, 3 and 14 fix the wording.

## Findings

1. **MUST FIX. The float32 guidance holds only on the page's example; on other inputs correct
   jax results fail the checks the page says will pass.** Lines 116-119 and 440-443 say
   "`allclose` knows: its default tolerance is `1e-5` for jax arrays." The same program on
   shape (8,9,10,11), Tucker ranks (4,5,5,4), TT ranks (1,4,6,4,1), plus a y of ranks
   (3,3,3,3), (1,3,3,3,1):

   ```text
   z, _, _ = (xj + yj).t3svd();  z.allclose(xj + yj)   -> False on 8 of 8 seeds
   (z - (xj + yj)).norm() / z.norm()                   -> 3.5e-05 .. 8.9e-05
   dense relative error of Z against float64 X + Y     -> at most 2.4e-06
   ```

   The result is correct to about 2e-6, but the distance computed in compressed form in float32
   carries roundoff of about 1e-4 of the norm, and that roundoff grows with `d`. In float64 it is
   1e-14 at d=3, 3e-13 at d=4 and 4e-12 at d=6, far below 1e-9, so the problem is float32 only.
   On the page's own example the margin is 1.5e-6 to 4.3e-6 against 1e-5 over 8 seeds: it passes,
   but not by much.

   The checkers have the same problem: their `atol` defaults to a fixed 1e-9 whatever the arrays
   are. On the seed-0 x moved to jax:

   ```text
   frame = MANIFOLD.frame(x.to_jax()); frame.is_orthogonal()  -> False  (residual 7.2e-07)
   MANIFOLD.randn(frame).is_gauged()                           -> False  (residual 9.2e-08)
   x.to_jax().t3svd()[0].is_left_orthogonal()                  -> False  (True with atol=1e-5)
   frame.allclose(frame)                                       -> False  (a frame against itself)
   ```

   Suggest: in "Float32 and jax", say that distances computed in compressed form in float32 are
   good only to about `1e-5` to `1e-4` relative, growing with the number of modes. So pass
   `rtol=1e-4` to `allclose` on jax results, and pass `atol` (around `1e-5`) to `is_orthogonal`,
   `is_gauged` and `is_left_orthogonal`, whose default `1e-9` is for float64. Show one checker
   going from `False` to `True` with `atol`. Change "1e-7 to 1e-6" (line 118) to "about 1e-7 to
   1e-5". Line 119 ("The library's own comparisons default to … 1e-5 for jax arrays") must be
   narrowed. It holds for the `allclose` of the train, uniform-train and tangent classes, and for
   `UT3Frame.allclose`. It does not hold for the checkers (fixed `atol=1e-9`), for
   `T3Frame.allclose` or for `T3Variations.allclose`. Each of the last two is defined twice in
   `frame_variations_format.py`, and the second definition, which is the one in effect, has a fixed
   `rtol=1e-9` and the reference `‖other‖`, not the max. Put that last fact in `writer_notes.md`
   for the maintainers.

2. **SHOULD FIX. The `to_ut3` trap is understated (line 411-413, and lines 35-36).** "here
   `norm` returns zero" reads as a property of this input. It is zero for every tangent vector
   (see (a)), and `inner` is wrong too. `allclose` is False even for `t.allclose(t)`. Suggest:
   "The uniform T3 that `to_ut3` returns keeps its boundary rank in the middle of the padding
   instead of slot 0. On it, `norm` returns zero and `inner` is wrong, so `allclose` is False
   even against itself. `to_dense`, `-` and `t3svd` are right. Call `squash_tails` first." Add
   "or `inner`" to the note under the tangent table.

3. **SHOULD FIX. "(the frontend does this for you)", line 629, is half true.** The frontend
   `+` / `-` squash. The frontend `norm` does not: it calls `ut3_norm` on its data as given, and
   the page's own `to_ut3` example (line 419) shows it failing. Suggest: "(the frontend `+` and
   `-` squash for you; the frontend `norm` does not)". The sentence before it should also name
   `ut3_inner`, which is affected too. The rule "before every norm" is fine as a simple safe
   habit: squashing is cheap and idempotent.

4. **SHOULD FIX. The table's frontend cell for "Same frame" crashes on uniform frames.** The text
   above the tables says frontend spellings are the same for ragged and uniform "except where
   marked", and this row is not marked:

   ```text
   f1 = UNIFORM_MANIFOLD.frame(ux); safety.frames_equal(f1.data, f1.data)
   -> AttributeError: 'int' object has no attribute 'shape'
   ```

   `.data` includes the shape ints and the masks. Mark the cell "ragged; on uniform frames, mask
   first as in the uniform backend column".

5. **SHOULD FIX. "each returns one answer per stack element" (line 481) is not true of all the
   checkers.** With a (3,) stack: `xs.has_minimal_ranks` → one `bool`; `T3Tangent.has_minimal_ranks`
   → one `bool`; `safety.frames_equal(fr.data, fr.data)` → one `bool`; `corewise_equal` → one `bool`.
   Per element (shape (3,)): `is_left_orthogonal`, `has_numerically_minimal_ranks`, `is_orthogonal`,
   `orthogonality_residual`, `is_gauged`, `gauge_residual`, `allclose`, and on uniform trains
   `has_minimal_ranks`. The scope asks what each returns for stacked objects. Suggest one sentence:
   "the residuals, `is_*` checkers and `allclose` give one answer per stack element.
   `frames_equal`, `corewise_equal` and the ragged `has_minimal_ranks` give one answer (a ragged
   stack shares its ranks)."

6. **SHOULD FIX. "`allclose` and the distance compare the **coordinates**" (line 357) is wrong
   for the distance.** `MANIFOLD.norm(g - g_gauged)` does not silently compare coordinates. In
   safe mode it raises: `ValueError: ManifoldGeometry.norm requires gauged variations…`. Only
   `allclose` (and `corewise_norm`) silently compare coordinates. Suggest: "`allclose` compares
   the coordinates, which equals comparing the tensors only when the vectors are gauged.
   `MANIFOLD.norm` checks the gauge and raises on an ungauged difference."

7. **SHOULD FIX. An output that roundoff decides (lines 143-153).** `expanded / exact > 10`
   prints a number made of roundoff: it is 308 on seed 0. Over 200 seeds, 6% are below 10 and 6
   are exactly 0. Another BLAS, or another numpy, can sum in a different order and print `False`.
   The ratio was outside [0.5, 2] on 200 of 200 seeds, so
   `print('through inner products: wrong by more than 2x', abs(expanded / exact - 1) > 1)` keeps
   the point and is robust. Better still, drop the expanded number and print only that it fails
   `np.isclose(expanded, exact, rtol=0.5)`.

8. **SHOULD FIX. Backend tangent distances lose the stack.** `corewise_err`, `corewise_norm` and
   `corewise_relerr` collapse every axis, stack included: on a (3,) stack,
   `np.shape(cw.corewise_err(u, v))` is `()`. The per-element distance is
   `cw.corewise_stack_dot(w, w, n_stack) ** 0.5` with `w = cw.corewise_sub(u, v)`. I checked that
   it equals `MANIFOLD.norm(u - v)`, `[9.557 8.141 9.139]`. The table's ragged-backend cells for
   distance and allclose are therefore silently wrong for a backend user with a stack. Add the
   stacked spelling to the cell or one sentence to "Ragged variations". The uniform
   `utv_corewise_inner(w, w, n_stack)` already keeps the stack; say so, since the page passes `0`.

9. **SHOULD FIX. The minimal-ranks block repeats the rounding page.** Lines 537-549 are the
   rounding page's example (`d = x + x`, then
   `print(d.has_minimal_ranks, d.has_numerically_minimal_ranks())`, rounding.md line 92).
   Replace them with a sentence and the link already there. In the table, put the backend spelling
   in the cells instead of "see rounding", as the rounding page's own table does:
   [`compute_minimal_ranks(shape, n, r)`](#t3toolbox.backend.ranks.compute_minimal_ranks) for both
   backend columns. The backend-only user should not have to leave the table.

10. **SHOULD FIX. Corrections to `writer_notes.md`, which go to the maintainers.**
    - Item 2: drop the `ut3svd` claim (see (b)). State the narrow condition: the default
      `ut3_norm` is wrong when a boundary TT mask is not `[T, F, …]`; `ut3_inner` is wrong when it
      is not a prefix; interior gaps are harmless; `use_orthogonalization=False` is right.
    - Item 1: the reason is not `0 <= rtol * 0`. The difference norm is roundoff and the
      reference is 0, so `t.allclose(t)` is False too.
    - Add the float32 behaviour of finding 1, the uniform `frames_equal(.data)` crash of finding
      4, and the duplicate `allclose` definitions on `T3Frame` / `T3Variations`.

11. **CONSIDER. Length and balance (885 lines; target about 750).** Besides finding 9:
    - The uniform tangent section repeats the gauge trap (`g` / `g_gauged`, lines 422-425) already
      shown for ragged vectors. Keep only the squash trap.
    - The `==` rationale paragraph (lines 201-205) could be one sentence plus the link.
    - The structural-validity block (lines 552-563) could be one sentence of prose. It is the house
      rule, and nobody doing this task will trip on it.

    The properties section is then about 60 lines, which fits "one short section". The rest earns
    its space.

12. **CONSIDER. Column links in the properties table.** "Ragged backend" and "Uniform backend"
    link to `#ragged-cores` / `#uniform-supercores`, but the frame, gauge and same-frame rows are
    run in `#ragged-variations` / `#uniform-variations`. Link the cells, or say in the heading cell
    "(T3 rows; tangent rows: [ragged](#ragged-variations), [uniform](#uniform-variations))".

13. **CONSIDER. The `==` rule (lines 180, 204-205).** "every class that holds arrays" is a bit
    too wide: the mask holders (`ux.masks`, a `UT3Masks`) hold arrays and compare and hash by
    value (`ux.masks == other.masks` is `True`), by design (they are jit cache keys). "every class
    that holds cores" is exact. One clause worth adding, from the `ExplicitEquality` docstring: so
    `x in a_list` raises once it reaches an element that is not `x` itself.

14. **CONSIDER. `use_orthogonalization=False`.** It gives the right norm on unsquashed input in
    every case in (a) and (b). There is no need to teach it, since `squash_tails` is the better
    habit, but a clause in the backend section would tell a reader why their unorthogonalized
    check disagreed.

15. **CONSIDER. Change the default tolerance for a whole jax session.** `comparison_rtol` reads
    the ambient safety setting, so `with t3t.safety.safe(rtol_jax=1e-4):` loosens every
    `allclose` default at once. A jax user would be glad to find that next to finding 1. Link
    [`comparison_rtol`](#t3toolbox.safety.comparison_rtol) in the prose where the defaults are
    stated; today it appears only in the API list.

16. **CONSIDER. Line 612 prints a raw float (`69.4`).** It is stable (it is dominated by
    `‖z‖/‖s‖`; flipping the sign of a singular vector left it at 69.4), but the claim is only "large",
    so `print(cw.corewise_relerr(s, z) > 1)` is the house style and cannot drift.

Checked and correct (no action): the `allclose` formulas and defaults for `TuckerTensorTrain`,
`UniformTuckerTensorTrain`, `T3Tangent` and `UT3Tangent`; `UT3Frame.allclose` (the frame's
`to_ut3` is squashed); `==` raises and `hash` fails on all nine runtime classes tried, and
`x == x` is `True`; the float64 figure of 1e-15 to 1e-13 (dense relative error of `t3svd` and of
`*` at most 1.1e-14 at d = 3, 4 and 6); the uniform `allclose` across padded widths; the gauge trap
on ragged vectors; programs stand alone, and the jax code is in its own program.

VERDICT: REVISE
