# Critique r1: docs/howdoi/reproducible.md

Guard: "ok" in all four check runs (branch and main exports; the t3toolbox env, numpy 2.4.6 /
jax 0.10.2; the tttt env, numpy 1.22.4 / jax 0.4.30).

What I verified and found right: every random constructor the page names, plus `COREWISE.randn`,
`UNIFORM_MANIFOLD.random_orthogonal`, `t3_corewise_randn`, `ut3_corewise_randn`, is fixed by
`np.random.seed`, with and without `use_jax=True` (float32 then), on a 4-mode shape with stacks
(both exports). Only `backend.common.randn` touches the global state; `T3Frame.padded` and the
zero-point helpers use `RandomState([seed, ...])` with a fixed default seed; the optimizers'
`rng` is a required argument. The jax claim holds: `jax.random.normal(jax.random.PRNGKey(0),
(1000,))` differs between jax 0.4.30 and 0.10.2 (max abs difference 4.6), while
`np.random.seed(0); np.random.randn(1000)` and `default_rng(0).standard_normal(1000)` are
bit-identical under numpy 1.22.4 and 2.4.6.

## Accuracy

1. **SHOULD FIX. "On another machine", lines 252-256: the BLAS and LAPACK sentences are stated as
   fact, and here the evidence goes the other way.** I dumped, under each environment (numpy 1.22.4
   with conda's reference cblas; numpy 2.4.6 with scipy-openblas 0.3.31), the cores of
   `x.t3svd()`, every core of `MANIFOLD.frame(x)` and the variations of `MANIFOLD.randn(frame)`,
   for `(10, 11, 12)` and for a 5-mode `(30, ..., 34)` with ranks up to 10. All 69 arrays were
   **bit-identical** across the two environments. They were also bit-identical with
   `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1` against the default thread count. So "whose last bits
   depend on the build, the processor and the thread count" cannot be stated as fact. Reword as
   what may happen, for example: "Sums and products may round differently in the last bits with
   another BLAS build, processor or thread count, and an SVD or a QR may then return vectors with
   other signs." Keep "LAPACK builds may choose differently" (already a "may").
2. **SHOULD FIX. Line 252 and line 232, the numpy stream.** "numpy has frozen the stream of
   `np.random.seed`" is right (the legacy `RandomState` stream is frozen by numpy's compatibility
   policy, NEP 19). But the page's own-generator section recommends `np.random.default_rng`, and a
   `Generator`'s stream carries no such promise: numpy reserves the right to change its algorithms
   between versions. (Here 1.22.4 and 2.4.6 agree, so this is a "may", not a "does".) A reader told
   to "prefer numpy's seed when results must survive an upgrade" cannot tell which of the two is
   meant. Say it once, in "On another machine": `np.random.seed` / `RandomState` are frozen; a
   `Generator`'s stream is not promised across numpy versions; save results that must survive.
3. **SHOULD FIX. Lines 281-283, the frame mismatch after `t3svd`: the explanation is wrong.** "Two
   frames at the same point can differ in the same way" refers back to signs, and rotations where
   singular values tie. The frames differ by much more: on 15 inputs (3, 4 and 5 modes, seeds 0-4,
   both exports) `MANIFOLD.frame(x)` and `MANIFOLD.frame(x.t3svd()[0])` are at the same point,
   `frames_equal` is False, and their cores are **not** equal up to sign
   (`np.allclose(abs(a), abs(b))` False for some core every time); even `frame(z)` and
   `frame(z.t3svd()[0])` differ. A frame is fixed only up to an orthogonal change of basis on each
   edge, and which one you get depends on the cores it was computed from. Suggested wording:
   "A frame at a point is not unique: it is fixed only up to an orthogonal change of basis on each
   edge, which depends on the cores it was computed from. So the same variations in another frame
   are another tangent vector." The code and its output are right (also on a stacked input:
   `transport` matches, rewrapping does not).
4. **CONSIDER. Lines 262-273, the `x` versus `z` example.** `z.corewise_equal(x)` is False for a
   trivial reason (random `x` is not orthogonal, `z` is), so it does not show the sign freedom the
   paragraph above describes. Rounding twice does: `t3svd` is canonical up to signs, and two
   routes to one tensor give cores that differ only in sign. Run on all four combinations:
   ```python
   z, _, _ = x.t3svd()
   zz, _, _ = z.t3svd()
   same_up_to_sign = all(np.allclose(abs(a), abs(b)) for a, b in zip(z.tucker_cores + z.tt_cores, zz.tucker_cores + zz.tt_cores))
   print(zz.allclose(z), zz.corewise_equal(z), same_up_to_sign)
   ```
   prints `True False True`. This is exactly what another machine may do, shown on one.

## Coverage

5. **SHOULD FIX. Comparing a tangent vector from elsewhere.** The table row "Compare with a result
   from elsewhere" covers T3s only, yet this page's own lesson is that the other result will often
   sit in another frame, and then `u.allclose(v)` **raises**: with `m =
   MANIFOLD.transport(u, MANIFOLD.frame(z))` (4-mode, both exports), `u.allclose(m)` raises
   `ValueError: Tangent vectors are in different tangent spaces ...`, while
   `u.to_t3().allclose(m.to_t3())` is True. Add to the row (or a sentence after the frame example):
   compare tangent vectors as tensors with `u.to_t3().allclose(v.to_t3())`, linking
   [checking.md#compare-two-tangent-vectors](checking.md#compare-two-tangent-vectors).
6. **SHOULD FIX. Saving a uniform tangent vector in the backend.** The "Keep a result exactly" row
   gives the uniform backend only `ut3_save` / `ut3_load`, and the uniform backend section draws a
   tangent `u` and then saves only `x`. `ufv_save` / `ufv_load` (`backend.ufv_operations`) save a
   uniform frame and uniform variations exactly (round trip checked on a 4-mode input, both
   exports: supercores, `shape` and masks all equal), and `create.md`'s table already lists them.
   Given finding 3, the frame must be kept with the variations. Add `ufv_save`, `ufv_load` to the
   cell; likewise say in the ragged cell that `save_core_families` takes `frame + u` as well
   (as create.md's table does).
7. **CONSIDER.** `MANIFOLD.randn_like(u)` and `T3Frame.random_orthogonal_like(frame)` (and their
   uniform twins) also draw from the global state (same code path); they could join the prose list
   at line 59-63 at no cost in length.

## Programs

8. **SHOULD FIX. `reproducible_backend_uniform.py`, lines 398-408, mixes the two lessons in one
   function.** `draw(rng)` takes the T3 from the global state and the variations from a
   generator, so the program needs both `np.random.seed(0)` and `default_rng(1)` before each call.
   A reader copying it cannot tell which line fixes which draw. Draw both from one source (the
   global state, as the ragged backend section's `draw()` does), and show the generator variant as
   a separate short line, or drop it (the frontend section already shows supercores from a
   generator with the masks of a template).

## Length (506 lines; the scope asked for a short page)

The API reference (65 lines) and See also are required. The rest can lose about 100 lines with no
loss to the reader:

9. **SHOULD FIX. Cut or merge, section by section.**
   - Introduction: cut the sentence at lines 27-29 ("The sections are ..."); the table headings
     and the landing page already link the sections. Keep the optimizer sentence.
   - "Seed the random state": merge the first two blocks into one `draw()` that returns `x`,
     `frame` and `u` (one seed-twice-compare instead of two; about 15 lines). Keep the draw-order
     block, the layouts block and the "nothing else draws" block; they each answer a question a
     reader will have.
   - "Jax arrays": keep the first block. The `jax.random` block repeats the own-generator recipe
     with another library; a one-line pointer to [own generator](#use-your-own-generator) plus the
     version sentence does the job (CONSIDER-level within this item; about 12 lines).
   - "On another machine": the prose paragraph can be four sentences once findings 1-2 are
     applied; replace the `x`/`z` block as in finding 4.
   - The two backend sections: they do earn a place, because the backend-only user needs to see
     that the backend constructors obey the seed and how to build raw data from a generator, and
     the guide makes the backend user first-class. But the save blocks (lines 370-382 and 417-427)
     repeat `create.md` ([ragged cores](create.md#ragged-cores),
     [uniform supercores](create.md#uniform-supercores),
     [backend tangent vectors](create.md#backend-tangent-vectors)) and should be replaced by those
     links in the table cells (about 25 lines). Each backend section is then one or two blocks.
     Keep them as two programs (one per table column, as the guide's grain asks); with the save
     blocks gone they are short.

## Writing

10. **CONSIDER. Line 255**, "up to rotation where singular values tie": a QR has no singular
    values; "where singular values tie (for an SVD)" or drop QR from the sentence.

VERDICT: REVISE
