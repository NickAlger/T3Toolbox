# Critique r1: docs/howdoi/numpy_jax.md

Guard: `ok` on both exports (main and branch). Every program was also run on the floor environment
(jax 0.4.30, py3.9); seven of eight print exactly what the page shows; `numpy_jax_vmap.py` crashes
(finding 1). The page uses no sampling operation and mentions `jax.grad` once, in See also. Scope
respected.

## What the writer asked to check first

**Rank caps and tolerances: the deviation from the scope note is right.** Trace counts on both
exports (a list appended to inside the jitted body), with 4 modes `(6, 7, 8, 9)` and other seeds,
not only the page's example:

| Case | Ragged | Uniform |
|---|---|---|
| new values, same structure | 1 (no recompile) | 1 |
| object rebuilt from the same arrays (`T3(*x.data)`; `UT3(..., UT3Masks(*copies of masks))`) | 1 | 1 |
| numpy float64 input where float32 jax was compiled | 1 | 1 |
| new Tucker or TT ranks | recompiles | recompiles, also at identical padded sizes (supercore shapes equal) |
| same ranks, larger padded sizes | n/a | recompiles |
| new `shape`, same padded sizes | recompiles | recompiles (`shape` is aux) |
| new stack shape | recompiles | (not tested) |
| tangent at a new point, same ranks (`retract` step) | 1 | 1 |
| tangent at a frame of new ranks | recompiles | recompiles, also at the same padded sizes |

So in neither layer can ranks change without a recompile, the uniform `t3svd` has no `rtol` (a
`TypeError` on both exports), and a traced cap fails in both layers. The page's answer (round
eagerly to a tolerance, pass the chosen ranks as static caps) is the right one, and agrees with
`docs/uniform_backend_jit_recipe.md` and `uniform_pytree_composition.md` ("a genuinely different
structure → recompile"). The prose at lines 248-249 is accurate.

**Uniform backend conversion:** correct for uniform T3 data, wrong for uniform frame data (finding 3).

**The `tree_to_jax` trap:** accurate on both exports. `tree_to_jax(x)` turns the shape ints and
masks into jax arrays; eager `ut3_norm`, `ut3_to_dense` and `ut3svd(max_tt_ranks=2)` all still run
and agree, and the jitted closure raises `TracerArrayConversionError`, as the page says.

## Findings

1. **MUST FIX. `jax.vmap` over a frontend object crashes on jax 0.4.30, a supported jax.** The
   library supports jax 0.4.30 to 0.10 (the CI floor leg), but `examples/howdoi/numpy_jax_vmap.py`
   fails there on its first `vmap` (line 422):
   `jax.vmap(lambda x: x.norm())(xs)` → `AttributeError: 'object' object has no attribute 'shape'`,
   raised from `TuckerTensorTrain.validate` inside the pytree unflatten (old jax unflattens with
   `object()` placeholders). The tangent pattern on lines 458 fails the same way. What works on
   **both** jax versions (tested): map over the raw arrays and build the object inside,
   `jax.vmap(lambda d: t3t.TuckerTensorTrain(*d).norm())(xs.data)` and
   `jax.vmap(lambda vd: t3t.MANIFOLD.norm(t3t.T3Tangent(frame, t3t.T3Variations(*vd))))(us.variations.data)`
   (both `(4,)`, and equal to the stacked results). Teach that spelling (it works in every
   supported version), or keep the direct one and say plainly that it needs a newer jax and that
   `.data` is the portable route. `jax.jit` of objects is fine on 0.4.30 (all other programs match).
   Add this to the "surprised me" list in `writer_notes.md`.

2. **SHOULD FIX. The Batch row says frontend `jax.vmap` works, but it is ragged only.** Line 35:
   "`jax.vmap`, or the stack" in the Frontend column, which the intro (line 13) says is "the same
   on every class". A uniform T3 cannot be vmapped (the page shows this), and neither can uniform
   tangent variations: `jax.vmap(lambda v: UNIFORM_MANIFOLD.norm(UT3Tangent(ufr, v)), in_axes=1)(uus.variations)`
   → `ValueError: Inconsistent shapes for UT3Variations`. Write "ragged only; uniform: the stack"
   in the cell, and in the tangent paragraph (lines 450-452) say the close-over-the-frame pattern
   is for ragged tangents; a uniform tangent stack uses the stack (`UNIFORM_MANIFOLD.norm(uus)`
   gives shape `(4,)`).

3. **SHOULD FIX. The uniform backend conversion only fits uniform T3 data.** Table line 22 and
   line 538: `(to_jax(x[0]), to_jax(x[1])) + x[2:]`. The table says `x` is "the raw arrays an
   object holds", but a uniform frame's data is `(D, U, L, R, shape, masks)`, and the expression
   leaves `L` and `R` numpy (tested: `all supercores jax: False` for `UT3Frame.data`). Use
   `tuple(to_jax(a) for a in x[:-2]) + x[-2:]`: tested correct on uniform T3, frame and variations
   data (supercores jax, `shape` ints and masks numpy untouched). Same for the numpy direction with
   `np.asarray`. (Uniform weights data is a 5-tuple with no `shape`; a pointer at most.)

4. **SHOULD FIX. "a relative error of about `1e-7`" (line 120) is too optimistic and disagrees with
   the page it links.** `checking.md#float32-and-jax` says "about `1e-7` to `1e-5`". Measured, 4
   modes, seeds 0-4: `x + y` in float32 has 1.0e-7 to 1.3e-7, but its `t3svd` 1.2e-6 to 2.2e-6.
   Say "`1e-7` to `1e-5`, depending on the operation", or drop the number and leave it to the link.

5. **SHOULD FIX. The first jit check compares the jitted function with itself.** Line 173:
   `np.allclose(z.to_dense(), sum_and_round(x, y).to_dense())` is true for any deterministic
   function; it does not show that jit gives the eager answer. Compare with the eager call,
   `(x + y).t3svd(max_tucker_ranks=3, max_tt_ranks=3)[0]` (tested: relative difference 0.0 on the
   page's inputs; 8.5e-7 against the float64 numpy result, so `np.allclose` passes either way).

6. **CONSIDER. Show the non-static cap error.** A reader who forgets `static_argnames` gets
   `TypeError: iteration over a 0-d array` (ragged and uniform, both exports), which does not say
   "make it static". A two-line `try`/`except` under "Rank caps and tolerances" would save them a
   search.

7. **CONSIDER. "a tangent vector's `(frame, variations)`" (line 478) for `tree_to_jax`.**
   `T3Tangent.data` is the pair of objects, and `tree_to_jax(u.data)` raises `TypeError` (dtype
   object). The backend tuple is `(frame.data, variations.data)` (tested: converts every leaf).
   Spell it that way.

8. **CONSIDER. Name all of the compiled-in structure once.** Lines 9-10 and 183 say "shapes and
   ranks"; the stack shape and the dtype are too, and for uniform objects also the padded sizes
   and `shape` at the same padded sizes (table above). One sentence would cover it. That a numpy
   float64 input reuses the float32 compilation is also worth half a line, since line 203 calls
   with numpy.

9. **CONSIDER. The backend predicates the scope named.** `backend.common.is_jax_ndarray` (one
   array) and `backend.common.jax_available` (is jax installed) are not mentioned. They cannot be
   API-linked (a lambda and a module flag), but a backend user writing their own dispatch wants
   them; an unlinked mention in the "Ask whether it holds jax arrays" row or in the jax-absent
   sentence (line 112) would do.

VERDICT: REVISE
