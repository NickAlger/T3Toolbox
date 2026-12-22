# The doubled `allclose`: review

**Verdict: sign off. Nothing to change or add.**

Scripts: the session scratchpad, `cwmask_review/ac.py` (behaviour) and `cwmask_review/acmut/` (the mutation copy).

## Findings

1. **Size.** The three deletions are whole methods and nothing else in those classes moved. The surviving
   `UT3Variations.allclose` selects the real slots with a masked `corewise_stack_dot`, written as in
   `UT3FrameWeights.allclose`. The one docstring edit makes it true. A `T3Frame` deletion leaves one surplus blank
   line among the trailing blanks; it is cosmetic.
2. **The fix beyond the brief (`T3Variations` stack check, +3 lines)** is the minimal honest fix, and `ValueError` is the
   library's exception for a wrong shape. I ran an unstacked operand against a stack of 3, in both argument orders:
   - `T3Variations` raises its own `ValueError`;
   - `T3Frame` raises `ValueError` from the train subtraction;
   - `UT3Variations` raises `ValueError` on its mask check (the masks carry the stack).

   All three now do what their docstrings say.
3. **The newer definitions, first run.** I checked the three classes, unstacked and stacked `(3,)`, on numpy and jax:
   - **Symmetry:** `a.allclose(b) == b.allclose(a)` holds for `a` against `a/2` at `rtol` 0.4 and 0.6, and the verdict at
     0.6 is `True`. Testing at the exact boundary (`rtol=0.5000001`), stacked `T3Frame` on jax disagreed in one stack
     element. That is float32 rounding at the threshold, not asymmetry.
   - **Default tolerance:** a relative difference of 3e-8 is not close on numpy and close on jax, so the default follows
     the array type.
   - **`nan` padding:** `nan` in `UT3Variations` padding changes no verdict in either direction, and a 1% difference is
     still seen.
   - **Under `jit`:** all three methods trace and compile (`jax.jit(lambda p, q: p.allclose(q))` on jax operands, with
     the default and an explicit `rtol`). They return a jax bool of the stack shape with the eager values.
4. **The tests can fail.** I restored the older `T3Variations.allclose` on a scratch copy and four tests failed:
   - the `ast` test, naming exactly `T3Variations.allclose (2 times)`;
   - the symmetry test and the default-`rtol` test, each on its `T3Variations` subtest;
   - the stack-mismatch test.

   On the real tree `test_equality_semantics.py` passes (16 tests, 66 subtests).

   **The `ast` test's scope is right**, and wider than the notes say. `ast.walk` visits every `ClassDef`, nested classes
   included, not only top-level ones. `t3toolbox/` has no subpackage besides `backend/`, so the glob covers the whole
   library. The setter, deleter and `overload` exceptions are the legitimate repeats.
5. **Callers.** `grep` finds no library call of `.allclose` on these three classes:
   - `fitting.py:1180` and `optimizers.py:542` call it on trains (`base` is a `TuckerTensorTrain` or a
     `UniformTuckerTensorTrain`);
   - `T3Frame.allclose` delegates to the train's.

   The existing tests (`test_frame_variations_format.py` 503-511, `test_equality_semantics.py` 81-89) compare equal or
   clearly different objects. None depends on the old `1e-9` default or on the one-sided reference.
