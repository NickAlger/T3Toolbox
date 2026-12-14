# The duplicate `allclose` fix (2026-12-05)

**Deleted** the three older, live `allclose` definitions (one-sided reference `||a - b|| <= atol + rtol * ||b||`,
fixed `rtol=1e-9`): `T3Frame` (12 lines) and `T3Variations` (10 lines) in `t3toolbox/frame_variations_format.py`,
and `UT3Variations` (17 lines) in `t3toolbox/uniform_frame_variations_format.py`. The newer definitions from
2026-08-24 (symmetric reference `max(||a||, ||b||)`, `rtol=None` means `safety.comparison_rtol`) are now live.

**Changed** in the survivors:
- `UT3Variations.allclose`: its norms now select the real slots (`cw.corewise_stack_dot(..., mask=real)`, the mask
  from `common._supercore_real_slots`, the pattern of `UT3FrameWeights.allclose`) instead of `apply_masks()`, which
  multiplies by the masks and so turned `nan` in the padding into `nan` (body: 7 lines become 8). Docstring: the false
  line "Bitwise incl. padding" now reads "Bitwise on the real slots".
- `T3Variations.allclose`: **a minimal fix of the newer definition** (+3 lines): a stack-shape mismatch now raises
  `ValueError`, as its docstring says structural mismatches do. Before, `corewise_sub` broadcast an unstacked
  operand against a stacked one and the method returned a silent scalar `False` (or a numpy broadcast error, by
  argument order). The old definition did not raise either.

**First run of the newer definitions** (numpy and jax, unstacked and stack (2,)): equal, rounding-level (1e-13),
different, `a` vs `a/2` at `rtol=0.6` (symmetric now: both `True`; the old one said `False` one way), `a` vs zero
(`False` both ways), structural mismatch (raises: `T3Frame` through the T3 subtraction, `UT3Variations` on its mask
check, `T3Variations` as above), `nan` in the uniform padding (verdict unchanged, both directions). A relative
difference of 3e-8 is close on jax (default `rtol` follows float32), not on numpy. All as the docstrings say, apart
from the `T3Variations` stack case.

**Callers** of `.allclose` on these three classes: none in the library (`fitting.py`/`optimizers.py` call it on
trains; the tangents' `allclose` computes its own norms). Tests: `test_frame_variations_format` (503-511),
`test_uniform_frame_variations_format` (721-723, 1170), `test_equality_semantics`; all compare equal objects or
clearly different ones, so none relied on the old default or the one-sided reference; all pass. The maintainer's
untracked `examples/howdoi/` scripts call `frame.allclose` on same-point frames (numpy): unaffected.

**For the release notes.** `T3Frame.allclose`, `T3Variations.allclose` and `UT3Variations.allclose` now behave
as the 2026.2.0 notes said they did: the reference is symmetric (`a.allclose(b) == b.allclose(a)`), and the default
`rtol` follows the array type (looser for jax float32 arrays). Until now an older duplicate definition of each
shadowed the documented one; `T3Variations.allclose` also now raises on operands of different stack shapes.

**Tests** (`tests/test_equality_semantics.py`): the symmetric reference and the default tolerance per array type
for all three classes; the stack mismatch; `nan` padding for `UT3Variations`; and an `ast` test that no class in
`t3toolbox/*.py` or `t3toolbox/backend/*.py` defines a method twice (setters/deleters and `overload` excepted).
Every new test fails on the old library tree (the `ast` test lists exactly the three duplicates) and passes now.
No other source-scanning test file fitted (`test_import_graph.py` pins import facts only), so it lives here.

**Gate.** Doctests of both changed modules: 25 passed. Full suite (`-n 2`): 2,088 passed, 7 skipped, 1 xfailed,
96,229 subtests, vs the corewise-mask record's 2,083 / 96,223; `tally.py` shows exactly the 5 new nodes (6 new
subtests) and nothing else. Floor env (py3.9, numpy 1.22, jax 0.4.30): `test_equality_semantics.py` 16 passed.

**Not checked:** the slow tier, Sphinx, jit of the three methods (`test_dispatch` covers only `UT3Frame.allclose`),
duplicates in nested classes or in subpackages other than `backend/`.
