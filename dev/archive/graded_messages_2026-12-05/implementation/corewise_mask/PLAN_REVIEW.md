# Corewise `mask=`: review of the plan

**Verdict: ready to show the maintainer, with the small changes listed (1 to 4).**

The plan is the right size: one optional keyword on seven functions, one ~6-line private helper, nine one-line
rewirings, docstrings. Nothing in it is machinery beyond the task, and its "left out" list is right.

## Findings, most important first

1. **J1's account is incomplete by one assertion.** Besides the three flips (`test_packed_frontend.py` 166, 184, 185),
   `test_packed_frontend.py:459` (`again.y.corewise_equal(p.y)  # zero padding where p's held junk`) is a check on the
   *padding's content*; under (i) it still passes but no longer checks anything about the padding. Rewrite it as
   `np.array_equal(again.y.array, p.y.array)`. (`test_equality_semantics.py:91`, "deterministic sweep: bitwise too",
   weakens the same way; fine to leave, but say so.) No library code uses a uniform `corewise_equal` as a guard
   (grepped), so nothing else moves.
2. **Helper name.** `_real_slots` already exists in `uniform_tucker_tensor_train.py` with a different signature
   (and `fitting.py:461` calls `ut3._real_slots`). Give the new one another name (e.g. `_supercore_real_slots`).
   Otherwise the helper is the smallest way: no existing function returns the elementwise masks on the host
   (`_zero_the_padding` builds them from `xnp.ones_like`, traced under `jit`), and leaving `_zero_the_padding` alone is right.
3. **`UT3FrameWeights.allclose` (site 9) need not be per family:** all four families lead with `d`, so one
   `corewise_stack_dot(..., mask=self.masks.data)` over the tuple works. Only `UT3Weights` (`d` vs `d+1`) needs the split.
4. **Per-leaf `None` in the mask tree:** no call site uses it. It costs no code (the same `if m is not None`), but drop
   its test, or the feature, to keep the form to "a tree like `X`, or `None`".

## Checks run (scratch: `scratchpad/cwmask_review/r.py`, `r2.py`)

- **Survey (a):** agree with every verdict. The maps and `logical_not` keep padding in the padding; `sum`/`stack_sum`
  reduce only stack axes. `err`/`relerr` have no caller but their pass-through is two lines each: fine.
- **Argument (b):** a prototype masked `stack_dot` with `mask=None` gives the **identical jaxpr** to today's
  `corewise_stack_dot`. The `nan` gradient when selecting the product (vs finite when selecting the operands) is reproduced.
  The helper on host ones gives bool masks of exactly the supercore shapes for `UT3Frame` and `UT3Variations` with a
  `K+C` stack. A host mask closed over under `jax.jit` is correct. The masked equality gives `True` on a `nan`-padded self.
  A broadcast mask is needed (site 1's `(d,1,..,N)`). The form is the simplest one the sites need.
- **Wiring (c):** the nine sites and their line numbers match. The weight masks have the supercores' shapes. The "not wired" list is
  right: ragged has no padding, the mask comparisons must stay bitwise, and the two tensor-level `allclose` methods are not corewise.
- **Today's behaviour (§4):** confirmed `UT3Variations.allclose(clean)` is `False` with `nan` padding,
  `UT3Variations.corewise_equal(self)` is `False`, and `UT3Tangent.corewise_norm` is `nan`. `PackedVectors`' width-differs doctest
  (`True False`) is unaffected.
- **J2 measurement:** reproduced, 49 of 50 differ bitwise when routed through `stack_dot`. The plan's light alternative
  (select instead of multiply, keeping the reduction; two lines with the existing `ufv_operations._zero_the_padding`,
  already importable from `utv_operations`) gave **0 of 30 bitwise differences** with finite junk in the padding.
- **Tests (§5):** they would fail if the mask were ignored (junk tests), applied by a multiply (`nan`/`inf` tests, the
  `jax.grad` row), or broken under `jit` (the dispatch row). Their size is proportionate.

## J1 and J2

**J1: agree with (i).** Under the equivalence contract the padding is not part of the object. The cost is a released
docstring and three test flips, plus finding 1. Bitwise-with-padding stays available as `cw.corewise_equal(a.supercores, b.supercores)`.
It belongs in the P19 CHANGELOG as a behaviour change.

**J2: agree with leaving it out.** It is not a corewise wiring, and a tangent with `nan` in its padding already gives `nan` through every
other uniform operation (the multiply chokepoints), so making only its `allclose` tolerant buys little. Leaving it out moves no
optimizer number. If the maintainer wants `UT3Tangent` and `UT3Variations` to agree now, take the select alternative, **not** the
`stack_dot` routing. With finite padding, which is what an optimizer sees, the select alternative is bitwise unchanged, so no
optimizer number moves. Under `jit` it adds a constant mask per inner product. Either way, the docstrings of
`UT3Tangent.allclose` ("masked; padding don't-care") and `utv_corewise_inner` ("robust to garbage padding") should say
*finite* garbage if J2 is left out.
