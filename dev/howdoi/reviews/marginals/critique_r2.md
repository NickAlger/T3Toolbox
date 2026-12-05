# Critique r2: docs/howdoi/marginals.md

The guard prints "ok" on both exports. I verified each fix by running code against both exports, on
a 5-mode T3 (shape `(5, 7, 4, 6, 3)`) with stack shape `(2, 3)`, seed 3. The page's example is
3-mode and unstacked, so this is a different input on purpose.

## Earlier findings

1. **MUST FIX (padding claim): resolved.** The claim that the padding's value does not matter is
   gone. The page now says to pad with zeros (lines 384 to 385 and 404), and the table cell says
   "zero-padded".
2. **SHOULD FIX (uniform snippet for one size, unstacked only): resolved.** The snippet now takes
   `d` and `N` from `x[0].shape`, and the reshape broadcasts over the stack. On the stacked 5-mode
   input, `ut3_full_sum` of the weighted data matches
   `einsum('stabcde,a,b,c,d,e->st', ...)`: True on both exports.
3. **SHOULD FIX (`x.size` on uniform): resolved.** The table now uses `math.prod(x.shape)`, and the
   partial mean is marked ragged only. On the stacked 5-mode input,
   `ux.sum() / math.prod(ux.shape)` equals the dense mean per element: True on both exports.

## Changed passages

- 4 (inner twins): `t3_inner_product` and `ut3_inner` run in the backend programs, and the guard
  shows True for both. On the 5-mode input in r1 they matched the dense result on both exports.
- 5 (the table cells): the marks on the weighting and tangent cells are accurate.
- 6 (weights per stack element): the new clause is correct. With `stack_shape=(2, 3)`,
  `B * w[..., None, :]` matches the dense `einsum`: True on both exports.
- 7 (wording): "some may no longer be minimal" is accurate.

No new findings.

VERDICT: SIGN OFF
