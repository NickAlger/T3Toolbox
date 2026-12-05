# Corewise `mask=`: review of the implementation

**Verdict: sign off.** Nothing must change. Two optional trims are listed under "Size".

Reviewed: `git diff` on `corewise-mask` (13 files), the handover. Scratch scripts are in the session scratchpad,
`cwmask_review/` (`impl.py`, mutation copies under `mut/`).

## Size

Every code line serves the argument, the nine wirings, J1 or J2. About 30 of `corewise.py`'s lines are signature
reflows that the signature style forces once a longer argument joins: they are necessary, not padding. The two
private helpers are the smallest form:
- `_mask_children` (6 lines) is the tree walk plus the mismatch error.
- `_selected` (6 lines) does the selection, the broadcast check and the `None` passthrough that keeps `mask=None` on today's code.

`_supercore_real_slots` (`backend/common.py`, 4 lines) is as planned. Option B in `utv_corewise_inner` is a 3-line
inner function.

Optional trims (improvements, not needed by J1, J2 or the argument):
1. The sentence "To compare the padding too: `corewise.corewise_equal(...)`" added to five `corewise_equal`
   docstrings (`UT3Frame`, `UT3Variations`, `UT3FrameWeights`, `UniformTuckerTensorTrain`, `UT3Weights`, plus
   `PackedVectors`). It is useful because J1 removes a capability from the method, but one place would do, for
   example `docs/numerical_contracts.md`.
2. The two added "bitwise route" assertions in `tests/test_packed_frontend.py` (166, 188). They test the bare
   function, which `test_corewise.py` already covers.

The other docstring edits are what J1 or J2 makes necessary: the old text said "incl. padding" or "robust to garbage".

## Correctness (targeted runs, all as expected)

- **`mask=None` is unchanged.** The values of all seven functions on a random nested tree are bitwise equal to `HEAD`'s
  `corewise.py` (executed from `git show`). The traced jaxprs of `stack_dot` and `norm` are identical to `HEAD`'s.
- **With a mask.** `nan`, `±inf` and `1e300` outside the mask leave `dot`, `norm` and jitted `norm` at the reference
  computed on the real entries. Equality is `True` with junk outside and `False` with `nan` inside. A traced mask
  raises `TracerArrayConversionError` (it is never traced silently). The dispatch row checks the finite gradient
  and the jit value.
- **J2 (option B).** `utv_corewise_inner` against `HEAD`'s, with finite junk in the padding, stack `K+C = (3,)+(2,)`
  and `n_stack` 0, 1 and 2: 0 bitwise differences in 75 cases. With `nan` or `inf` in the variation padding, the
  tangent's `allclose`, `corewise_norm` and `corewise_inner` equal the clean tangent's, and its `allclose` agrees
  with the variations'. The uniform example `fit_hilbert_uniform_newton_cg.py`, run under `HEAD` and under the change,
  prints identical output.
- **J1.** `nan` padding gives `corewise_equal(self)` `True` on `UniformTuckerTensorTrain`, `UT3Frame`, `UT3Variations`,
  `UT3Tangent` and `UT3Weights`. Changing one real slot gives `False`, and another width gives `False`. The three
  flipped assertions and the rewritten line 459 (now `np.array_equal` on the arrays) in `test_packed_frontend.py` are
  right.
- **The live `UT3Variations.allclose` (line ~903) is wired right.** It uses `self`'s real slots for both norms, which
  is sound because `-` (`_check_same_tangent_structure`) raises on differing masks first.
- **The tests can fail.** Each of four mutations on a scratch copy fails tests:

  | mutation | caught by |
  |---|---|
  | mask ignored in `corewise_equal` | `test_corewise` equal and broadcast tests; `test_equality_semantics` for every class |
  | dot selecting the product instead of the operands | the dispatch row's gradient check |
  | `utv_corewise_inner` back to a multiply | `test_tangent_reductions_ignore_the_padding` |
  | `UT3Weights.corewise_equal` unwired | `test_corewise_equal_ignores_the_padding[UT3Weights]` |

  The four touched test files pass on the change (66 tests, 550 subtests).

## The three open points

- **A `None` leaf inside a mask tree:** leave it silent and undocumented. It means "no mask on this leaf", which is
  the only sensible reading, and no wrong answer can come of it. A check would cost a line and a test for no failure.
- **`errstate` for `±inf` in the padding:** leave it. The answer is right, `inf` padding is unusual, and three
  `errstate` sites would be spill. My own `UT3Weights.allclose` run with `inf` padding raised no warning; the
  implementer's case may be a different class.
- **The examples step:** the change reaches the examples only through `utv_corewise_inner` (the uniform geometries'
  inner product). It is bitwise unchanged on finite padding, and one uniform example's output is identical under
  `HEAD` and the change. Nothing else in the change reaches an example. Running the step at the gate is enough; no
  finding is expected.
