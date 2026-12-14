# Critique, round 2: `docs/howdoi/create.md`

Guard: `docs/howdoi/create.md: ok` on both the branch and the main export.

## Round 1 findings, checked by running code (both exports)

1. **Resolved.** The stacked section now says `t3svd_dense` does not infer the stack and shows the
   result: `() (4, 10, 11, 12)` without `stack_shape`, and lossless with it. Also checked on other
   inputs: for `stack_shape=(2, 3)` on a `(4, 5, 6)` T3, the backend `dense_t3svd` without
   `stack_shape` gives 5 Tucker cores. With `stack_shape`, `rtol=` and `atol=` each raise
   `ValueError`. So "the backend `dense_t3svd` behaves the same" is true.
2. **Resolved.** The false sentence is gone. The backend prose says `.data` is taken "for brevity"
   and links the backend constructors on the sibling page. The table's "Make one" row links there.
3. **Resolved.** The table cells read `tucker_ranks, tt_ranks`.
4. **Resolved.** Both backend programs run their deep-copy cells, and both print `True` for
   "x is unchanged". The uniform "Zero" cell is gone.
5. **Resolved.** The page now introduces `corewise_equal`, `allclose` and `==` and links
   `checking.md#compare-two-t3s`. Both backend programs use `corewise.corewise_equal`. I checked
   that `allclose` really compares tensors: `x.allclose(2 * x)` gives `False`, and a T3 with the
   same tensor but different cores gives `True`.
6. **Resolved.** The tangent sections now cover reading back and saving. The page links
   `tangent_vectors.md#make-tangent-vectors` and lists it in See also.
7. **Resolved.** The row for saving and loading a frame or variations alone is there in all three
   columns. Its cells match the code (`save_core_families`/`ufv_save` were run in round 1).

The new passages were tested beyond the page's own example:
- `has_minimal_ranks` is a property on both exports. It is `False` for `from_canonical` output.
- A number for the uniform TT ranks sets the boundary too: `UniformTuckerTensorTrain.zeros((4, 5, 6), 2, 3).tt_ranks` gives `[3 3 3 3]`.
- The uniform size expressions are right.
- `x.d` and `x.stack_shape` are right.

## Length

The page grew from 905 to 946 lines because the round-1 corrections needed code: the
`stack_shape` trap, the copy checks and the equality sentence. Every addition answers a finding.
The tangent cuts took out what duplicated the sibling page. Section by section, I find each part
worth its space for this task. Nothing needs cutting. One optional trim is in finding 3.

## SHOULD FIX

**1. `ones` takes no ranks, so it does not "also take a number".** "Uniform Tucker tensor trains"
says: "Its `randn`, `zeros` and `ones` take the same arguments as the ragged ones, and also take a
number for all ranks." `UniformTuckerTensorTrain.ones` has the signature
`(shape, stack_shape=(), use_jax=False)`, and `UniformTuckerTensorTrain.ones((4, 5, 6), 2, 3)`
raises `TypeError: 'int' object is not iterable` on both exports. Suggestion: "... the same
arguments as the ragged ones; `randn` and `zeros` also take a number for all ranks."

## CONSIDER

**2. The `has_minimal_ranks` sentence comes after the block that uses it.** The from-tensor-train
block prints `t.has_minimal_ranks, t_small.has_minimal_ranks`. The sentence that introduces
`has_minimal_ranks` is the lead-in to the *next* block, `from_canonical`, which does not use it.
Either move the sentence above the tensor-train block, or move the print into the canonical block
as `print(c.has_minimal_ranks)`. That block's output would then show the conversion's redundant
boundary rank directly.

**3. Optional one-line trim in "Read it back".** `print(x.core_shapes)` and
`print([B.shape for B in x.tucker_cores], [G.shape for G in x.tt_cores])` print the same shapes.
Keep `core_shapes`.

**4. Source formatting.** Lines 37, 104, 200, 378 and 392 of the page source are not wrapped like
the rest, which matters only for diffs.

VERDICT: REVISE
