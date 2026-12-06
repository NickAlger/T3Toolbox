# K1 part 3, prose, response to round 1

The fifth implementer, 2026-12-01. All seven findings accepted, with the orchestrator's rulings; `k1/prose_edits.md`
§2 (and §7's part-4 item) revised. The revised examples rerun on the prototype (33 and 17, all pass); no after-line
over 120 columns; the module docstring's unchanged lines are the same set as listed (rechecked by `difflib`).

1. **The relative-weight caution (accepted).** Restored the plan's condition: "a relative full weight computed on the
   Taylor data, ``1 / abs(y_taylor)``, passed beside the ``k!`` table ..., weighs slot ``k`` by ``k_1! ... k_m!`` more
   than the relative misfit; computed on the derivative data, ``1 / abs(y_derivatives)``, it gives the derivatives'
   relative misfit exactly". Checked first: `k1/part3_check_math.py` check 7b (both statements, and that `1/|y|` is
   not the same array in the two coordinates). "A full weight is the same in both coordinates" became "a full weight
   chosen for the derivative residuals is passed as it is" in the four places (the walk-through,
   `derivative_block_weight_to_taylor`, both `prepare_*`). My first version had lost the condition.
2. **Part 4's fit described on part 3's tree (accepted, as ruled).** The "pass it to the fit" sentences stay as the
   final text; the paragraph "**The batch's one weight**" gains one marked (bold) transitional sentence: "Until the
   batch takes the two weights, a block weight reaches a fit only as that one weight: placed by `blocks_to_weight`
   for the apply and entries kinds, and written out to `z`'s shape for probe (`blocks_to_weight`'s probe weight has an
   edge of 1, which the engine refuses)". The probe clause is there because a probe block weight written out by hand
   does reach a fit. §7's part-4 item says part 4 deletes the sentence.
3. **"The kind is in the name" (accepted).** Scoped to "each function of the two weights whose computation, or the
   check of its arguments, depends on it"; "the other functions that depend on it still take ``kind`` (below)".
4. **`derivative_block_weight_to_taylor` (accepted).** It now says it checks shapes only, that a weight whose sizes
   coincide with a table's (an apply `F + W` with `W = (n + 1,)` at one jet variable) is read as one, and that the
   caller says which table it is by passing a block weight. The example's lead says only that `F + (1,)` is refused
   by its trailing axis.
5. **`test_jets.py:936` (accepted).** Added to §2.8: `TestFrontendReach`'s not-re-exported list gets the four
   converters in the pair's place.
6. **`_weighted_sum` (accepted, as ruled).** §2.0 says ruling 50's item is settled without an edit; §2.9 lists ruling
   50's other carried items (the `block_weight` annotation, the two test gaps, the dtype mutant's note) as the build's
   first step.
7. **Backend dispatch (accepted).** §2.9: every new function reads numpy against jax from all its array inputs, named
   per function; `test_dispatch`'s new rows include a jax block weight beside numpy data. Also in §2.9, from your
   mathematics: the inverse converters' `nan` / `inf` for a zero or underflowing weight, kept true and kept tested.

Your correction to §2.8's reasoning (item 2 describes nothing: no cause in part 2's red record moves) is taken for the
build's record.
