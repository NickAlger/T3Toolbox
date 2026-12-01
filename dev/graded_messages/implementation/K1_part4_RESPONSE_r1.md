# K1 part 4: response to review r1 (the eighth implementer, 2026-12-01)

All five findings accepted and fixed; nothing else touched. Reruns: `tests/test_optimizers_frontend.py`,
`tests/test_data_preparation.py` and `tests/backend/test_curvature.py::TestExactLocalModel` (107 passed, 354
subtests); the module doctests of `backend/fitting.py` (5 passed); mutants Q18 to Q20 (`k1/part4_mutations.py`, appended
to `k1/part4_mutations.txt`): all CAUGHT. Nothing running.

1. **Accepted (should fix).** The test's docstring (`tests/test_optimizers_frontend.py`, `test_a_packed_old_probe_
   dataset_on_a_uniform_start_is_the_ragged_one`) and the handover's departure 1 now say: 2026.5.0 ran a packed
   old-form probe dataset on a uniform `x0` with the ragged dataset's numbers; the branch refused it from P16 on
   (`282b46a9` included); part 4's translation (P4-5) restores the released run, bitwise. The test stays, as a pin of
   released behaviour; no release-notes line. The battery's two comments on that row say the same.
2. **Accepted (should fix).** Two order-2, no-weight cases: in `test_each_old_form_is_the_new_form` (probe and apply
   derivatives: the batch's block weight is the `k!` table, `[1, 1, 2]` per mode, and no full weight) and two pins
   in `TestTheTranslation.PINNED` / `test_newton_cg_weight_forms_and_kinds`: `Q_applyd2_noweight` (23.557029760782687,
   24.51594928189586), `R_probed2_noweight` (453.9038406334754, 25.28044125905997), taken from a `git archive` of
   `282b46a9` by `k1/part4_pin_order2.py` (that tree's own `_tr_problem` / `_tr_x0`; output `k1/part4_pin_order2.txt`;
   part 4's tree prints the same digits; `v2026.5.0`'s tests lack those helpers, so the pins are `282b46a9`'s). The
   file now holds 21 pins. Mutant Q18 (no block weight in place of the `k!` table) is caught (2 failed).
3. **Accepted (minor).** New `TestExactLocalModel.test_stacked_with_a_full_weight_equals_per_element` in
   `tests/backend/test_curvature.py`: a plain probe fit with a full weight per entry and a block weight, through
   `shared_over` (the full weight gains its size-1 `C` axis; the block weight is the same object) and `at_element`
   (the axis dropped); each element's gradient, hvp and quadratic equal the element's model, whose gradient is the
   unstacked fit's on the same arrays. Mutants Q19 (`shared_over` without the placement) and Q20 (`at_element` without
   the pick) are caught.
4. **Accepted (minor).** `tests/test_data_preparation.py`'s module docstring: "(as a batch's block weight, its
   ``check`` accepts them)", one line changed.
5. **Accepted (minor).** `_y_metric_y_terms`'s last sentence now says what the dtype is: "The dtype is the promotion of
   ``y``'s with the metric's (the lowest floating precision of ``y`` and the weights given, ``_metric``'s rule)."
   The grep of the lines part 4 added to `t3toolbox/` for parts, slices, `K1`, `P4-` and `P16`: one hit left,
   `_y_metric_y_terms`'s "a later slice ends it" (the marked transition you keep); nothing else.
