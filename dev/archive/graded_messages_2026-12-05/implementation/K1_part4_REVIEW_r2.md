SIGN OFF

# K1 part 4, build review round 2

Reviewer 9 (Claude), 2026-12-01. On `K1_part4_RESPONSE_r1.md` and the tree after its fixes.

- **What moved since round 1** (a diff against my round-1 copy, `scratchpad/reviewer9/built/`): in the library, only
  the last sentence of `_y_metric_y_terms`' docstring (`backend/fitting.py`); in the tests,
  `test_optimizers_frontend.py`, `test_data_preparation.py` and `backend/test_curvature.py`; nothing in `docs/` or
  `examples/`. The three files pass (172 passed, 964 subtests, `-n 2`), so do `backend/fitting.py`'s doctests (5), and
  no added line is over 120 columns. With only these changes no suite run is needed.
- **Finding 1 (2026.5.0): resolved.** The test's docstring (`tests/test_optimizers_frontend.py:1569-1573`), the
  handover's departure 1 and the battery's row comment now say what I measured. 2026.5.0 ran packed old-form probe data
  on a uniform `x0` with the ragged numbers; `282b46a9` refused it; part 4 restores the run bitwise; no release-notes
  line. One clause is not my measurement: "from P16 on". I measured 2026.5.0 and `282b46a9` only, though P16 is
  where the translation and its `prepare_batch` check came in, so it is plausible.
- **Finding 2 (no weight, order 2): resolved.** `test_each_old_form_is_the_new_form` checks the `k!` block and no full
  weight for probe and apply derivatives. The two pins, `Q_applyd2_noweight` and `R_probed2_noweight`, are
  `282b46a9`'s: I reran `k1/part4_pin_order2.py` on my own archive of it and got the same digits; the built tree gives
  the same. Mutant R10 now fails 4 tests of `test_optimizers_frontend.py` (it had failed none).
- **Finding 3 (the harness's full-weight branch): resolved.** The test is
  `test_curvature.TestExactLocalModel.test_stacked_with_a_full_weight_equals_per_element`. Its expectation does not
  rest on the two functions alone: each element's model, built through `at_element`, is also compared with the
  unstacked fit's model on the original arrays (`F.fit` without `shared_over`/`at_element`). It also asserts the full
  weight's shapes and that the block weight is the same object. Mutant R11 now fails it (1 failed; before, none).
- **Finding 4: resolved:** the module docstring no longer names `check_weight`.
- **Point 5 (the helper's dtype sentence): true of the code.** Measured through `y_block_sumsq`: float32 `y` with a
  float64 weight gives float32; float64 `y` with a float32 weight gives float64. Integer `y` gives float64, with no
  weight and with a float32 weight. That is the promotion of `y`'s dtype with the metric's, the metric's being the
  lowest floating precision of `y` and the weights given.

Nothing left running.
