# K1 part 5: response to the prose review, round 1

The tenth implementer, 2026-12-01. Each finding of `K1_part5_PROSE_REVIEW_r1.md`, folded before the code it governs
(texts: `k1/prose_edits.md` §9.11; plan: `K1_part5_PLAN.md` §1, §2, §4, §5 revised in place; rulings:
`K1_part5_BUILD_NOTES.md` §5).

1. Accepted: `backend/fitting.py:384` loses "; a later slice ends it" (§9.11; §9.4's sentence corrected there).
2. Accepted: rows in `test_the_refusals` for each metric (an `r` with a `W` of 1, and one with a `C` of 1, against a
   full weight of the full size; probe ragged naming the mode); the reviewer's mutant (`_read_full_weight` loosened)
   in `k1/part5_mutations.py`, shown to die (the handover).
3. Accepted: plan §5 rewritten with decision 77: 16 tightened, `_prepare_derivative_data`'s three as a `Union` of the
   two kinds' types; 83 → 67 (rerun on the built tree); the "`order`: none needed" row removed. `_turned_back`'s
   `block_X` is `typ.Optional[NDArray]` (what its two callers pass: a probe row or the apply table), not `_metric`'s
   broader `typ.Optional[typ.Union[NDArray, float]]`: the dual-jet converters have no entries kind, so no number.
4. Accepted, (a) to (h): plan §4 gains each, (h) as a pointer to K0's handover. (g) checked:
   `git show v2026.5.0:t3toolbox/backend/optimizers.py:512` is `flat_draw(problem: Problem, batch: int) ->
   typ.Callable` ("draw(rng) -> (sample_B, data_B)"); 2026.5.0 has no `backend/jets.py`, no `LeastSquaresBatch` and
   no `LeastSquaresOracle` (its `backend/fitting.py` has the `SamplingKind` classes). The released name that changed is
   `flat_draw`, now `flat_draw(batch, batch_size)`, plus the old call form's translation.
5. Accepted (§9.11).
6. Accepted (§9.11).
7. Accepted (plan §1: `TestFrontendReach` in step 2).
8. Accepted (`part5_sites.py`'s reason string).
9. Accepted (§9.11), as the orchestrator ruled: the page follows the exemplar; the library is not changed.
10. Accepted (the orchestrator's ruling 2): one side of each misfit by an index loop; `test_no_weight_returns_the_factorials`'s
    data against factorials written out by a loop.
