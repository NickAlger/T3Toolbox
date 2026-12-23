# Archived 2026-12-23: U14, rank 0, `d = 1`, non-minimal points, uneven stacks

This folder is history: the unit's page, moved here from `dev/units/degenerate_chains/`. Nothing here is kept up to date. Built with the maintainer on 2026-12-23, on `graded-messages`.

**Read first:** `README.md`, "Built with the maintainer". All seven items are done or closed; nothing moved elsewhere. The tests: `test_one_mode` and `test_the_zero_tensor` in
`tests/test_uniform_manifold.py`, `test_caps` in `tests/backend/test_edge_cases.py`, `test_legs_of_different_sizes_across_a_stack` in `tests/test_boundary_arguments_ut3.py`.

Found on the way, and fixed: `x.inner(y, 'open', 'open')` took the first word for `use_orthogonalization`, which is keyword-only now, in `inner` and `norm`.
