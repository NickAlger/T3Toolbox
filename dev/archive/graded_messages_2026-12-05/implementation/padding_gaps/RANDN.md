# UNIFORM_COREWISE.randn: zero padding (2026-12-05)

- `t3toolbox/uniform_manifold.py`, `UniformCorewiseGeometry.randn` (~l.1162): returns
  `self.project(UT3Tangent(frame, _randn_variations_at(frame, stack_shape)))`, as the manifold twin does. Same
  frame object; real slots bitwise the same draw (`_select_real_slots` is a `where`); docstring says so.
  `randn_like` delegates, so it is covered.
- Backend twin: `UniformCorewiseGeometryOps` has no `randn`; nothing to change.
- Test: `tests/test_uniform_manifold.py::TestUniformCorewiseGeometry::test_randn_zero_padding` (a varying-rank
  stacked frame and a padded C=(2,) frame, each with K=() and K=(3,): padding exactly zero, frame `is` the given
  one, real slots equal the raw `_randn_variations_at` draw at the same seed, and the raw draw had junk there).
- No junk-coverage row: `run_case` needs the clean and junk calls bitwise equal, so a random row would have to
  reseed the global stream inside the lambda; not a one-liner.
- Gates: module doctests 8 passed; test_uniform_manifold 104 passed / 324 subtests (also 104 on the tttt floor);
  test_junk_coverage 7 / 115; full suite 2,093 passed, 7 skipped, 1 xfailed, 96,243 subtests; tally vs the
  last run: the new test only (+1, +4 subtests).
- Finding: `test_project_is_identity` builds its tangent with `UNIFORM_COREWISE.randn`, so its "padding
  selected to zero" check is now vacuous (input padding already zero). Still passes; not changed.
- Follow-up: `test_project_is_identity` now builds its tangent from the raw `_randn_variations_at` draw (junk in
  the padding, asserted) so "padding selected to zero" checks something again; with `project` monkeypatched back
  to the identity (a scratch script, nothing left in the tree) it fails. test_uniform_manifold: 104 passed on both
  environments.
