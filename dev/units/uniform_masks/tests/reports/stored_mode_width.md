# The stored mode width is drawn: the tests this broke

`random_t3` now draws the stored mode width `N`: `max(shape)`, or one more. Twelve failures followed, as pytest counts them (each `subTest` is one).
They are in five test methods. A sixth method passed at its own seed only by luck. All six assumed the old width; none failed by the luck of a draw
of numbers, and no function turned out wrong on the new input.

| Test | Failures | Cause | Repair |
|---|---|---|---|
| `test_backend_to_dense_norm_inner.py`, `TestUt3Inner.test_boundary_legs` | 6 | `x` and `y` are drawn separately, and `ut3_inner` takes two operands of one `N`, as its signature says | `y` is drawn with `N=x.N`, as `test_definition` there does; the width of `x` stays random |
| same class, `test_cores_of_extreme_scale` | 2 | the same | the same |
| same class, `test_refuses_a_boundary_that_does_not_fit_the_widths` | 2 | the same: the two widths `N` were refused before the boundary was looked at | the same |
| `test_project_ambient_transport.py`, `TestProjectAmbient.test_refuses_what_does_not_fit` | 1 | the input of other mode sizes was `z` relabelled as `(4, 5, 7)`, which needs `N >= 7` | a T3 of shape `(4, 5, 7)` is drawn, with the frame's legs, so that only its mode sizes are wrong |
| `test_uniform_reference.py`, `TestRandomT3.test_what_it_promises` | 1 | asserted `N == 7` | asserts that both widths are drawn, and that `N=` is kept |
| `test_scaling_and_sums.py`, `TestUnscaleModes.test_refuses_scales_of_another_layout` | 0 | scales of width 7 and 6 written out for an `x` of width 7; it fails when `x` has width 6 | the widths are `x.N`, and `x.N + 1` for the wrong one |

In `_uniform_reference.py` the docstring of `random_t3` still promised "a mode axis one longer than any mode needs"; that clause is removed. No code there changed.

## Checks

- Both test targets at the seeds as written, and with every seed shifted by 100, 200, ..., 800: all pass.
- The width fixed for all draws at `max(shape)`, then at one more, then alternating from draw to draw, starting with either: all pass, except that with a
  fixed width `test_what_it_promises` fails, as it should, since it asserts that both are drawn. The alternating runs are the ones that show two operands
  that need one width.
- Each refusal in the three repaired refusal tests was read at both widths: it is for the reason that its case names.
- The expected failures in `tests/uniform` were run as ordinary tests at both widths: each still fails for the reason written beside it.

The seeds were shifted, and the width fixed, by a small pytest plugin in the scratch folder and not by editing copies of the files.

## Noticed, and left alone

- **Refusals of `ut3_inner` do not name it.** With `'open'` legs of two widths the message starts with `ut3_inner_product`, the function it calls; with a
  boundary matrix of the wrong shape it names no function. The type and the argument named are right. To see it:
  `x, y = random_t3(rng, r=5, N=7)[0], random_t3(rng, r=6, N=7)[0]`, then `ut3_inner(x.supercores, y.supercores, x.shape, 'open')`, and the same with
  `np.ones((6, 5))` in place of `'open'`.
- **`random_frame` still stores `max(shape) + 1`** unless given `N=`, so frames and tangent vectors have the blind spot that this change closes for T3s.
