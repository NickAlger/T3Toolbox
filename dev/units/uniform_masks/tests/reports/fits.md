# Fits: the optimizers on the uniform layer

`tests/uniform/test_fits.py` (26 tests, frontend, one of them an expected failure) and `tests/uniform/test_backend_fits.py` (22 tests, backend), for `newton_cg`,
`gradient_descent`, `mc_sgd` and `adam` on the four geometries.

No wrong number was found. The files were revised after a check (`fits_check.md`): see "After the check". They were then green at seven other sets of seeds, and the frontend file at two more; the
backend's test of the switch was sharpened after that and was green at eight.

## What is tested, and how

Every expected value comes from dense arrays: the sampling is a matrix `A` that acts on the entries of the tensor, and the gradient and both Hessians are made from
the derivatives of the tensor in its cores (`dense_model`, a page of numpy).

| Claim | How |
|---|---|
| One iteration is the dense Newton step | Gauss-Newton and exact, on the four geometries, with three modes and with two, and a group of three modes; all three kinds of data, applies with a jet axis, weights. One mode by itself |
| The local rate | manifold (frontend, order 1.5) and shared manifold (backend, order 2), the first against Gauss-Newton, which gains a fixed factor. The run to the minimizer is part of the test |
| The answer from far | one run on each geometry, from the zero tensor, from a zero-padded tensor, from ranks that are not minimal, from an augmented start |
| Stationary at the result | the dense gradient there is within the stop's bound, in the runs from far and the regularized one |
| One step of `gradient_descent` and `mc_sgd` | the Cauchy step, on a given draw too. Three steps of `adam` are its recurrence |
| The options | each changes what it should: references of the stop, forcing, damping, line search, trust region, switch |

## Findings

**1. `adam` on a manifold geometry of the new package gives no warning.** The docstring promises a `RuntimeWarning`. The check in `optimizers.adam` is
`isinstance(geometry, (t3m.ManifoldGeometry, t3m.SharedManifoldGeometry))`, which names the older classes only, so `ut3.MANIFOLD` and
`ut3.shared(ut3.MANIFOLD, ...)` pass it. Expected failure: `TestAdam.test_warns_on_a_manifold_geometry`.

    optimizers.adam(ut3.MANIFOLD, batch, (x, masks), rng, 15, max_iter=1)      # silent

**2. The docstring of `ut3.shared` asks for less than its geometries do.** It says that the modes of a group "must have one size and one Tucker rank". The fits, like
`base_point`, ask that they have the same real slots: two factors of rank 2 with their real slots at different places raise `ValueError`. `base_point` says so;
`shared` and the optimizers do not.

**3. The signature of `_CompileSeconds.register` is false of a point with its masks.** `newton_cg(timing=True)` hands it `x0`, which on this layer is `((B, G), (mask, mask))`; its annotation says a
pair of cores. Nothing goes wrong, since it only asks whether there are jax arrays in it. But it is a new finding of the signature check (`T3TOOLBOX_TYPE_TEST_MODE`), the only one of these
two files, so **CI's signature run fails with these tests until the annotation is corrected** or the key is put on the list. The key, under "refused, returned":

    t3toolbox.backend.optimization.optimizers:_CompileSeconds.register | _CompileSeconds.register: x#.tucker_cores[#] and x#.tucker_cores[#] disagree on the number of axes of C.

**4. A fit from far can end elsewhere.** This is the landscape and not a fault. In a trial of 8 seeds for each of the four runs of `test_finds_a_low_rank_tensor`, one (shared
manifold, Gauss-Newton) stopped at another critical point, with a relative error of 1. With a start and a target drawn separately and without regard to their singular values, 12 of 52
Gauss-Newton runs stopped elsewhere or used up 60 iterations, which is why `random_start` draws until no singular value is small and the target is near the start. The seeds in the files are of runs that arrive.

## What stands only in these tests

**Data for which a given point is critical** (`near_critical`). The gradient at `X` is `D^T r`, with `r = A X - y` and the columns of `D` the changes of `A X` when `X`
moves to first order. So for any `r` orthogonal to those columns, `y = A X - r` makes `X` a critical point, however large `r` is. The curvature term of the exact Hessian is linear
in `r`, so the size of `r` sets how much Gauss-Newton leaves out: the largest `|eigenvalue|` of `GN^{-1} (exact - GN)` is made 0.4, and the exact Hessian is then
positive definite. A small part of `r` along the columns makes a Newton step of the length wanted. This replaces a search for good data by one projection.

**The exact Hessian from the cores** (`dense_model`). Let `X = t(c)` and `w = grad f` in the entries. For a curve `c + e u` with `v = Dt u`, the second derivative of `f` is
`|A v|^2 + <w, D^2 t(u, u)>`. The part of the acceleration `D^2 t(u, u)` in the tangent space `T` adds `<P_T w, D^2 t(u, u)>`, which is the gradient along that
acceleration and not part of the Riemannian Hessian. So the Hessian is `|A v|^2 + <(1 - P_T) w, D^2 t(u, u)>`. It does not depend on the choice of `u`: a direction of the
cores that does not move the tensor moves it, to second order together with any other, within `T`. The regularizer adds `strength |v|^2`, since `X` is in `T`.

**The factor of Gauss-Newton.** At a minimizer with exact Hessian `H = GN + K`, the error after a Gauss-Newton step is `e - GN^{-1} H e = -GN^{-1} K e` to first order. The
matrix is symmetric in the inner product of `GN`, so the factor by which the error falls never improves from step to step and is at most the largest `|eigenvalue|`.
The test asks for the mean factor of three steps between 0.5 and 1.2 times that. The gradient's norm stands in for the error's, hence the room.

**Large `curvature_damping` gives the Gauss-Newton step.** Both terms of the curvature contain the damped lift, which goes to zero as the damping grows.

**The zero reference is at most `|A^T y|`.** It is the norm of a projection of the gradient at `X = 0`, which is `-A^T y`.

**The measure of the order.** With `g` the norm of the gradient over the reference of the stop, the tests ask `g_{k+1} <= g_k^q` at every step: `q = 1.4` where the order is 1.5,
and 1.6 where it is 2. In trials at 6 seeds each the exponents were 1.50 to 1.65 and 1.66 to 2.16; for Gauss-Newton they were 1.02 to 1.21, and its factor 0.69 to 0.99 of the
largest `|eigenvalue|`. The trust region is given a radius that does not bind.

## The checklist

The rows that these tests do not hold:

| Rows | Why not |
|---|---|
| all of `g1_jit_table`, `TestAFit::test_newton_cg` (devices), `test_back_to_numpy` | jax, which has its own table |
| `test_the_svds` | held elsewhere, as the row says |
| `TestAnEntriesFitInEveryFormOfIndex` | it is about `pack`, not about a fit: two equal batches |
| `test_retract_in_an_optimizer`, `TestAugmentedFrameWidths::test_augmented_start` | the widths a fit returns are here; those of the augmented start belong to its own family |
| `TestSeamNumerics::test_shared_one_pass` | the alignment of the augmented start: its own family |
| `test_adam_on_a_manifold_geometry_runs_and_descends` | the warning is here. That it descends is not promised: the docstring calls it unsupported |
| `sweep_models`, `test_point_data_reads_garbage_padding_as_nothing` | the local model: the family written beside this one |
| `sweep_optimizers` | the objectives in the history, their two parts and `delta_f` are here, on two geometries and not on 176 configurations |
| `test_entries_derivatives` | derivatives of entries are applies with jets, which are here |
| `test_a_query_given_the_models_held_runs_no_plain_sweep`, `test_every_query` (plan) | which queries run, a cost. No number shows it |
| `TestAllSettingsTogether`, `TestTheFitOnTheChunkedBatch` | paths of two runs. Here a step in chunks is the Newton step |
| `test_threshold_disabled_is_gauss_newton`, `test_forced_at_zero_is_exact` | that all rows are of one Hessian is here; equal bits are not |

Added after reading the checklist: the start at zero and at a zero-padded tensor, a mode width above the mode sizes, a weight for each mode, what `verbose` records, `timing`,
`masks=None`, a draw of another order, what the methods of first order return, the first loss of an untied start, `point_norm_sq` and `uniform_minimal` (with sharing).

## The fault script

Run on `test_fits.py` for the frontend functions and on `test_backend_fits.py` for the backend's, each on the class of the function. "Red" is a fault that a test sees.

| Change | frontend | backend |
|---|---|---|
| `newton_cg`, `ignore:` each of its other parameters | red | red |
| `newton_cg`, `force:verbose=True`, `force:error_table=False` | red | no such parameter |
| `newton_cg`, `force:timing=True` | green | green |
| `gradient_descent`, `mc_sgd`, `adam`, `ignore:` each of their other parameters | red | red |
| `adam`, `force:cosine=False` | no such parameter | red |
| all four, `ignore:plan` | green | green |
| all but `gradient_descent`, `ignore:use_jit` | green, 0 calls | green, 0 calls |
| all but `gradient_descent`, `force:use_jit=True` | red | red |
| `nudge` | green | green |
| `junk` | green, nothing to change | green, nothing to change |
| `uniform_minimal`, `ignore:sharing` | | red |

- `plan` changes memory and time and no number, and `timing=True` adds a record and changes no number: green is right for both.
- `use_jit` is jax, which has its own table.
- The table is of the revised files. In that run the backend's `switch_cg_forcing_power` and `switch_track` were not seen, since the shorter test of the switch had lost them; it was
  sharpened and the switch's changes run again: red. `uniform_minimal` is from the first run, and its test has not changed.

## How long they take

47 passed and 1 expected failure, in one process on a nearly idle machine (load 2):

| | as run | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` |
|---|---|---|
| before the check, 43 tests | 46.6 s | not measured |
| now, 48 tests | 33.5 s | 31.3 s |

One thread is no slower, and uses 32 seconds of processor time in place of 69. The twelve longest:

| Seconds as run | one thread | Test | What it buys |
|---|---|---|---|
| 2.7 | 2.7 | backend `test_switch_options` | the rule of the switch: four runs of 2 to 8 steps |
| 2.7 | 2.6 | `test_the_rate_near_a_minimizer` | three fits: the rate, and its control |
| 2.6 | 2.4 | `test_finds_a_low_rank_tensor` | four fits from far, one on each geometry |
| 2.4 | 2.3 | backend `test_one_step_is_the_dense_newton_step` | ten steps |
| 2.2 | 2.2 | `test_starts_where_a_singular_value_is_zero` | two fits |
| 2.0 | 1.9 | `test_one_step_is_the_dense_newton_step` | ten steps |
| 1.8 | 2.1 | backend `test_a_small_radius_grows` | one fit |
| 1.5 | 1.5 | backend `test_the_rate_near_a_minimizer_with_shared_factors` | two fits |
| 1.3 | 1.2 | `test_regularizer` | one fit |
| 1.2 | 1.2 | `test_switch` | one fit |
| 1.1 | 1.0 | `test_options` | |
| 0.9 | below 0.8 | backend `test_reference_of_the_stop` | |

`test_start_base_point` took 0.8 s on one thread and is not among the twelve of the other run.

## After the check

**Faults that no test saw.** Each of the six was planted in a copy of the library and both files run on it. All are seen now:

| Fault | Seen by | What changed |
|---|---|---|
| F1, the exact Hessian without `K_{grad f}` | both one-step tests | `gradient=3e-3` in place of `1e-4`, at the same tolerance. A retraction of first order is seen by them too |
| F2, no curvature term at two modes | both one-step tests | the dense model takes any number of modes, and a case of shape `(5, 6)` was added. One mode has a test of its own: one step is the least-squares solution |
| F3, the third mode of a group not tied | `test_singular_gauss_newton`; backend one-step | the group `('a', 'a', 'a')` takes the place of a case with a group of two, which other tests keep |
| F4, gradient descent compares without the regularizer | backend `TestGradientDescent.test_one_step` | the second loss is compared too |
| F5, `newton_accepted` counts refusals | backend `test_trust_region_keeps_or_descends` | both counts are compared with the rows |
| F6, the radius never grows | backend `test_a_small_radius_grows`, new | the claim is that a run from a radius a hundred times too short arrives, and not the rule of doubling |

Of the faults that one file alone missed, the backend now sees `tr_never_shrinks`, `tr_radius_unread`, `sgd_same_batch` and `retraction_first_order` (planted again) and has a test for a wide leg at either end.

**The marks.**

| Mark | Done |
|---|---|
| W1 | F1 |
| P1 | gone from `test_options`. `test_switch` asks for the rule: the switch comes after the first step that the exact model predicts better by the factor given |
| P2 | left in `test_switch`: it is what the instance has to show. In the backend the step of the switch is read from a run that never switches |
| P3 | the lengths of steps are checked in `test_a_small_radius_grows` |
| B4 | the lower bound is 0 |
| R1 | the assertion now states the decision: a manifold fit returns the Tucker width `min(n, N)`, a corewise fit keeps `n` |
| S | `test_options` is shorter. The others stay: each is one subject, and a line in red names the option |
| D2, D3 | the damping is in the backend only, and the switch in two tests with different claims |
| D1, D4, D5 | kept: each file is of another function, and the exhausted line search is of two methods |
| N | a docstring |
| B1, B2, B3, B5, B6, H1, H2 | nothing to change |

**Claims the reader missed.** Added: one and two modes, a group of three, a backend run from ranks that are not minimal, a reference that vanishes, the stop `'objective_floor'`, options that are refused,
the two counts, the second loss, a new draw for each step. Not added:

- `'trust_region_floor'`: it needs a model that is wrong at every radius, which a sound library does not have.
- `full_weight` and samples with two stack axes: they reach a fit only through its local model, and belong to that family. I have not seen its files, so whether they are there should be checked.
- Two groups at once in one fit: the grouped functions have it in their own families.

**Time.** Taken: the chunks and the tight stop in the runs from far; the repeated claims about the switch and the damping; the corewise half of the start that is not minimal, now one step; the Gauss-Newton control in the
backend's rate test. Not taken: making `test_regularizer` and `test_start_base_point` single steps. That a regularized fit ends at a critical point of the right objective, and that a fit
from an augmented start arrives, are claims that no other test has, and the two take 2 seconds. They stop earlier where that loses nothing.

**Fits that start at the zero tensor.** One: `test_starts_where_a_singular_value_is_zero`, on the shared manifold. It asserts what is found, the stop and what is returned, and nothing of the steps. The frame at the zero tensor
also sets the default reference of the stop. So the two rate tests and `test_switch` now give a reference of their own, `|A^T y|`. Where the default is still used, the tests ask only that it lies between 0 and `|A^T y|`, or read
it from the history.

**Added on request:** `TestTheNamesNeeded.test_two_imports`, a fit and the model at its result with the names of `t3toolbox` and `t3toolbox.uniform` alone.

## The guidance and the reference module

- The dense model of a fit is used by both files, and may be of use to the family of the local model. It stands in `test_fits.py`, and `test_backend_fits.py` imports it from
  there. A module of its own, `tests/_dense_fit.py`, would be the better place; the brief allowed three files.
- `random_t3` draws starts with small singular values in most draws. For a function of the representation that is as it should be. For a fit it makes the problem badly
  conditioned, and the guidance page could say that such a test chooses its start.
- `tools/planted_faults.py` finds no padding to fill in what an optimizer returns: the pair `(x, masks)` is inside another tuple. By reading, the tests take every result
  through its masks.
- The first version of this report said that numpy's SVD is fifty times slower with one thread. That was the load of the machine at the time: on an idle one it is not slower.
