# `fitting.local_model` at a uniform point: the new tests

`tests/uniform/test_local_model.py` (frontend, 37 tests) and `tests/uniform/test_backend_local_model.py` (backend, 18 tests). They were revised once after a check by a
reader: see "After the check". The signature check (`T3TOOLBOX_TYPE_TEST_MODE`) has no finding that is not on the list. Both files pass at six sets of seeds.

**No wrong value was found.** The Gauss-Newton model is the least-squares function at `X + P` to rounding. The exact Hessian agrees with both difference
quotients (to the 1e-4 that the tests allow at `t = 1e-3`; the error falls by four when `t` is halved), on all three kinds of data, with jets, weights, a ridge, stacks, surplus
ranks, and shared factors at the ranks `(4, 4, 2)`.

## Findings

**A. A docstring that is no longer true.** Backend `local_model` says "a regularizer on a stacked point raises". It does not, and should not:
`docs/fitting_and_optimization.md` says that a regularizer keeps the stack, and the fit `'a stack of points'` (stack `(2,)`, ridge 2) is right in both files.

**B. Something stricter than what is computed; no change proposed.** With `base_point=`, the frontend refuses a frame whose `L[d-1]` or `R[0]` is not
orthonormal, though nothing in the model reads those two cores. The signature asks for an orthonormal frame, which includes them, so this is as stated. The backend tests
overwrite both cores with sevens, and all numbers are right. The frontend tests change their sign.

## What stands only in the tests

- **`<q, H_GN p> = m(p+q) - m(p) - m(q) + m(0)`**, `m(p) = f(X + P)`: polarization of an exact quadratic. It tests the product away from the diagonal with no
  second formula for `H`.
- **The corewise objective by its Taylor coefficients.** `f(x + t p)` is a polynomial in `t` of degree at most `4d`: each of the `2d` cores is linear in `t`, and `f` is
  quadratic. Its values at the `4d + 1` roots of unity give every coefficient, by a discrete Fourier transform. So the corewise gradient and exact Hessian are compared to
  rounding, and the central differences of the brief are not needed there.
- **The tangent space from the cores.** It is the span of the derivatives of the dense tensor in the cores of the T3, not of the frame. At surplus ranks this is still
  the tangent space of the manifold of minimal ranks: each derivative has, at every edge, its columns in the column space of `X` or its rows in the row space.
  The tests confirm it, since the Hessian there agrees.
- **The damping.** The lift uses `s / (s^2 + e^2)` for `1/s`, which is `1/s (1 - e^2/s^2 + ...)`. So the error of the curvature term is `O(e^2)`, for `e` well below the
  smallest singular value. The test asks for a ratio between 3.5 and 4.5 when `e` is halved.

## How the inputs were chosen

- The points are drawn until every nonzero singular value, at every edge, is at least a tenth of the largest. Without this the tests failed at some seeds: the curvature
  of the manifold grows like the reciprocal of the smallest singular value, and `t = 1e-3` was then not in the regime of the difference quotient.
- The data are large, 10 to 300 times a standard normal, so that the residual is. The test of the split form asserts that the curvature term is at least a twentieth of the
  Gauss-Newton one.
- The derivative of the gradient field is taken for one vector at each point, not for the whole stack `K`: each needs two more tangent spaces. The split form, with symmetry,
  covers every place.
- The backend file imports the dense definitions and the fits from the frontend file. The alternative was 300 lines twice.

## Rows of the checklist left out

| Rows | Why |
|---|---|
| everything about `jax.jit`, compilation counts, pytrees, devices (`test_dispatch`, `test_jit`, `TestAFit`, `TestTheFrontendBatch::test_pytree`, ...) | numbers are tested in numpy; jax has its own table |
| `newton_cg`, `gradient_descent`, restarts, the CG solver (`TestNewtonSystem::test_the_solver...`, `TestUniformExactNewton`, ...), a stack refused in a fit | the optimizers, the other family |
| `sigma_min`, `eps`, the default clip of the lift, `aux=None`, the curvature data by parts (`TestUniformLiftFactors`, `TestUniformSharedTiedLift`, `TestUniformGeometryExactMembers`) | members of the geometry and of the lift, not of the model. A wrong lift shows here in the exact Hessian; a wrong `sigma_min` or a default clip at padded sizes would **not** show. They still need a home |
| counts of calls (`TestWhatAModelHolds`, the companion computed once) | how, and not what. That `Plan(hold=())` and chunks leave the numbers is tested |
| equal bits, agreement with the ragged layer or the older classes | the guidance |
| entries with derivatives | they are an `ApplyBatch` at one-hot jets; `apply` and `probe` have jets here |
| that the squashed form of a wide start is accepted | `test_squash_tails.py` says what it is, and a point with legs of size 1 is every input here |
| a negative damping on a shared geometry | the unshared and the corewise refusals are here; the check is in the one method that both manifold geometries inherit |

The other rows are held.

## The fault script

| Change to `local_model` | Frontend | Backend |
|---|---|---|
| `ignore:` `regularizer`, `hessian`, `curvature_damping`, `base_point`, `misfit_scale` | red | red |
| `ignore:plan` | red | red |
| `nudge` | green | green |
| `junk` | nothing to change | nothing to change |

The methods have no defaults and no masks, so only `nudge` and `junk` apply to them. Both are green for the nine methods of the frontend that take a vector and for eight of the
backend (`jacobian`, `gn_quadratic`, `hvp`, `quadratic`, `curvature_hvp`, `curvature_quadratic`, `riesz`, `retract`).

I also planted nine faults by hand, inside the process and not in the library. Both files see each of them: the shared lift made mode by mode; the curvature without the term of
`grad f`; the curvature without the misfit scale; the ridge left out of the Hessian; either weight ignored; the frame, the directions or the probe data not masked.

## Timings

On a machine that others were using (load about 6 on four cores), in seconds. "One thread" is with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.

| | as run | one thread |
|---|---|---|
| **both files, one process** | **28.1** | **22.7** |
| the frontend file alone | 23.2 | 18.0 |
| the backend file alone | 9.9 | 8.4 |
| frontend `test_derivative_of_the_gradient` | 3.5 | 0.9 |
| frontend `test_base_point_and_frame`, which pays for building the fits | 2.8 | 0.8 |
| frontend `test_the_parts_add_up` | 1.6 | 1.8 |
| backend `test_curvature_on_the_manifold` | 1.5 | 1.6 |
| frontend `TestPlan::test_same_model` | 1.3 | 1.3 |
| frontend `test_symmetric` | 1.3 | 1.3 |
| backend `test_corewise` | 1.1 | 1.1 |
| frontend `TestGaussNewton::test_gn_hessian` | 1.1 | 1.0 |

Every other test takes 0.8 s or less. At a load above 10 the two files took 33 to 50 s.

## The guidance and the reference module

- `random_t3` has no way to ask for a mild conditioning, which any test with a difference quotient needs. Here it is a loop in `random_point`; if the optimizers' tests
  need the same, it could go in the module.
- `subTest` inside a generator does not catch a failure in the loop that consumes it: the first failure ends the test and is reported under a wrong label. The files here
  use a small decorator, `for_each`. A line on the guidance page would save the next writer the detour.

## After the check

`local_model_check.md` planted 37 faults, of which the first tests saw 30. I ran the revised files on the reader's own faulty copies: 36 are now seen by at least one file. The
one left is the up mask, below. The fault script was run again on `local_model` and on the methods of both layers: the table above is that of the revised files.

| Changed | For |
|---|---|
| the manifold fit `'applies, jets'` has `order=(2, 1)` and a ridge; the corewise fit `'probes'` a ridge beside its scale | faults 1 and 2: the ridge is not scaled, two jet variables |
| `test_untied`: the untied vector is the last of a stack of tied ones | fault 3 |
| the refusals of a vector elsewhere use the fit with stacks `C` and `K`, and the number changed is in the frame of the second point | fault 4 |
| `test_base_point_of_another_tensor` has two points, of which only the second is wrong; the same for "not orthonormal", "not consistent" and "not tied" | fault 5 |
| backend `TestSharedCorewiseRetraction`: the geometry's own `retract` ties the result for an untied vector | fault 6. It belongs to the geometry, but its own file does not have it |
| `test_is_relative_to_the_point`: point and data 100 times as large, the same damping, the same curvature term | the damping is relative to the size of the point |
| the fit `'shared, a stack'` shares modes 0 and 2 | every group was modes 0 and 1 |
| backend `test_riesz_on_the_manifold` also maps a stack `K` of covectors | `riesz` had none |
| `evaluate` of an exact model has a test of its own | `test_the_parts_add_up` claimed too much |
| `test_error_of_the_split_form` keeps only the lower bound of the ratio | a better retraction could have failed it |
| the frontend's `TestPlan` reads the numbers, and that `Plan(hold=())` holds nothing, not `model.backend.plan`; `sites_at_once` left out | where the frontend keeps the plan is not the claim |
| the base point of a fit comes from `ut3`'s geometry and not from a frontend model | the backend's tests stood on the frontend's `local_model` |
| backend `test_symmetric`: three fits in place of eight, and a docstring that claims only the symmetry | time; and it said that this determines `H`, which needs the form at more vectors than `p` |
| docstrings for the two tests that had none | |

Not taken:

- **The up mask** (fault 7). It shows only where the up and the down edge are equally wide, a condition of the fault itself; without it the same mistake fails many tests. The reader says that nothing is needed.
- **Dropping `'groups of one'`.** It guards a sharing that ties nothing, with a regularizer, which was once a `TypeError` (finding 116).
- **Dropping the backend's `test_plan`.** It is the only backend test that gives a plan: without it, ignoring the argument is not noticed. It takes a fraction of a second.
- **Fewer fits in the backend's `test_corewise`.** About a second. Its cases differ in kind, jets, sharing and stacks, and the page wants the backend tested by itself.
- **Splitting the other tests with several claims.** Each compares parts of one identity, and the reader found that only `test_the_parts_add_up` costs its reader something.
- **Cases with two or four modes, a stack `C` with two axes, a group of three.** The reader tried them and found them right. The families of the sampling functions and of the shared tangent space have them.
- **Shorter helpers.** `with_other_slots` stays, for the fault in the right bond's mask that only its frames show.

**The two decisions made since.** No test builds a model at the zero tensor, so none relies on the frame it gets there. `test_a_singular_value_of_zero` has a point with one zero slot
on a bond and one in a Tucker factor, whose tensor is not zero. No test asserts a stored Tucker width: ranks are read from the masks.
