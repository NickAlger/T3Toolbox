# A check of the tests of the local model of a fit

37 faults were planted, before the tests were opened. The tests saw 30. The seven they did not see come down to five gaps in the inputs, one member of a geometry that is not
tested on the input where it does something, and one fault that only shows at an unusual frame. No wrong value of the library was found, also in the places no test looks.

On the unchanged tree both files pass (35 tests and 17), and they pass at three other sets of seeds.

The scripts and logs are in `check_scratch`, beside the tree: `plant.py` (the faults), `battery.py` and `probe2.py` (that each has an effect), `unseen.py`, `gaps.py`, `timing.py`,
`logs/`.

## 1. The faults

Each was first shown to change a result, or a refusal, on a valid input. "Frontend only" is a fault in frontend code, which the backend file does not run. In brackets: the tests
that failed, or how many.

| Fault | Where | Frontend file | Backend file |
|---|---|---|---|
| `K_{A'Mr} + K_{grad f}`: the tangential part with the wrong sign | `LocalModel._curvature_from` | seen (split form, derivative of the gradient, flat) | seen (curvature) |
| the curvature term twice | `_curvature_from` | seen (5 tests) | seen (2) |
| `J'Mr` itself taken for `grad f`: not gauged | `_local_model_phases` | seen (4) | seen (curvature) |
| shared: `grad f` gauged and not tied | `_local_model_phases` | seen (split form, derivative) | seen (curvature) |
| shared: the lift of a group's first mode in place of the tied lift, with its adjoint | `utv_corewise_lift`, `_transpose` | seen (split form, derivative) | seen (curvature) |
| `misfit_scale` left off the curvature term | `_curvature_from` | seen (4) | seen (2) |
| `misfit_scale` left off `J'MJp` in the exact product | `LocalModel.hvp` | seen (3) | seen (2) |
| `quadratic` leaves the curvature out for a stack `K` | `LocalModel.quadratic` | seen (2) | seen (2) |
| the tangential curvature of all of `C` is that of the first point | `_uniform_manifold_curvature_data` | seen (split form, derivative) | seen (curvature) |
| `curvature_damping` read as absolute, not relative to `\|X\|` | `ufv_lift_factors` | not seen | seen, by a margin of two (`test_damping`) |
| the coordinates' right bond masked with the bond mask of the point | `_masked_coordinates` | seen (most) | seen (most) |
| **the coordinates' up edge masked with the Tucker mask of the point, where the two are equally wide** | `_masked_coordinates` | **not seen** | **not seen** |
| a direction at a frame goes to the engine with its padding | `fit_variables` | not seen: the frontend masks it before | seen (5) |
| a stack `K` of core directions goes to the engine with its padding | `fit_variables` | not seen: the same | seen (4) |
| junk in the padding of probe data looked for in the first mode only | `_masked_data` | seen (4) | seen (objective) |
| the full weight once, in every quantity alike | `_metric` | seen (most) | seen (most) |
| the block weight once, in `gn_quadratic` alone | `Jp_norm_sq_step` | seen (4) | seen (2) |
| the full weight placed as if `K` stood inside `C` | `_with_K` | seen (5) | seen (5) |
| with jets, one of the nine terms of the second derivative dropped | `H_tilde_dot_step` | seen (5) | seen (3) |
| **with two jet variables, the top coefficient of the first left out of `J'`** | `w_tilde_step` | **not seen** | **not seen** |
| the regularizer left out of the exact Hessian | `LocalModel.hvp` | seen (3) | seen (2) |
| **`misfit_scale` on the regularizer too, in the objective** | `LocalModel.objective` | **not seen** | **not seen** |
| `misfit_scale` on the residual | `LocalModel.residual` | seen (residual) | seen (residual) |
| an ungauged vector is not gauged first | frontend `_vector` | seen (5) | frontend only |
| `evaluate` of an exact model uses the Gauss-Newton form | `evaluate` | seen (2) | frontend only |
| `evaluate` reads `K` as inside `C` | `evaluate` | seen (3) | frontend only |
| `evaluate` allows one axis of `K` | `evaluate` | seen (5) | frontend only |
| `gn_hessian` of an exact model is the exact one | `gn_hessian` | seen (3) | frontend only |
| the shared retraction truncates each mode for itself: not tied | `utv_retract` | seen (retract, split form, derivative) | seen (curvature) |
| the backend geometry does not hand the companion to the shared retraction | `UT3ManifoldGeometryOps.retract` | not run there | seen (curvature) |
| **the shared corewise retraction of the backend does not tie its result** | `UT3CorewiseGeometryOps.retract` | not run there | **not seen** |
| **the check that a vector is tied looks at the first of a stack** | `UT3SharedManifoldGeometry._require_tied_vector` | **not seen** | frontend only |
| an untied vector on `shared(COREWISE)` is accepted | frontend `_vector` | seen (untied) | frontend only |
| **the numbers of the frame are not compared for a stack of vectors** | `_require_tangent_at_frame` | **not seen** | frontend only |
| **a given `base_point=` passes if it is `x` in one element of the stack** | `check_given_base_point` | **not seen** | frontend only |
| `shared(COREWISE)` builds the model at the untied point it was given | `local_model` | seen (ties the point) | frontend only |
| one mode: the zero curvature form loses its stack `K` | `curvature_quadratic` | seen (flat) | seen (one mode) |

### The seven that no test saw

**1. The scale and the ridge together.** `f = gamma misfit + rho`: the ridge is not scaled. No fit of either table has both `scale` and `ridge`.

    fitting.local_model(ut3.MANIFOLD, batch, (x, masks), regularizer=IdentityRegularizer(3.0), misfit_scale=2.5).objective_value
    # the copy: 139.998; right, by the dense tensor: 80.025

**2. Two jet variables.** Every `order` in the tests is `()`, `(1,)` or `(2,)`. An `ApplyBatch((1, 1), ...)`, a random `p`:

    <p, H p>      # the copy: 1047.26; right, |A P|^2 by hand: 4277.12

One edit sees both: `order=(2, 1), ridge=3.0` in the manifold fit `'applies, jets'`, and `ridge=2.0` in the corewise fit `'probes'`. No case is added. It was tried: the good library
passes, and the two copies fail in 5 and 10 tests. One line has to follow: the backend's `test_plan` builds that fit again and leaves its regularizer out.

**3. A stack of vectors, one of them not tied.** `test_untied` gives one vector, `K = ()`. With `K = (3,)`, the first tied and the others not:

    model.gn_quadratic(v)      # the copy: [25.19, 11.56, 13.84]; right: a ValueError

`test_shared_retract_project_transport.py` sees this fault, for the geometry's own retraction. The model's call has no such test.

**4. A stack of vectors at another frame.** `test_manifold` of the refusals takes the fit `'entries'`, `K = ()`. With `K = (3,)` and one real number of `L` changed:

    model.gn_quadratic(v)      # the copy: [1.29, 2.45, 3.58]; right: a ValueError

**5. A base point that is right for one point of the stack.** `test_base_point_of_another_tensor` has `C = ()`. With `C = (2,)` and a base point of `x` whose second element is doubled:

    fitting.local_model(ut3.MANIFOLD, batch, (x, masks), base_point=wrong)      # the copy: a model, f = [17.8, 16.5]; right: a ValueError

For 3 to 5 the guidance page asks for each element of a stack in turn. Giving the stack to the cases that are there is enough, with the wrong element not the first.

**6. The shared corewise retraction of the backend.** Its signature says the return is tied, whatever vector of the core space comes in. `test_corewise_retract` gives it tied vectors
only, where tying does nothing. With an untied one the two factors of the group differ by up to 3.2 in the copy, and by 0 in the library. `test_backend_corewise_geometry.py` and
`test_backend_shared_tied.py` do not see it either. The model's own signature asks for a tied vector, so this belongs to the geometry more than to the model.

**7. The up mask.** It shows at a given frame whose up edge is as wide as its down edge and has its real slots elsewhere: `|J v|^2` is 1595.0 in the copy and 1949.7 by the dense tensor.
`with_other_slots` makes the down edge one wider, always. This is my fault's doing: it holds back where the widths differ. Without that condition 71 checks of the frontend file and 44 of
the backend file fail. Nothing needs to be done.

## 2. The reading

Frontend (`F`, 35 tests) and backend (`B`, 17). `X`, `P`, `Q` are the dense tensors of the point and of two random vectors, `N` the part of `grad f(X)` normal to the tangent space `T`.
The marks are explained below the table.

| Test | Its claim in one line | Marks |
|---|---|---|
| F `test_inputs` | the frame has fewer real slots than the point; the group has rank 4 where one mode fills 2 | |
| F `test_base_point_and_frame` | the frame is orthonormal; `D, (Hc[0], R[1:])` and `D, (L[:-1], Hc[d-1])` are both `X` | several |
| F `test_corewise_base_point` | `base_point` is `x`; no `frame` | |
| F `test_shared_ties_the_point` | `f` is that of the mean of the factors | |
| F `test_is_exact` | `True`, `False`; the default is `False` | |
| F `test_objective_value` | `f(X)`, with the ridge of the cores on the corewise geometry | input |
| F `test_residual` | `A X - y` | |
| F `TestJacobian`, manifold and corewise (2) | `A P` | |
| F `TestGradient.test_manifold` | `<g, p> = [f(X+P) - f(X-P)]/2` | input |
| F `TestGradient.test_corewise` | `<g, p>` is the coefficient of `t` in `f(x + t p)` | |
| F `test_evaluate` | `m(p) = f(X + P)` | |
| F `test_gn_quadratic` | `m(p) + m(-p) - 2 m(0)` | |
| F `test_gn_hessian` | `<q, H p> = m(p+q) - m(p) - m(q) + m(0)` | |
| F `test_split_form` | `<p, C p> = <N, R(tp) + R(-tp) - 2X>/t^2` | |
| F `test_error_of_the_split_form` | the error of that falls by 4 when `t` is halved | could fail |
| F `test_derivative_of_the_gradient` | `H p = P_T [G(R(tp)) - G(R(-tp))]/2t` | |
| F `test_symmetric` | `<q, H p> = <p, H q>`, and for the curvature part | |
| F `test_the_parts_add_up` | five sums | several |
| F `test_flat` | `T` is everything: the curvature term is 0 | |
| F `test_a_singular_value_of_zero` | with a zero slot: `<p, H_GN p>` as before; the exact `H` is symmetric | several |
| F `test_quadratic_and_evaluate` | `<p, H p>/2` is the coefficient of `t^2`; the curvature part is the rest; `evaluate` is the first three terms | several, no docstring |
| F `test_hessian` (corewise) | `<q, H p>` by polarization of the coefficient of `t^2` | |
| F `test_error_is_of_second_order` | the default damping changes nothing; damping `e` errs by `O(e^2)`; Gauss-Newton is not damped | several, input |
| F `test_one_for_each_point` | a damping for each point is each point's | no docstring |
| F `TestRetract.test_manifold` | `R(tp) - X - tP = O(t^2)`, within the ranks, tied | |
| F `TestRetract.test_corewise` | `x + p` | |
| F `TestPlan.test_same_model` | another plan, the same `m(p)` and `H p` | could fail |
| F `test_other_padding` | a frame with other padding is the same frame | |
| F `test_misfits_from_shapes` | 24 misfits, each refused in both modes | |
| F `test_base_point_of_another_tensor` | four wrong base points, refused in safe mode | input |
| F refusals: `test_manifold`, `test_corewise` | a vector elsewhere, in all nine methods | input (the first) |
| F `test_untied` | an untied vector is refused in safe mode | input |
| F, B `test_curvature_of_a_gauss_newton_model` (2) | refused | |
| B `test_objective` | `misfit`, `regularization`, and their sum | input, twice |
| B `test_residual_and_jacobian` | `A X - y`, `A P` | twice |
| B `test_gradient` | as F | twice |
| B `test_riesz_on_the_manifold` | `P_T grad f(X)`, gauged | |
| B `test_riesz_on_the_corewise_geometry` | the mean over each group | |
| B `test_gn_quadratic`, `test_hvp` (2) | as F | twice |
| B `test_curvature_on_the_manifold` | the split form, for the form and the covector; two sums | several, twice |
| B `test_symmetric` | as F | twice |
| B `test_corewise` | four numbers from the coefficient of `t^2` | several, twice |
| B `test_one_mode` | the curvature term is 0, of the right shape | |
| B `test_damping` | no damping and the default agree; a tenth differs | |
| B `test_own_frame` | without `base_point=`, `riesz(g) = P_T grad f(X)` | |
| B `test_plan` | another plan, the same `<p, H p>` | twice |
| B `test_corewise_retract` | `x + p` | input |
| B `test_structure` | 12 misfits refused | |

### The marks

**Several claims (7).** `test_the_parts_add_up` is the only one that costs its reader something: red, it can mean `quadratic`, `hessian`, `evaluate` or either part. `evaluate` of an exact
model would stand better alone, since nothing else tests it on the manifold.

**A correct implementation could fail (2), both mild.** `test_error_of_the_split_form` also has an upper bound, 4.5: a retraction whose own error is smaller, so that the next power of `t` leads,
would fail it. The lower bound is the claim. `TestPlan` reads `model.backend.plan`, where the frontend happens to keep it; that the numbers agree is the claim. The two-sided bound in
`TestRetract.test_manifold` is sound: the normal part of `R(tp) - X - tP` is that of the manifold, `t^2 II(P, P)/2`, for every retraction.

**An input that cannot show the mistake (8 tests).** Those behind the unseen faults: no fit with a scale and a ridge (`test_objective_value`, `test_objective`), none with two jet variables
(`TestGradient.test_manifold`, and the tests of `H` with it), the refusals without a stack (three tests), the tied vector in `test_corewise_retract`. And `TestCurvatureDamping`: its docstring states the damping as
`e |X|`, and `O(e^2)` holds with or without the `|X|`. The curvature term at `x` and `y`, both times 100 with the same `e`, is the claim: -9.2644 at both in the library.

**What the tests prove for themselves: all of it holds.**

- *The split form.* `d^2/dt^2 f(R(tp)) = <A P, M A P> + <grad f, R''>`. The Riemannian Hessian leaves out the tangent part of `R''`, and the normal part is `II(P, P)` for every curve with velocity `P`.
- *At the point whose ranks are not minimal*, the span of the derivatives is still a tangent space: bond 1 of ranks `(3,1,2)`, `(1,3,2,1)` never needs more than 2, so every tensor of these ranks near `X`
  lies on the manifold of the lower ones.
- *`taylor`.* `f(x + tp)` has degree `4d` in `t`, and the `4d + 1` roots of unity give its coefficients exactly.
- *`tensor_of_covector`.* `g(p)` is the dot with gauged coordinates, and at an orthonormal frame that is the inner product of the tensors.
- *The damping.* `s/(s^2 + e^2) = 1/s - e^2/s^3 + ...`.
- *Not quite as said:* the backend's `test_symmetric` says that symmetry and the form determine `H`. They do when the form is known at `p`, `q` and `p + q`, and here it is known at `p`. The frontend's
  derivative of the gradient gives all of `H p`, so nothing is missing between the two files.

**Helpers I had to study (4).** `sampling_matrices` with `LeastSquares` (58 lines, the definition of the objective), `with_other_slots` (24), `random_tangent` (18, the tied case),
`fit` (36). The first is the mathematics and worth it. `with_other_slots` is the hardest to follow, and earns it: the fault in the right bond's mask is seen only at the frames it makes.

**Claims made twice (9 tests of the backend file).** These repeat the frontend's claim at the same fits, seeds and vectors. The guidance page wants both layers tested, so this is a note on time, below.

**Claims expected and not found.** The five gaps above. Beside them, tried by adding cases to the tables (`gaps.py`), and right in the library: two and four modes, a stack `C` with two axes, a group of
three modes, a group whose modes are not neighbours, `(0, 1, 0)`. Of these the last seems worth a case: every group in the tests is modes 0 and 1. The backend's `riesz` takes a stack `K` and is given none.

### The claims agreed with the maintainer

| Claim | Made? | Could its inputs show a mistake? |
|---|---|---|
| Gauss-Newton as an exact identity on the tangent plane | yes, all three forms, both files | yes: random `p` and `q`, eight fits |
| the full Hessian, split form | yes, both files, with symmetry | yes: at its largest in each fit the curvature term is 9 % to 240 % of the Gauss-Newton one, and the residual is as large as the data or larger |
| the full Hessian, derivative of the gradient field | yes, frontend; one vector at each point | yes |
| the corewise geometry as a polynomial in the cores | yes, both files; exact, no step size | yes, also with a ridge, jets, a stack |
| shared factors at a rank one mode cannot fill | yes, and `test_inputs` holds the input to it | yes: the lift of one mode in place of the tied one fails there |

### The helpers that the backend file takes from the frontend file

They do not hide a fault of the library: the expected values come from them and the actual ones do not, so a wrong helper turns tests red. What the two files share is their blind spots. The fits, the seeds
and the vectors are the same, so what one file's inputs cannot show, the other's cannot either: that is why faults 1 and 2 are missed twice. `tensor_of_covector` drops what a covector says in
gauge directions, in both files; that is by the library's convention.

One thing is against the guidance page: the backend's `model` gets its base point from a frontend model, `it.model('gauss_newton').base_point`. So a fault in the frontend's build turns the backend file red.

### Length

| File | Helpers | Test classes | All |
|---|---|---|---|
| `test_local_model.py` | 280 lines, 29 helpers | 429, 35 tests | 890 |
| `test_backend_local_model.py` | 50 lines, 8 helpers, and 18 from the other file | 195, 17 tests | 301 |

## 3. Time

Measured while other work was running on the machine. The second column has numpy's linear algebra held to one thread (`OPENBLAS_NUM_THREADS=1`).

| | as it is | one thread |
|---|---|---|
| building the 14 fits, once | 3.1 s | 1.2 s |
| the frontend tests | 18.0 s | 9.6 s |
| the backend tests | 6.6 s | 4.1 s |
| `test_derivative_of_the_gradient`, the slowest | 4.9 s | 0.8 s |

**Half of the time is threads waiting for each other.** One singular value decomposition of a 144 x 60 matrix takes 97 ms as it is and 1.8 ms on one thread. That is on a busy machine, which is also
what several pytest workers make of it; on an idle one it was not measured. Neither `tests/conftest.py` nor `tools/run_gate.sh` sets the number of threads. This reaches past these two files and may be worth
a look in the unit on the time of the suite.

With one thread no test is slow for what it claims, and the largest takes 1.1 s. What could go without losing a claim:

- the backend's `test_plan` (0.2 s), and one of the three plans in the frontend's (0.75 s);
- the fit `'groups of one'` on both geometries: no fault was seen by it alone. It guards one path, a sharing that ties nothing;
- in the backend's `test_symmetric` and `test_corewise`, the fits beyond one of each kind: the frontend holds the same claims through the same code.
