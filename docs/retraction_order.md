# How accurate the retraction is

`MANIFOLD.retract(p, v)` is a retraction of second order, and redundant ranks do not change that. It means that

- the new point is `p + v` up to an error of size `‖v‖²`;
- the slope and the curvature of an objective along `t -> retract(p, t v)` are the Riemannian gradient and Hessian in the direction `v`. So an optimizer with
  the exact Hessian predicts the decrease of a step correctly, and a trust region can rely on the prediction.

It fails where a singular value is zero that the ranks leave room for, such as at the zero tensor or after padding with zeros to larger ranks: see
[Where it fails](#where-it-fails). The rest of the page is the proof.

**Claim.** Let `X` be a point, `T` its tangent space, and `Y(V)` the T3-SVD truncation of `X + V` to the ranks of the frame, for `V` in `T`. If every
unfolding of `X` has the largest rank that the ranks of the frame allow, then for small `V`

- `Y(V) - (X + V) = O(‖V‖²)`, and
- the part of it in `T` is `O(‖V‖³)`.

The second line is what makes a retraction one of second order: the curve `t -> Y(tV)` has no acceleration within the manifold, as a geodesic has none.

The ranks of the frame may be more than minimal. The condition is about the singular values of `X`: none is zero inside the *minimal* ranks.

## The argument

The T3-SVD is a sequence of truncated SVDs. Its cores are orthonormal on both sides of the one being factored, so each step truncates an unfolding of the
whole current tensor: a matrix with some of the modes as rows and the others as columns. Take one step. Let `A` be its unfolding, `r` the rank kept, and
`ρ ≤ r` the rank of the same unfolding of `X`. Suppose `A = X + V + O(‖V‖²)`, which is true at the first step, with no error at all.

1. **The step changes `A` by `O(‖V‖²)`.** The tensors with the rank pattern of `X` form a smooth manifold with tangent space `T` at `X`. So one of them is
   within `O(‖V‖²)` of `X + V`, and its unfolding has rank `ρ ≤ r`. The truncated SVD is the nearest matrix of rank at most `r`, so it is at least as near.
   The result is again `X + V + O(‖V‖²)`, which is what the next step supposes.
2. **What it drops, `E`, is nearly orthogonal to `T`.** `E` is orthogonal to the columns and to the rows of what is kept. The `ρ` nonzero singular values of
   `X` are bounded away from zero, so the kept spaces contain the column space and the row space of `X`, up to `O(‖V‖)`. An element of `T`, unfolded, is a
   sum of a matrix with columns in the column space of `X` and one with rows in its row space. So its inner product with `E` is at most
   `O(‖V‖) ‖E‖ = O(‖V‖³)` times its norm.
3. **Sum over the `2d - 1` steps.**

Nowhere is `r = ρ` used, so redundant ranks do no harm. The boundary legs are outer legs of the chain, never truncated, and count as modes.

## Where it fails

If a singular value of `X` is zero inside the minimal ranks, as at the zero tensor or after padding with zeros to larger ranks, then `T`, which is made from the
frame, contains directions whose columns and rows are both outside the spaces of `X`, and the truncation can drop them. The error then has the size of `V`. If
the singular value is small and not zero, the claim holds, but only for `V` smaller than it.

The part of the error in `T`, on tensors of shape `(5, 6, 7)`:

| `‖V‖` | minimal ranks | redundant ranks | a zero singular value inside the minimal ranks |
|---|---|---|---|
| 1e-1 | 1e-2 | 9e-3 | 3e-2 |
| 1e-2 | 1e-5 | 9e-5 | 3e-3 |
| 1e-3 | 1e-8 | 1e-7 | 3e-4 |

`tests/test_manifold.py::TestTheOrderOfTheRetraction` checks the three columns.

## The shared retraction

`shared(MANIFOLD, sharing).retract` truncates by the grouped T3-SVD: one basis for all modes of a group, which is not the nearest matrix for any one of them. The
claim holds for it too, with `T` the space of tied tangent vectors, if no singular value of the group's matricizations of `X`, taken side by side, is zero
inside the rank kept. It is also measured ([`curvature_internals.md`](contributor/curvature_internals.md#shared-factors)).

The bonds are truncated as before, and steps 1 and 2 hold for them, since a tied vector is a tangent vector. For a group, let `A_i` be the matricization of the
current tensor at mode `i` of the group, and `P` the projection onto the leading left singular vectors of the `A_i` side by side. Suppose
`A_i = X_i + V_i + O(‖V‖²)`.

1. **Each `(1 − P) A_i` is `O(‖V‖²)`.** The tied T3s with the rank pattern of `X` form a smooth manifold with tangent space `T`, so one of them is within
   `O(‖V‖²)` of `X + V`. Its matricizations at the modes of the group have their columns in one space of the rank kept, and of all projections of that rank
   `P` leaves the least of the `A_i` side by side.
2. **What is dropped is nearly orthogonal to `T`.** A tied tangent vector has the matricization `Dᵀ B_i + Ḋᵀ Y_i` at mode `i`, where `D` is the group's
   factor, `X_i = Dᵀ Y_i`, and `Ḋ` is the same for every mode of the group. The range of `Dᵀ` is that of `P` up to `O(‖V‖)`, so the first term has an inner
   product of `O(‖V‖³)` with `(1 − P) A_i`, times its norm. The second terms, summed over the group, give the inner product of `Ḋᵀ` with
   `(1 − P) Σ_i A_i Y_iᵀ`. As `Y_i = D A_i + O(‖V‖)`, this is `(1 − P) (Σ_i A_i A_iᵀ) Dᵀ` up to `O(‖V‖³)`. `P` projects onto leading eigenvectors of
   `Σ_i A_i A_iᵀ` and so commutes with it, which makes that `(1 − P) (Σ_i A_i A_iᵀ) (1 − P) Dᵀ`, of higher order. The cancellation is for the sum over the
   group and not for each mode: this is where the vector has to be tied.
3. **The modes are projected one after another**, and not all from the same tensor. The difference has `1 − P` at two modes. It is `O(‖V‖²)`, and a tangent
   vector has a part of only `O(‖V‖)` there, since each of its terms varies one core and keeps `Dᵀ` at the other mode.
