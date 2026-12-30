# Verifying a fixed-rank T3-SVD: error *and* rank checks

For someone writing or changing a test of a truncation (`t3svd`, `t3svd_dense`, or a variant such
as the shared T3-SVD), or reading the bound a docstring cites. A T3-SVD truncates a tensor `X` to a
T3 `X̃`, with the ranks chosen from `rtol`/`atol` and/or hard caps. The tests check it with two
bounds: a generalization of Oseledets' error bound, and a rank bound proved by a projection
argument. Which ranks each bound is evaluated at is the subtle part: getting it wrong gives a test
that fails rarely, on particular inputs.

## Why two checks

A correct truncation is both **accurate** (`X̃` is within the requested tolerance of `X`) and
**parsimonious** (it uses no more rank than that tolerance needs). Neither check alone catches a
wrong routine: returning `X` unchanged (maximal ranks) passes any accuracy check, and returning `0`
passes any rank check. The two are linked through the ranks, and if the accuracy bound is evaluated
at the wrong ranks, a faulty routine can borrow slack from one check to pass the other (last
section).

## Notation

Work per stacked slice (batch axes drop out). `X ∈ ℝ^{N₁×···×N_d}`; `‖·‖` is the Frobenius norm.

- **TT unfoldings** `X⁽ᵏ⁾`, `k = 1..d−1`: reshape `X` to `(N₁···N_k) × (N_{k+1}···N_d)`; its singular
  values `σ⁽ᵏ⁾` govern the TT rank `r_k`.
- **Tucker matricizations** `X_[i]`, `i = 1..d`: mode-`i` matricization `N_i × ∏_{j≠i} N_j`; its
  singular values `σ_[i]` govern the Tucker rank `n_i`.
- `X̃`: the routine's output, with **chosen** ranks `r̂_k` (TT) and `n̂_i` (Tucker).
- Threshold `τ`: the truncation threshold, defined in §2.

## 1. Accuracy check (Oseledets bound, generalized to T3)

Oseledets (2011), *Tensor-Train Decomposition*, SIAM J. Sci. Comput. 33(5):2295–2317, **Theorem 2.2**:
the TT-SVD approximation satisfies `‖X − X̃‖² ≤ Σ_{k=1}^{d−1} εₖ²`, where `εₖ` is the Frobenius norm of
the singular values discarded when truncating the `k`-th unfolding. A T3 truncates the Tucker factors
*and* the TT core; both are orthogonal projections (in complementary directions), so by Pythagoras the
errors add in quadrature, giving the generalized bound

```
            ┌  d−1                          d                          ┐
‖X − X̃‖² ≤ │  Σ   ‖ σ⁽ᵏ⁾_{> r̂_k} ‖²   +    Σ   ‖ σ_[i]_{> n̂_i} ‖²   │
            └ k=1   (TT unfoldings)        i=1   (Tucker matricizations)┘
```

**The discarded tails are taken beyond the ranks the routine *actually returned* (`r̂_k`, `n̂_i`),
evaluated on the *original* `X`'s singular values.** This is a valid upper bound on the true error:
each sequential truncation discards a tail of a *projected* unfolding, whose singular values are `≤`
those of `X` (Lemma below), so the discarded mass is `≤ ‖σ⁽ᵏ⁾_{> r̂_k}‖`. With hard caps alone (no
`rtol` or `atol`), the tails beyond the *caps* bound the error too, since a step then discards only
what lies beyond its cap. That bound is the smaller one where a returned rank is below its cap.

> **Algorithm 1 — accuracy check.**
> ```
> input: X (reference), X̃ (result), tol_num (numerical slack)
> E² ← 0
> for k in 1..d−1:                       # TT unfoldings
>     σ ← svals(unfold_k(X));  E² += Σ_{j > r̂_k} σ_j²
> for i in 1..d:                         # Tucker matricizations
>     σ ← svals(matricize_i(X));  E² += Σ_{j > n̂_i} σ_j²
> assert ‖X − X̃‖ ≤ sqrt(E²) + tol_num · ‖X‖
> ```

## 2. Rank check (the projection argument)

Because Algorithm 1 evaluates the bound at the chosen ranks, a routine that returns huge ranks has
vanishing tails and passes accuracy trivially. Parsimony is enforced by bounding the chosen ranks
*above* by the optimal ranks of the original tensor:

> **Claim.** `r̂_k ≤ ρ_k := #{ j : ‖σ⁽ᵏ⁾_{j:}‖ ≥ τ }` with `τ = max(rtol·‖X̃‖, atol)`, and likewise
> `n̂_i ≤ #{ j : ‖σ_[i]_{j:}‖ ≥ τ }`, where `‖σ_{j:}‖ = (Σ_{l ≥ j} σ_l²)^{1/2}` is the tail norm from `j`
> on (the rule `linalg.truncated_svd` uses). The routine uses no more rank than truncating the
> *original* unfolding at threshold `τ` would.

**Lemma (singular values contract under projection).** For orthogonal projections `P, Q` (so
`‖P‖₂, ‖Q‖₂ ≤ 1`) and any matrix `A`, `σ_j(P A Q) ≤ ‖P‖₂ · σ_j(A) · ‖Q‖₂ ≤ σ_j(A)` for every `j`.
Since each `σ_l` contracts, so does each tail norm: `‖σ_{j:}(P A Q)‖ ≤ ‖σ_{j:}(A)‖`.

**Proof of the claim.** The sequential T3-SVD processes the modes in turn. Just before truncating mode
`k` it holds a reduced tensor `C_k` obtained from `X` by the earlier truncations, each of which is an
orthogonal projection onto retained dominant singular subspaces. Hence the `k`-th unfolding is
`unfold_k(C_k) = P · unfold_k(X) · Q` for orthogonal projections `P, Q`, and by the Lemma

```
        ‖σ_{j:}( unfold_k(C_k) )‖  ≤  ‖σ⁽ᵏ⁾_{j:}‖        for all j.            (∗)
```

The routine chooses `r̂_k = #{ j : ‖σ_{j:}(unfold_k(C_k))‖ ≥ τ_k }`, where `τ_k` is its per-step threshold.
Orthogonal projection does not increase the Frobenius norm, so the running norm is monotone
non-increasing, `‖X̃‖ ≤ ‖C_k‖`; hence for relative truncation `τ_k ≥ rtol·‖C_k‖ ≥ rtol·‖X̃‖`, and
`τ_k ≥ atol` for the absolute part — so `τ_k ≥ τ := max(rtol·‖X̃‖, atol)`. Combining with `(∗)`,

```
r̂_k = #{ ‖σ_{j:}(unfold_k(C_k))‖ ≥ τ_k }  ≤  #{ ‖σ_{j:}(unfold_k(C_k))‖ ≥ τ }  ≤  #{ ‖σ⁽ᵏ⁾_{j:}‖ ≥ τ } = ρ_k.   ∎
```

The Tucker matricization truncations are likewise orthogonal projections onto dominant mode subspaces,
so the same bound holds for `n̂_i`. (Floor `ρ` at 1, the minimal core rank, and intersect with any
user max-rank cap; both preserve the inequality.)

> **Algorithm 2 — rank check.**
> ```
> input: X, X̃, rtol, atol  (and optional max-rank caps)
> τ ← max(rtol · ‖X̃‖, atol)
> for k in 1..d−1:
>     σ ← svals(unfold_k(X));     ρ ← max(1, #{ j : ‖σ_{j:}‖ ≥ τ });   ρ ← min(ρ, cap_k)   # if a cap was given
>     assert r̂_k ≤ ρ
> for i in 1..d:
>     σ ← svals(matricize_i(X));  ρ ← max(1, #{ j : ‖σ_{j:}‖ ≥ τ });   ρ ← min(ρ, cap_i)
>     assert n̂_i ≤ ρ
> ```

## Keep the two checks decoupled

- The **accuracy** bound (Algorithm 1) uses the **chosen** ranks `r̂`: only that gives a true upper
  bound on `‖X − X̃‖` (or, with caps alone, the caps).
- The **rank** bound (Algorithm 2) uses the **optimal** ranks `ρ`: the projection argument certifies
  `r̂ ≤ ρ`.

Evaluating the accuracy bound at `ρ` instead, to do both in one pass, is tempting and wrong. Where
the sequential truncation's `r̂_k` differs from `ρ_k` (a singular value sitting near `τ`), the bound
at `ρ_k` can be smaller than the true error, and accuracy fails spuriously on a small fraction of
inputs. Kept apart (error at `r̂`, rank at `ρ`), the test is both correct and a real guard against
inflated ranks.

For the shared (grouped) T3-SVD the accuracy bound is a sum, `error ≤ g + b`, of the group tails
and the bond tails (`docs/sharing.md`, 'The error is bounded by a sum'). The rank bound carries over
to each group's concatenated matricization `[X_(i_1) | ... | X_(i_k)]`, with the relative threshold
scaled by `sqrt(k)`; the statement and proof sketch are in the docstring of `_t3svd_shared`
(`backend/algebra/t3_svd.py`).

The implementation: `tests/test_tucker_tensor_train.py`, `test_t3svd` and `test_t3svd_dense`.
