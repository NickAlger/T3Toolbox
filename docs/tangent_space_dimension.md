# The dimension of a frame's tangent space

The tangents at a frame `F = (D, U, L, R)` are the tensors of all coordinates `(V, H)`
([the frame-coordinates representation](frame_variations.md)), with both boundary legs open:

```
T(V, H)  =  sum over i of   L0 ... L(i-1) -- (Hi) -- R(i+1) ... R(d-1)
                            |        |        |        |          |
                            D0     D(i-1)     Di     D(i+1)     D(d-1)

          + sum over i of   L0 ... L(i-1) --- Ui --- R(i+1) ... R(d-1)
                            |        |        |        |          |
                            D0     D(i-1)    (Vi)    D(i+1)     D(d-1)
```

They form a linear space of tensors, written `T(F)` here. This note proves a count of its dimension from the four
families of ranks of the frame.

**Claim.** If every core of the frame has full rank, as the cores of an orthonormal frame have, then

```
dim T(F)  =    sum_i nU_i N_i   +  sum_i rL_i nD_i rR_(i+1)          the coordinates
             - sum_i nU_i nD_i  -  sum_(k=1..d-1) rL_k rR_k          the gauge directions
```

Full rank means: the rows of `D_i` are independent; the `nU_i` slices `U_i[:, c, :]` are independent; `L_i`, as a
matrix of shape `(rL_i nD_i) x rL_(i+1)`, has independent columns; `R_i`, as a matrix of shape
`rR_i x (nD_i rR_(i+1))`, has independent rows. The cores `R_0` and `L_(d-1)` enter no tangent's tensor (they pass
on what [a neighbouring piece of a longer chain](boundary_legs.md#the-t3-of-a-tangent) sends), so nothing is asked of
them and their outer ranks do not enter.

In the library, `T3Frame.tangent_space_dimension` returns this count, at the ranks of `T3Frame.orthonormal_ranks` (the
largest within the frame's for which every core can have full rank), and `T3Frame.has_tangent_space_ranks` checks whether
it is the dimension of the manifold of T3s with the frame's `minimal_ranks`; on the uniform layer the functions are
`tangent_space_dimension`, `frame_orthonormal_ranks` and `frame_has_tangent_space_ranks`.

## The left and right bases

Write `X_<k` for the space of tensors on the left leg and the modes `0, ..., k-1`, and `X_>=k` for those on the modes
`k, ..., d-1` and the right leg. The left part of a term is a column of

```
Lambda_k  =  L0 ... L(k-1)         rL_k columns in X_<k           Lambda_0 = I
             |        |
             D0     D(k-1)
```

and the right part is a column of `P_k`, built the same way from `R_k, ..., R_(d-1)`: `rR_k` columns in `X_>=k`, with
`P_d = I`. These are the messages that a sweep carries along the chain. Two properties of them are all the proof uses.

1. **Independent.** `Lambda_(k+1) = (Lambda_k (x) D_k^T) L_k` is a product of maps with independent columns, so by
   induction the columns of every `Lambda_k` are independent. Likewise for `P_k`.
2. **Nested.** `span Lambda_(k+1)` lies in `span Lambda_k (x) R^(N_k)`, and `span P_k` in `R^(N_k) (x) span P_(k+1)`.

The proof also uses one fact about subspaces of a tensor product, twice:
`(A1 (x) B1) ∩ (A2 (x) B2) = (A1 ∩ A2) (x) (B1 ∩ B2)`.

## One site

The two terms of site `i` are one core `X_i` of shape `rL_i x N_i x rR_(i+1)` between the two bases:

```
E_i X_i,     E_i = Lambda_i (x) I (x) P_(i+1),     X_i[a, o, b] = sum_j H_i[a, j, b] D_i[j, o]  +  sum_c U_i[a, c, b] V_i[c, o]
```

As `(V_i, H_i)` runs over all coordinates, `X_i` runs over the space

```
S_i  =  (M_i (x) rows(D_i))  +  (slices(U_i) (x) R^(N_i))
```

where `M_i` is the space of all `rL_i x rR_(i+1)` matrices, `rows(D_i)` the span of the rows of `D_i`, of dimension
`nD_i`, and `slices(U_i)` the span of the slices of `U_i` in `M_i`, of dimension `nU_i`. The two summands meet in
`slices(U_i) (x) rows(D_i)`, so

```
dim S_i  =  rL_i nD_i rR_(i+1)  +  nU_i N_i  -  nU_i nD_i
```

`E_i` has independent columns (property 1), so the tensors of site `i` form a space `W_i = E_i S_i` of the same
dimension.

## Along the chain

`T(F) = W_0 + ... + W_(d-1)`. The sum is counted one site at a time, and the step is:

**The sites before `m` meet site `m` in `span Lambda_m (x) span P_m`**, for `m = 1, ..., d-1`.

- *They meet in no more.* For `i < m`, `W_i` lies in `X_<(i+1) (x) span P_(i+1)`, and so in `X_<m (x) span P_m`
  (property 2, applied `m-i-1` times). `W_m` lies in `span Lambda_m (x) Y`, with `Y = R^(N_m) (x) span P_(m+1)`. The
  intersection of the two is `span Lambda_m (x) (span P_m ∩ Y)`, and `span P_m` lies in `Y` (property 2).
- *They meet in all of it.* The tensor `Lambda_m A P_m`, for a matrix `A` of shape `rL_m x rR_m`, is the term of site
  `m-1` with `H_(m-1) = L_(m-1) A`, and the term of site `m` with `H_m = A R_m`.

That space has dimension `rL_m rR_m` (property 1). So `dim (W_0 + ... + W_m) = dim (W_0 + ... + W_(m-1)) + dim S_m -
rL_m rR_m`, and by induction on `m`

```
dim T(F)  =  sum_i dim S_i  -  sum_(k=1..d-1) rL_k rR_k
```

which is the claim.

## What the proof also shows

- **The coordinates that give the zero tensor are the gauge directions, and no others.** At the Tucker edge of mode
  `i`, a matrix `B` of shape `nU_i x nD_i`: `V_i += B D_i` and `H_i -= U_i . B`. At the bond `k`, a matrix `A` of shape
  `rL_k x rR_k`: `H_(k-1) += L_(k-1) A` and `H_k -= A R_k`. The count is the number of coordinates minus the number of
  these.
- **The legs are legs of the tensor.** `rL_0` and `rR_d` count like mode sizes, and no gauge direction sits on them.
- **At the frame of a T3 of minimal ranks** `nU = nD = n` and `rL = rR = r`, and the count is the dimension of the
  manifold of T3s with those ranks, `sum_i n_i (N_i - n_i) + sum_(i<d-1) (r_i n_i - r_(i+1)) r_(i+1) +
  r_(d-1) n_(d-1) r_d`. At other ranks `T(F)` is still a linear space with the dimension above, and it need not be
  the tangent space of a manifold.
- **Only spans matter.** The proof uses the spans of the bases and of the rows and slices, not the cores themselves.
  So a frame whose cores are not of full rank has the dimension of a full-rank frame with the same spans, whose ranks
  are smaller.

Tangents with tied Tucker factors ([shared factors](sharing.md)) are a subspace of `T(F)`, and this count does not
give its dimension.
