
### 1a. Boundary 1: genuine end cores from today's carriers

| d | split | max left-orth res (all d L) | max right-orth res (all d R) | T_0 shape | T_0 | T_d shape | T_d | ||x|| | rel |L-chain*T_d - x| | rel |L-chain - sign*x/||x|| | |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | svd | 1.1e-16 | 1.1e-16 | (1, 1) | 0.5528 | (1, 1) | 0.5528 | 0.5528 | 1.7e-16 | 3.8e-16 |
| 1 | qr | 1.1e-16 | 1.1e-16 | (1, 1) | 0.5528 | (1, 1) | 0.5528 | 0.5528 | 1.7e-16 | 3.8e-16 |
| 2 | svd | 2.6e-17 | 4.4e-16 | (1, 1) | 4.538 | (1, 1) | 4.538 | 4.538 | 4.2e-16 | 4.8e-16 |
| 2 | qr | 2.6e-17 | 4.4e-16 | (1, 1) | 4.538 | (1, 1) | 4.538 | 4.538 | 4.2e-16 | 4.8e-16 |
| 4 | svd | 1.3e-15 | 8.9e-16 | (1, 1) | 325.3 | (1, 1) | 325.3 | 325.3 | 1.0e-15 | 8.6e-16 |
| 4 | qr | 1.3e-15 | 8.9e-16 | (1, 1) | 325.3 | (1, 1) | 325.3 | 325.3 | 1.0e-15 | 8.6e-16 |

plain numpy SVD split, 200 random d=2 points: T_d < 0 in 0 of them

### 1b. Open boundary legs (r0, rd) > 1, orthogonalized as 3-tensors toward the open leg

| d | (r0, rd) | left store shapes | right store shapes | T_0 shape | T_d shape | L orth res | R orth res | rel |L-chain T_d - x_open| | rel |T_0 R-chain - x_open| | rel sv(T_d) vs sv of x at bond d | rel sv(T_0) vs sv of x at bond 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (2, 3) | L: [(2, 2, 3)] | R: [(2, 2, 3)] | (2, 2) | (3, 3) | 3.3e-16 | 4.4e-16 | 2.1e-16 | 4.1e-16 | 3.4e-16 | 3.4e-16 |
| 1 | (3, 2) | L: [(3, 2, 2)] | R: [(3, 2, 2)] | (3, 3) | (2, 2) | 2.2e-16 | 8.9e-16 | 2.1e-16 | 4.2e-16 | 1.3e-16 | 1.3e-16 |
| 1 | (4, 4) | L: [(4, 2, 4)] | R: [(4, 2, 4)] | (4, 4) | (4, 4) | 3.1e-16 | 1.0e-15 | 7.8e-16 | 5.2e-16 | 5.9e-16 | 7.7e-16 |
| 2 | (2, 3) | L: [(2, 2, 2), (2, 3, 3)] | R: [(2, 2, 2), (2, 3, 3)] | (2, 2) | (3, 3) | 4.8e-16 | 6.7e-16 | 1.0e-15 | 1.0e-15 | 5.1e-16 | 4.0e-16 |
| 2 | (3, 2) | L: [(3, 2, 2), (2, 3, 2)] | R: [(3, 2, 2), (2, 3, 2)] | (3, 3) | (2, 2) | 4.4e-16 | 4.4e-16 | 1.6e-15 | 1.5e-15 | 4.0e-16 | 6.8e-16 |
| 2 | (4, 4) | L: [(4, 2, 2), (2, 3, 4)] | R: [(4, 2, 2), (2, 3, 4)] | (4, 4) | (4, 4) | 1.3e-15 | 8.9e-16 | 3.2e-15 | 1.6e-15 | 3.4e-16 | 5.3e-16 |
| 4 | (2, 3) | L: [(2, 2, 2), (2, 3, 5), (5, 4, 3), (3, 3, 3)] | R: [(2, 2, 2), (2, 3, 5), (5, 4, 3), (3, 3, 3)] | (2, 2) | (3, 3) | 8.9e-16 | 8.9e-16 | 2.0e-15 | 1.9e-15 | 1.1e-15 | 1.2e-15 |
| 4 | (3, 2) | L: [(3, 2, 2), (2, 3, 5), (5, 4, 3), (3, 3, 2)] | R: [(3, 2, 2), (2, 3, 5), (5, 4, 3), (3, 3, 2)] | (3, 3) | (2, 2) | 1.1e-15 | 1.2e-15 | 9.8e-16 | 1.1e-15 | 3.1e-16 | 5.6e-16 |
| 4 | (4, 4) | L: [(4, 2, 2), (2, 3, 5), (5, 4, 3), (3, 3, 4)] | R: [(4, 2, 2), (2, 3, 5), (5, 4, 3), (3, 3, 4)] | (4, 4) | (4, 4) | 1.1e-15 | 1.6e-15 | 3.4e-15 | 1.8e-15 | 1.4e-15 | 5.3e-16 |

### 1c. Non-minimal boundary legs (a boundary leg wider than the bond it can reach)

| d | r (input) | n | centers | left store | right store | T_0 | T_d | L orth | R orth | L-chain T_d vs x | T_0 R-chain vs x |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (2, 9) | (3,) | Hc: [(2, 3, 9)] | L: [(2, 3, 6)] | R: [(2, 3, 9)] | (2, 2) | (6, 9) | 8.9e-16 | 3.5e-17 | 1.8e-15 | 5.9e-16 |
| 2 | (1, 2, 7) | (2, 3) | Hc: [(1, 2, 2), (2, 3, 7)] | L: [(1, 2, 2), (2, 3, 6)] | R: [(1, 2, 2), (2, 3, 7)] | (1, 1) | (6, 7) | 1.6e-15 | 4.4e-16 | 1.2e-15 | 1.0e-15 |
| 2 | (5, 2, 1) | (2, 3) | Hc: [(5, 2, 2), (2, 3, 1)] | L: [(5, 2, 2), (2, 3, 1)] | R: [(4, 2, 2), (2, 3, 1)] | (5, 4) | (1, 1) | 1.0e-15 | 3.3e-16 | 7.0e-16 | 1.0e-15 |

### 1d. L[d-1] and R[0] enter no hole term (replaced by random arrays)

| d | rel change of the open tangent tensor | mine closed with ones vs tv_to_dense |
|---|---|---|
| 1 | 0 | 1.6e-16 |
| 2 | 0 | 2.0e-16 |
| 4 | 0 | 2.4e-16 |

### 1e. Degenerate points: is the extra step defined, and what is free

| point | split | carrier | genuine L[d-1] | T_d | sv(T_d) | finite | L orth | R orth | L-chain T_d vs x | T_0 R-chain vs x |
|---|---|---|---|---|---|---|---|---|---|---|
| rank-deficient (bond 2 rank 1), boundary 1 | svd | Hc[d-1] (4, 4, 1) | L[d-1] (4, 4, 1) | T_d (1, 1) | [89.72] | True | 6.7e-16 | 8.9e-16 | 8.4e-16 | 8.4e-16 |
| rank-deficient (bond 2 rank 1), boundary 1 | qr | Hc[d-1] (4, 4, 1) | L[d-1] (4, 4, 1) | T_d (1, 1) | [89.72] | True | 6.7e-16 | 8.9e-16 | 8.4e-16 | 8.4e-16 |
| non-minimal ranks (1,6,9,1), boundary 1 | svd | Hc[d-1] (6, 4, 1) | L[d-1] (6, 4, 1) | T_d (1, 1) | [264.59] | True | 1.3e-15 | 4.4e-16 | 1.1e-15 | 1.0e-15 |
| non-minimal ranks (1,6,9,1), boundary 1 | qr | Hc[d-1] (6, 4, 1) | L[d-1] (6, 4, 1) | T_d (1, 1) | [264.59] | True | 1.3e-15 | 4.4e-16 | 1.1e-15 | 1.0e-15 |
| zero tensor, boundary 1 | svd | Hc[d-1] (4, 4, 1) | L[d-1] (4, 4, 1) | T_d (1, 1) | [0.] | True | 0 | 0 | 0 | 0 |
| zero tensor, boundary 1 | qr | Hc[d-1] (4, 4, 1) | L[d-1] (4, 4, 1) | T_d (1, 1) | [0.] | True | 0 | 0 | 0 | 0 |
| open (2,3), rank 1 at bond d | svd | Hc[d-1] (4, 4, 3) | L[d-1] (4, 4, 3) | T_d (3, 3) | [1.53e+02 1.04e-14 5.08e-15] | True | 8.9e-16 | 4.4e-16 | 1.1e-15 | 9.6e-16 |
| open (2,3), rank 1 at bond d | qr | Hc[d-1] (4, 4, 3) | L[d-1] (4, 4, 3) | T_d (3, 3) | [1.53e+02 1.04e-14 5.08e-15] | True | 5.6e-16 | 4.4e-16 | 1.0e-15 | 9.0e-16 |
| zero tensor, open (2,3) | svd | Hc[d-1] (4, 4, 3) | L[d-1] (4, 4, 3) | T_d (3, 3) | [0. 0. 0.] | True | 0 | 0 | 0 | 0 |
| zero tensor, open (2,3) | qr | Hc[d-1] (4, 4, 3) | L[d-1] (4, 4, 3) | T_d (3, 3) | [0. 0. 0.] | True | 0 | 0 | 0 | 0 |

zero tensor: T_d = 0.0; replacing L[d-1] by another unit core changes the tangent by 0.0e+00 and x by 0.0e+00
