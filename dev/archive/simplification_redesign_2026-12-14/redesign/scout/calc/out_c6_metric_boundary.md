
### 6a. Coordinate dot of two gauged tangents vs the open and the closed inner products (frame orthonormal as 3-tensors, legs open)

| d | (r0, rd) | gauge residual | coordinate dot | open <u, v> | closed-with-ones <u, v> | rel |dot - open| | rel |dot - closed| |
|---|---|---|---|---|---|---|---|
| 1 | (1, 1) | 2.2e-16 | -3.738 | -3.738 | -3.738 | 2.4e-16 | 2.4e-16 |
| 1 | (2, 3) | 1.9e-16 | 3.787 | 3.787 | 10.14 | 0 | 0.6265 |
| 1 | (4, 4) | 4.8e-16 | -5.292 | -5.292 | -37.99 | 5.0e-16 | 0.8607 |
| 2 | (1, 1) | 1.2e-15 | 2.402 | 2.402 | 2.402 | 7.4e-16 | 7.4e-16 |
| 2 | (2, 3) | 1.8e-15 | -0.1666 | -0.1666 | -2.269 | 1.1e-14 | 0.9266 |
| 2 | (4, 4) | 1.6e-15 | -4.404 | -4.404 | -6.957 | 2.4e-15 | 0.367 |
| 4 | (1, 1) | 1.8e-15 | 60.71 | 60.71 | 60.71 | 4.7e-16 | 4.7e-16 |
| 4 | (2, 3) | 2.1e-15 | -0.6389 | -0.6389 | -41.52 | 1.0e-15 | 0.9846 |
| 4 | (4, 4) | 3.2e-15 | 7.372 | 7.372 | -35.6 | 3.6e-15 | 1.207 |

### 6c/6d. Riesz map (Phi Pi Phi^T) against the dense orthogonal projector; oblique projection P

| d | (r0, rd) | # coordinates | dim T (open) | dim T (closed with ones) | Phi Pi Phi^T z vs proj, open | same, closed with ones | P keeps the open tensor | P gauge residual |
|---|---|---|---|---|---|---|---|---|
| 1 | (1, 1) | 7 | 5 | 5 | 5.5e-16 | 3.1e-16 | 9.4e-17 | 3.9e-16 |
| 1 | (2, 3) | 22 | 18 | 5 | 7.1e-16 | 0.7313 | 2.0e-16 | 7.2e-16 |
| 1 | (4, 4) | 42 | 38 | 5 | 1.2e-15 | 1.039 | 3.5e-16 | 6.1e-16 |
| 2 | (1, 1) | 32 | 18 | 18 | 2.1e-15 | 8.8e-16 | 2.1e-16 | 9.5e-16 |
| 2 | (2, 3) | 54 | 37 | 18 | 1.6e-15 | 0.9371 | 1.4e-16 | 6.7e-16 |
| 2 | (4, 4) | 68 | 51 | 18 | 1.3e-15 | 0.7123 | 1.7e-16 | 1.1e-15 |
| 4 | (1, 1) | 183 | 107 | 107 | 1.6e-15 | 2.7e-15 | 2.0e-16 | 2.1e-15 |
| 4 | (2, 3) | 205 | 129 | 107 | 2.8e-15 | 0.8656 | 2.4e-16 | 2.6e-15 |

### 6b. Squash with closing vectors (a, b): the closed tangent re-expressed at the squashed point's frame

| d | (r0, rd) | closed tangent lies in the squashed tangent space (re-expression residual) | gauge residual | coordinate dot after squashing | closed <u, v> | rel diff | coordinate dot before (open frame) | rel diff to closed | naive squash (contract only): tensor kept | naive: end-core orth residual | naive: rel |coord dot - closed| |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (2, 3) | 9.5e-17 | 4.2e-17 | -0.2659 | -0.2659 | 2.1e-16 | 4.466 | 17.8 | 9.1e-17 | 0.9835 | 1.499 |
| 1 | (4, 4) | 0 | 1.7e-15 | -59.49 | -59.49 | 2.4e-16 | -2.994 | 0.9497 | 9.8e-17 | 4.537 | 0.1405 |
| 2 | (2, 3) | 8.5e-16 | 5.0e-16 | 3.09 | 3.09 | 1.0e-15 | 7.722 | 1.499 | 2.4e-16 | 0.9289 | 4.581 |
| 2 | (4, 4) | 4.1e-16 | 3.6e-15 | -15.45 | -15.45 | 0 | -6.047 | 0.6087 | 2.3e-16 | 0.5149 | 0.1428 |
| 4 | (2, 3) | 1.6e-15 | 3.0e-15 | 5.139 | 5.139 | 6.9e-16 | 48.71 | 8.479 | 3.4e-16 | 0.9458 | 0.1765 |
| 4 | (4, 4) | 1.8e-15 | 2.2e-15 | -0.3669 | -0.3669 | 6.7e-15 | 10.09 | 28.49 | 3.4e-16 | 0.8835 | 34.73 |
