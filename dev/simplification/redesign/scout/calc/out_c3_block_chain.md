
### 3a/3b. Dense block chain against the tangent; segments compose

| d | (r0, rd) | boundary | block product shape | top-right vs open tangent (mine) | closed top-right vs tv_to_dense | max P(a..b)P(b+1..c) vs P(a..c) | max top-right of P(a..b) vs slice tangent |
|---|---|---|---|---|---|---|---|
| 1 | (1, 1) | squashed | (2, 5, 2) | 0 | 0 | 0 | 0 |
| 1 | (2, 3) | open | (4, 5, 6) | 0 | 3.2e-16 | 0 | 0 |
| 2 | (1, 1) | squashed | (2, 5, 6, 2) | 1.4e-16 | 1.4e-16 | 0 | 1.4e-16 |
| 2 | (2, 3) | open | (4, 5, 6, 6) | 1.5e-16 | 2.8e-16 | 0 | 1.5e-16 |
| 4 | (1, 1) | squashed | (2, 5, 6, 7, 8, 2) | 2.1e-16 | 1.9e-16 | 3.8e-16 | 3.5e-16 |
| 4 | (2, 3) | open | (4, 5, 6, 7, 8, 6) | 2.7e-16 | 3.0e-16 | 3.7e-16 | 4.9e-16 |

### 3c. Sampled block chain vs today's engine at every bond b = 0..d (today's frame, probe kind; apply Jp)

| d | mu | mu_R_dot | nu | nu_L_dot | apply Jp = mu_R_dot[d] . 1 |
|---|---|---|---|---|---|
| 1 | 1.4e-16 | 2.0e-15 | 1.4e-16 | 2.0e-15 | 2.0e-15 |
| 2 | 2.4e-16 | 3.6e-16 | 4.7e-16 | 2.8e-16 | 3.6e-16 |
| 4 | 6.9e-15 | 1.9e-15 | 1.2e-14 | 1.9e-15 | 6.8e-16 |

### 3d. L = R = G: the block chain is the corewise tangent (first-order jet of the T3)

| d | (r0, rd) | top-right vs complex-step derivative (open) | closed vs tv_to_dense(corewise frame) | top-left block vs x | bottom-right block vs x |
|---|---|---|---|---|---|
| 1 | (1, 1) | 1.9e-16 | 0 | 0 | 0 |
| 1 | (2, 3) | 2.0e-16 | 2.5e-16 | 0 | 0 |
| 2 | (1, 1) | 1.5e-16 | 1.5e-16 | 0 | 0 |
| 2 | (2, 3) | 1.9e-16 | 2.8e-16 | 0 | 0 |
| 4 | (1, 1) | 1.8e-16 | 2.5e-16 | 0 | 0 |
| 4 | (2, 3) | 1.9e-16 | 2.9e-16 | 0 | 0 |
