
### 2a. One center per bond

| d | input (r0, rd) | boundary | T_b left vs right reading | max_b x vs L_<b T_b R_>=b | Hc[i] vs L_i T_(i+1) | Hc[i] vs T_i R_i | Vc[i] vs S_i^T D_i | fv_center_factors centers vs Hc | ... S_i^T | ... bond factors vs T_1..T_(d-1) | lift tucker_pinvs (eps>0) | lift bond_pinvs (eps>0) | ||T_0||_F vs ||x|| | ||T_d||_F vs ||x|| |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (1, 1) | squashed | 0 | 1.8e-16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.4e-16 | 1.4e-16 |
| 1 | (2, 3) | squashed | 0 | 2.2e-16 | 1.6e-16 | 1.6e-16 | 2.2e-16 | 0 | 0 | 0 | 0 | 0 | 1.6e-16 | 1.6e-16 |
| 1 | (2, 3) | open | 0 | 6.7e-16 | 7.0e-16 | 2.2e-16 | 1.2e-16 | 1.047 | 0.4435 | 0 | 0.988 | 0 | 0 | 0 |
| 2 | (1, 1) | squashed | 2.3e-16 | 6.6e-16 | 2.9e-16 | 6.5e-16 | 3.0e-16 | 1.5e-16 | 1.5e-16 | 2.3e-16 | 3.2e-16 | 1.5e-16 | 0 | 3.3e-16 |
| 2 | (2, 3) | squashed | 1.1e-16 | 1.6e-15 | 6.8e-17 | 1.5e-16 | 2.7e-16 | 1.2e-16 | 1.2e-16 | 1.1e-16 | 4.3e-16 | 4.2e-16 | 7.2e-16 | 5.8e-16 |
| 2 | (2, 3) | open | 8.6e-16 | 1.9e-15 | 7.1e-16 | 8.0e-16 | 6.2e-16 | 0.9025 | 0.4954 | 0.2688 | 0.9861 | 0.269 | 8.5e-16 | 2.4e-16 |
| 4 | (1, 1) | squashed | 5.1e-15 | 4.2e-15 | 5.6e-16 | 4.5e-15 | 1.6e-15 | 3.5e-15 | 3.7e-15 | 5.1e-15 | 1.2e-14 | 1.4e-14 | 7.3e-16 | 9.2e-16 |
| 4 | (2, 3) | squashed | 9.0e-16 | 7.5e-15 | 4.2e-16 | 5.5e-16 | 1.5e-15 | 1.4e-15 | 1.4e-15 | 1.6e-15 | 1.2e-15 | 1.4e-15 | 4.1e-15 | 3.3e-15 |
| 4 | (2, 3) | open | 9.5e-16 | 1.4e-15 | 8.4e-16 | 8.4e-16 | 8.4e-16 | 1.19 | 0.8169 | 0.6284 | 0.9567 | 0.9137 | 3.9e-16 | 5.2e-16 |

### 2b. The sharing companion from T_b

| d | labels | companion centers vs L_i T_(i+1) | group spectrum vs svd of stacked <U_i, L_i T_(i+1)> |
|---|---|---|---|
| 2 | (0, 0) | 1.2e-16 | 6.4e-16 |
| 4 | (0, 1, 0, 1) | 1.1e-15 | 4.1e-16 |

### 2c. Today's fv_center_factors on a frame with open legs (2, 3)

| d | its centers vs the construction's Hc | its bond factors vs T_b |
|---|---|---|
| 1 | 1.622 | 0 |
| 2 | 1.177 | 0.8734 |
| 4 | 1.208 | 0.7402 |
