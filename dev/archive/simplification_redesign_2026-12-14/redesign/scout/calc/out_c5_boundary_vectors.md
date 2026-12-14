
### 5a. A T3 with boundary legs (2, 3): closed with ones, open, closed with given vectors

| d | r | open shape | left closed with a, right open | ones vs t3_to_dense | open vs t3_to_dense(squash=False) | closed with (a, b) vs open contracted | vectors squashed into end cores, then t3_to_dense |
|---|---|---|---|---|---|---|---|
| 1 | (2, 3) | (2, 5, 3) | (5, 3) | 8.3e-17 | 0 | 3.7e-16 | 1.9e-16 |
| 2 | (2, 2, 3) | (2, 5, 6, 3) | (5, 6, 3) | 1.2e-16 | 1.3e-16 | 2.5e-16 | 3.7e-16 |
| 4 | (2, 2, 5, 3, 3) | (2, 5, 6, 7, 8, 3) | (5, 6, 7, 8, 3) | 2.4e-16 | 3.7e-16 | 3.6e-16 | 2.4e-16 |

### 5b. A tangent's tensor with the coordinates' boundary legs (frame with open legs (2, 3))

| d | open tangent shape | closed with ones vs tv_to_dense | closed with (a, b) vs vectors squashed into frame and coordinates |
|---|---|---|---|
| 1 | (2, 5, 3) | 8.9e-17 | 1.7e-16 |
| 2 | (2, 5, 6, 3) | 2.5e-16 | 2.1e-16 |
| 4 | (2, 5, 6, 7, 8, 3) | 3.5e-16 | 4.7e-16 |

### 5c. Sum (t3_add, block-diagonal at every site) and elementwise product (t3_mult, Kronecker cores)

| d | rx | ry | sum open shape | sum closed with ones vs x + y | sum closed with [a_x; a_y], [b_x; b_y] | product open shape | product closed with ones vs x * y | product closed with kron(a_x, a_y), kron(b_x, b_y) | open product vs Kronecker of open legs |
|---|---|---|---|---|---|---|---|---|---|
| 1 | (2, 3) | (3, 2) | (5, 5, 5) | 3.0e-16 | 1.5e-16 | (6, 5, 6) | 2.4e-15 | 3.9e-16 | 1.9e-16 |
| 2 | (2, 2, 3) | (3, 3, 2) | (5, 5, 6, 5) | 1.8e-16 | 1.1e-16 | (6, 5, 6, 6) | 2.2e-16 | 5.2e-16 | 2.1e-16 |
| 4 | (2, 2, 5, 3, 3) | (3, 3, 6, 4, 2) | (5, 5, 6, 7, 8, 5) | 9.6e-17 | 2.1e-16 | (6, 5, 6, 7, 8, 6) | 2.8e-16 | 3.8e-16 | 4.9e-16 |
