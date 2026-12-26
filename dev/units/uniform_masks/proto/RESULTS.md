# Prototype results: the unbundled uniform layer

Files: `uniform.py` (UniformT3, Masks), `functions.py` (functions that take masks), `checks.py`, `demo_ladder.py`.
Stack shape C = () only. Nothing under the library was modified.

## checks.py

```
d=5, N=9, n=6, r=7, shape=(9, 7, 8, 9, 6), stack C=(). Worst error per check and pattern; 0.0 in a mask row is exact.

check                                      plain      uneven        full non-minimal   wide legs      rank 1       gappy   bare/full
1 apply                                  0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
1 direct_sum                             0.0e+00     0.0e+00     1.1e-18     9.2e-19     9.9e-17     0.0e+00     0.0e+00     1.5e-16
1 inner                                  6.5e-16     8.3e-16     0.0e+00     1.7e-15     1.7e-15     0.0e+00     8.0e-15     0.0e+00
1 norm                                   0.0e+00     8.1e-16     0.0e+00     4.2e-16     5.9e-16     0.0e+00     1.3e-16     0.0e+00
1 reverse                                1.6e-16     2.4e-16     2.6e-16     2.1e-16     3.0e-16     1.3e-16     2.7e-16     3.2e-16
1 scale, neg                             9.9e-17     2.4e-16     1.8e-16     2.1e-16     2.9e-16     9.2e-17     1.9e-16     3.0e-16
1 to_dense                               0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
1 to_dense outside shape is 0            0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 add: against ut3_add                   0.0e+00     0.0e+00     0.0e+00     0.0e+00     4.5e-18     0.0e+00     1.0e-18     9.1e-18
2 add: masks                             0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 add: tensor, legs ones                 8.5e-17     8.8e-17     1.3e-16     1.3e-16     1.3e-16     0.0e+00     0.0e+00     2.3e-16
2 add: tensor, legs slot for slot        8.5e-17     8.8e-17     1.3e-16     9.0e-17     5.6e-19     0.0e+00     0.0e+00     1.2e-16
2 down: masks equal library              0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 down: orthogonality                    6.7e-16     1.2e-15     1.8e-15     1.1e-15     8.9e-16     4.4e-16     8.9e-16     1.8e-15
2 down: tensor                           9.7e-16     1.9e-15     1.8e-15     1.6e-15     1.6e-15     3.5e-16     1.9e-15     1.6e-15
2 eager = jit                            2.7e-16     8.1e-16     6.3e-16     5.8e-16     4.5e-16     0.0e+00     7.6e-16     7.5e-16
2 from_t3 then to_t3                     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 grow: tensor kept                      0.0e+00     0.0e+00     2.3e-17     1.1e-17     7.3e-17     0.0e+00     7.4e-17     1.4e-16
2 left: masks equal library              0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 left: orthogonality                    1.1e-15     1.4e-15     1.4e-15     1.3e-15     1.1e-15     0.0e+00     1.3e-15     1.2e-15
2 left: tensor                           1.4e-15     1.4e-15     2.0e-15     1.5e-15     9.9e-16     0.0e+00     1.6e-15     2.3e-15
2 rank-deficient: orthogonality          5.6e-16     6.7e-16     1.0e-15     7.8e-16     6.7e-16     4.4e-16     6.7e-16     1.1e-15
2 rank-deficient: tensor                 7.9e-16     6.5e-16     4.6e-16     7.7e-16     1.0e-15     6.3e-16     8.2e-16     5.8e-16
2 right: masks equal library             0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 right: orthogonality                   6.7e-16     8.9e-16     1.3e-15     1.9e-15     1.0e-15     0.0e+00     1.6e-15     1.3e-15
2 right: tensor                          1.1e-15     1.6e-15     3.1e-15     1.9e-15     1.9e-15     0.0e+00     9.6e-16     2.8e-15
2 t3svd: TT sing. values                 1.3e-15     1.4e-15     5.7e-16     9.4e-16     1.9e-15     0.0e+00     1.5e-15     2.4e-15
2 t3svd: Tucker and interior masks       0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 t3svd: Tucker sing. values             1.3e-15     1.3e-15     7.0e-16     7.2e-16     1.9e-15     0.0e+00     1.5e-15     2.4e-15
2 t3svd: down orthogonality              8.9e-16     1.3e-15     1.8e-15     8.9e-16     1.1e-15     4.4e-16     1.3e-15     8.9e-16
2 t3svd: left orthogonality              8.9e-16     5.6e-16     1.0e-15     1.2e-15     1.3e-15     0.0e+00     1.1e-15     1.3e-15
2 t3svd: leg masks are the input's       0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 t3svd: tensor                          2.0e-15     3.0e-15     3.5e-15     2.8e-15     2.9e-15     3.0e-16     3.7e-15     1.0e-14
2 to_dense ones                          0.0e+00     0.0e+00     2.1e-17     9.3e-18     0.0e+00     0.0e+00     0.0e+00     1.2e-16
2 to_dense open                          0.0e+00     0.0e+00     2.1e-17     9.3e-18     0.0e+00     0.0e+00     0.0e+00     2.2e-17
2 to_dense vector                        0.0e+00     0.0e+00     2.3e-17     1.1e-17     7.3e-17     0.0e+00     7.4e-17     1.4e-16
2 to_t3                                  0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 up: masks equal library                0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
2 up: orthogonality                      8.9e-16     8.9e-16     2.0e-15     1.8e-15     8.9e-16     0.0e+00     1.1e-15     8.9e-16
2 up: tensor                             3.8e-16     1.9e-15     1.8e-15     1.2e-15     2.3e-15     0.0e+00     1.8e-15     2.4e-15
3 add zero off mask                      0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
3 down zero off mask                     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
3 grow zero off old mask                 0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
3 left zero off mask                     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
3 rank-deficient: zero off mask          0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
3 right zero off mask                    0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
3 t3svd zero off mask                    0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
3 to_dense open zero off legs            0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
3 up zero off mask                       0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
5 grad = library grad                    0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00           -
5 grad zero off mask                     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00           -
5 vmap left: orthogonality               1.1e-15     1.4e-15     1.4e-15     1.3e-15     1.1e-15     0.0e+00     1.3e-15           -
5 vmap left: zero off mask               0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00           -
5 vmap left_orthogonalize                1.1e-15     1.1e-15     1.6e-15     1.3e-15     2.1e-15     2.2e-16     1.4e-15           -
5 vmap norm                              9.8e-16     6.7e-16     8.9e-16     6.3e-16     1.5e-16     0.0e+00     6.3e-16           -

caps really truncate (uneven pattern): relative truncation error 0.24
4. traces over the 8 patterns (2 distinct static shapes): to_dense ones 2, to_dense open 2, to_dense vector 2, down 2, up 2, left 2, right 2, t3svd 2, add 2, grow 2
5. traces over the 7 patterns of one shape: grad 1, vmap norm 1, vmap left_orthogonalize 1
wall time 50 s

ALL CHECKS PASSED
```

## demo_ladder.py

```
relative scale: mean(b**2) = 2.496e-03

NEW: masks as an argument. Schedule (a), all ranks 1..5
level ranks (Tucker) (TT)                 compiles  of step   wall s  final loss
1     (1, 1, 1, 1) (1, 1, 1, 1, 1)               9        1     1.47   1.632e-03
2     (2, 2, 2, 2) (1, 2, 2, 2, 1)               6        0     0.96   5.277e-05
3     (3, 3, 3, 3) (1, 3, 3, 3, 1)               0        0     0.63   2.274e-06
4     (4, 4, 4, 4) (1, 4, 4, 4, 1)               0        0     0.61   5.455e-07
5     (5, 5, 5, 5) (1, 5, 5, 5, 1)               0        0     0.61   6.681e-08
total: 15 compilations, 4.3 s

NEW: masks as an argument. Schedule (b), one edge at a time (the same step function, already compiled)
level ranks (Tucker) (TT)                 compiles  of step   wall s  final loss
1     (2, 2, 2, 2) (1, 2, 2, 2, 1)               0        0     0.62   7.328e-05
2     (3, 2, 2, 2) (1, 2, 2, 2, 1)               0        0     0.63   5.920e-05
3     (3, 2, 2, 2) (1, 3, 2, 2, 1)               0        0     0.61   5.386e-05
4     (3, 3, 2, 2) (1, 3, 2, 2, 1)               0        0     0.60   3.764e-05
5     (3, 3, 2, 2) (1, 3, 3, 2, 1)               0        0     0.62   2.861e-05
6     (3, 3, 3, 2) (1, 3, 3, 2, 1)               0        0     0.63   3.552e-06
7     (3, 3, 3, 2) (1, 3, 3, 3, 1)               0        0     0.62   2.843e-06
8     (3, 3, 3, 3) (1, 3, 3, 3, 1)               0        0     0.62   1.198e-06
9     (3, 3, 3, 3) (1, 4, 3, 3, 1)               0        0     0.64   1.881e-07
10    (4, 3, 3, 3) (1, 4, 3, 3, 1)               0        0     0.61   1.401e-07
11    (4, 3, 3, 3) (1, 4, 4, 3, 1)               0        0     0.61   1.159e-07
12    (4, 4, 3, 3) (1, 4, 4, 3, 1)               0        0     0.60   8.376e-08
13    (4, 4, 3, 3) (1, 4, 4, 4, 1)               0        0     0.61   6.731e-08
total: 0 compilations, 8.0 s

TODAY: masks static inside UniformTuckerTensorTrain. Schedule (a)
level ranks (Tucker) (TT)                 compiles  of step   wall s  final loss
1     (1, 1, 1, 1) (1, 1, 1, 1, 1)               1        1     1.11   1.632e-03
2     (2, 2, 2, 2) (1, 2, 2, 2, 1)               1        1     1.10   5.277e-05
3     (3, 3, 3, 3) (1, 3, 3, 3, 1)               1        1     1.11   2.274e-06
4     (4, 4, 4, 4) (1, 4, 4, 4, 1)               1        1     1.17   5.455e-07
5     (5, 5, 5, 5) (1, 5, 5, 5, 1)               1        1     1.08   6.681e-08
total: 5 compilations, 5.6 s
```

"compiles" counts every XLA compilation during the level, small eager operations included (optimizer state, `grow`,
the random fill); "of step" counts the jitted training step alone. The two versions reach the same losses to every
printed digit at all five levels of schedule (a).

## What did not work or surprised me

| # | Finding | Consequence |
|---|---|---|
| 1 | The library's T3-SVD step (`_ut3svd_step_pad_safe`) is masked by the **caps**, so where the content rank is below the cap it keeps a completion column: entries of size 1 outside the output mask (seen on the non-minimal pattern). Harmless today (padding is don't-care). | Passing it the **ranks** instead of the caps fixes it with no other change. After that no function needs a final masking step: every output is exactly zero off its mask, rank-deficient input included. |
| 2 | The T3-SVD reads masks as prefixes, so `ut3svd` first moves each edge's marked slots to the front, **the legs included**. A uniform leg is now r wide and a closing vector is tied to slots, so moving them would give a wrong answer for a gappy leg and a given vector. | The prototype permutes the legs' slots back. STATEMENT.md does not say that a function which keeps the legs keeps their slots; it should. The end spectra `ss_tt[0]`, `ss_tt[d]` are ordered by size, so they do not line up with a gappy leg mask. |
| 3 | `grow(u, m, new_m)` is `masked(u, m)`; `new_m` is not used. | It does not earn a name. It also does not remove slots if `new_m` unmarks some. |
| 4 | A newly marked slot that is zero on both sides of a bond has zero gradient. | A rank increase for a gradient method needs a random (or otherwise chosen) fill, which is the user's to write; it is three lines in the demo. |
| 5 | `add` needs `u.r == v.r` because the legs are shared slot for slot, and returns widths `n_u + n_v`, `r_u + r_v`, with the second half of each leg unmarked. Today's `ut3_add` takes operands of different widths. | Since the leg width is the bond width, chains with the same leg masks but different `r` cannot be added without padding one. Repeated sums double the leg along with the bonds. |
| 6 | The real mode sizes are static, and a bare chain's `shape` is `(N,)*d`. | `Masks.full` is a different compilation key from masks with smaller real mode sizes: each function compiled twice here, not once. The check asserts one trace per distinct `shape`. |
| 7 | Composing `u.masked(m).f()` works for every chain function with no library change: all-true masks of shape `(N,)*d` are the same constants for every rank pattern. | No surprise in the numbers: `masked` then close with ones equals closing with ones on the marked slots (sentence 6). |
| 8 | In the demo the compile saving is small in absolute terms: today's frontend recompiles one small program per level (about 0.5 s, against about 0.6 s for 200 steps). | The case for traced masks is stronger where many larger programs recompile (experiments/e4: 13 per level for Newton-CG). Traced-mask run time against static masks was not measured here; e2 measured the norm at 2x slower at small sizes. |

Library kernels used as they are: `down_orthogonalize_tucker_supercores`, `up_orthogonalize_tt_supercores`,
`tt_left_orthogonalize(pad_masks=)`, `_ut3svd_step_pad_safe` (private), `t3_to_ut3`, `ut3_to_t3`.

Not usable as they are: the `ut3_*` orthogonalization wrappers and `ut3svd` / `ut3svd_supercores` (masks tagged HOST;
ranks, caps, step masks and the gappy-slot reordering computed with host numpy). The port is small: the T3-SVD is
`down_orthogonalize`, then `right_orthogonalize`, then the library's pass, and one loop gives both the step masks and
the output ranks (the library computes that recurrence twice, in `_raw_sweep_step_masks` and `compute_raw_sweep_ranks`;
I did not try the latter with traced input).

No check was weakened. Limits of what was checked: the library is the reference (its own dense results), not an
independent definition; `ut3_add` refuses legs of different sizes, so `add` of two different patterns is checked
against the sum of the dense tensors; `grad` and `vmap` run over the seven patterns that share one `shape`.

## Not done

Stacks (C); sharing; `segment`, `concatenate`, `stack`, `unstack`; boundary arguments of the chain's `inner`, `norm`,
`apply` (ones only); `probe`, `entries`, the transposes; rank adjustment, frames, tangents, manifold, fitting and
optimizers; d = 1; float32; run-time comparison of traced and static masks; today's frontend on schedule (b).
