# P4a: boundary legs under the environment model

Scripts in this folder, stack shape C = () only. `checks_legs.py` has one FAILING check (tangent-chain mask
concatenation, below); `checks.py` and `checks_frames.py` pass.

## What changed

| File | Change |
|---|---|
| `uniform.py` | `UniformT3.squash_tails`, `to_dense(shape=)`, `segment`, `concatenate`; `Masks.squash_tails`, `segment`, `concatenate` (seam masks AND) |
| `functions.py` | `add`, `grow`, `_real_slots_first` removed. `t3svd` no longer permutes anything: the first step reads the left leg's mask, the last step the right leg's |
| `frames.py` | `tangent_chain` writes the block chain `[[L, H], [0, R]]` itself, the same at every site (no library call, no roll). `retract` takes two fixed slices. `riemannian_gradient` masks the chain before `apply`, so the legs close on the marked slots |
| `checks.py` | removed the `add` and `grow` checks; the rank-deficient input is `u.masked(small)` |
| `checks_frames.py` | "tangent_chain zero off mask" became "tangent_chain off mask, beyond end blocks" |
| `demo_ladder.py` | one line: `F.grow(u, m, new_m)` to `u.masked(m)` (not one of the files named as mine) |

Block order of the chain: **the first block carries the left leg (L), the second the right leg (R)**; closed by
`(a, 0)` and `(0, b)`. This is the statement's order and the reverse of the library's `utv_to_ut3`.

The changed `checks_frames.py` assertion: the unit end core at the left holds `R[0]` in the left leg's second
block, and the one at the right holds `L[d-1]` in the right leg's first block. The old assertion (all zero off the
masks) is false for this chain; the new one zeroes those two blocks and asks for zero elsewhere.

Orthogonalizations and `frame_at` needed no change: they already left the legs alone, gaps included.
Product: skipped, the library's uniform layer has none (`*` of two uniform T3s is refused).
`demo_ladder.py` and `demo_riemannian.py` run.

## checks_legs.py

```
d=4, N=8, n=5, r=6, shape=(8, 7, 6, 8). Legs: left [1, 0, 1, 1, 0, 0], right [0, 1, 0, 0, 1, 0]. Junk off the masks on input.

    check                                                                                             value  verdict
A   segment then concatenate: tensor                                                                0.0e+00  ok
A   segment then concatenate: masks                                                                 0.0e+00  ok
A   scalar on ONE piece, joined                                                                     2.4e-16  ok
A   scalar on BOTH pieces (s^2): difference                                                         1.5e+00  ok (nonzero)
A   masked: pieces joined = whole (arrays)                                                          0.0e+00  ok
A   direct_sum: pieces joined = whole, open legs                                                    0.0e+00  ok
A   direct_sum: masks of joined pieces = masks of whole                                             0.0e+00  ok
A   RAGGED x + y: sum of pieces vs sum of wholes                                                    2.7e+00  ok (nonzero)
A   RAGGED direct_sum: sum of pieces vs direct sum of wholes                                        0.0e+00  ok
A   tangent chain: cores of pieces joined = cores of whole                                          0.0e+00  ok
A   tangent chain: slots marked at the seam after mask concatenate (whole has 10)                   0.0e+00  info
A   tangent chain: (cores, tangent_chain_masks) of pieces joined = whole, open legs                 1.0e+00  FAIL
A   tangent chain, masks [L|R] at the ends too: joined = whole under (a,0),(0,b)                    0.0e+00  ok
B   direct_sum, env (ax|ay),(bx|by) = x env x + y env y                                             1.1e-16  ok
B   direct_sum, env (a|a),(b|b) = ragged (x + y) closed (a,b)                                       1.7e-16  ok
B   direct_sum of different leg masks, one env (a|a) = x (a) + y (a)                                9.4e-17  ok
B   tangent chain closed (a,0),(0,b) = point + tangent (frontend) closed (a,b)                      1.2e-15  ok
B   tangent chain, BOTH blocks of each leg in use, closed (a,a),(b,b): difference                   2.0e-01  ok (nonzero)
B   default closing, direct_sum: ones on marked = sum of defaults                                   8.8e-17  ok
B   default closing, tangent chain: ones on marked = point + tangent closed ones                    1.8e-15  ok
B   squash_tails(a,b), closed with ones = x closed (a,b)                                            2.4e-16  ok
B   squash_tails: each leg is slot 0 only                                                           0.0e+00  ok
B   squash_tails one side, other open                                                               2.2e-16  ok
B   squash_tails WITHOUT masked first (junk on the legs): difference                                6.6e-01  ok (nonzero)
C   masked open tensor = ragged scattered into the same slots                                       0.0e+00  ok
C   down_orthogonalize: end masks                                                                   0.0e+00  ok
C   down_orthogonalize: open tensor unchanged                                                       1.1e-15  ok
C   up_orthogonalize: end masks                                                                     0.0e+00  ok
C   up_orthogonalize: open tensor unchanged                                                         1.1e-15  ok
C   left_orthogonalize: end masks                                                                   0.0e+00  ok
C   left_orthogonalize: open tensor unchanged                                                       8.4e-16  ok
C   right_orthogonalize: end masks                                                                  0.0e+00  ok
C   right_orthogonalize: open tensor unchanged                                                      9.6e-16  ok
C   t3svd (truncating): end masks                                                                   0.0e+00  ok
C   t3svd: open tensor = ragged t3svd scattered                                                     7.0e-15  ok
C   t3svd: truncation error (must truncate)                                                         5.6e-01  ok (nonzero)
C   frame_at: left[0], right[d] masks                                                               0.0e+00  ok
C   frame_at: orthonormal stores on the marked slots                                                1.3e-15  ok
C   frame_at: point from the centers, legs open = x                                                 1.6e-15  ok
C   retract: end masks                                                                              0.0e+00  ok
C   retract: widths (n, r) out                                                                      0.0e+00  ok
C   gradient: objective = dense, legs closed with ones                                              1.3e-15  ok
C   gradient: <g, v> = derivative (dense)                                                           1.1e-14  ok
D   (i) retract = ragged MANIFOLD.retract, legs open, same slots                                    6.2e-15  ok
D   (ii) extended T3 closed = x with legs open                                                      0.0e+00  ok
D   (ii) legs-as-axes truncation = prototype retract, tangent x 1                                   5.4e-15  ok
D   (ii) wide-leg MANIFOLD.retract = legs-as-axes, tangent x 1                                      8.1e-15  ok
D        size of what was truncated, / |x|, tangent x 1                                             4.2e-01  info
D   (ii) legs-as-axes truncation = prototype retract, tangent x 0.1                                 4.7e-15  ok
D   (ii) wide-leg MANIFOLD.retract = legs-as-axes, tangent x 0.1                                    4.3e-15  ok
D        size of what was truncated, / |x|, tangent x 0.1                                           8.8e-03  info
D   (ii) legs-as-axes truncation = prototype retract, tangent x 0.01                                6.0e-15  ok
D   (ii) wide-leg MANIFOLD.retract = legs-as-axes, tangent x 0.01                                   6.7e-15  ok
D        size of what was truncated, / |x|, tangent x 0.01                                          9.2e-05  info
D   (iii) retract-then-close vs close-then-truncate, / |v closed|, tangent x 1                      3.4e-01  ok (nonzero)
D   (iii) retract-then-close vs close-then-truncate, / |v closed|, tangent x 0.1                    5.7e-02  ok (nonzero)
D   (iii) retract-then-close vs close-then-truncate, / |v closed|, tangent x 0.01                   6.2e-03  ok (nonzero)
E   to_dense: error over 3 leg patterns (traces 1)                                                  0.0e+00  ok
E   down_orthogonalize: error over 3 leg patterns (traces 1)                                        1.2e-15  ok
E   up_orthogonalize: error over 3 leg patterns (traces 1)                                          1.4e-15  ok
E   left_orthogonalize: error over 3 leg patterns (traces 1)                                        1.0e-15  ok
E   right_orthogonalize: error over 3 leg patterns (traces 1)                                       1.2e-15  ok
E   t3svd: error over 3 leg patterns (traces 1)                                                     7.7e-15  ok
E   frame_at: error over 3 leg patterns (traces 1)                                                  4.6e-15  ok
E   retract: error over 3 leg patterns (traces 1)                                                   9.8e-15  ok
E   riemannian_gradient: error over 3 leg patterns (traces 1)                                       8.3e-15  ok
E   inner: error over 3 leg patterns (traces 1)                                                     8.5e-16  ok
TT ranks of the point with its legs: (3, 4, 5, 4, 2); of the closed point: (1, 3, 5, 3, 1)
wall time 45 s

FAILURES:
  A tangent chain: (cores, tangent_chain_masks) of pieces joined = whole, open legs: 1.00e+00 (expected zero)
```

## checks.py (tail)

```
3 up zero off mask                       0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00
5 grad = library grad                    0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00           -
5 grad zero off mask                     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00           -
5 vmap left: orthogonality               1.1e-15     1.4e-15     1.4e-15     1.3e-15     1.1e-15     0.0e+00     1.3e-15           -
5 vmap left: zero off mask               0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00     0.0e+00           -
5 vmap left_orthogonalize                1.1e-15     1.1e-15     1.6e-15     1.3e-15     2.1e-15     2.2e-16     1.4e-15           -
5 vmap norm                              9.8e-16     6.7e-16     8.9e-16     6.3e-16     1.5e-16     0.0e+00     6.3e-16           -

caps really truncate (uneven pattern): relative truncation error 0.24
4. traces over the 8 patterns (2 distinct static shapes): to_dense ones 2, to_dense open 2, to_dense vector 2, down 2, up 2, left 2, right 2, t3svd 2
5. traces over the 7 patterns of one shape: grad 1, vmap norm 1, vmap left_orthogonalize 1
wall time 39 s

ALL CHECKS PASSED
```

## checks_frames.py (tail)

```
1 inner = dense norm**2                           4.3e-16      0.0e+00      5.0e-16      9.8e-16      1.9e-15      2.9e-16      1.5e-15      2.3e-16
1 tangent_chain = point + tangent                 1.4e-15      2.4e-15      8.0e-16      2.0e-15      2.3e-15      3.8e-15      1.3e-15      1.1e-15
2 retract: dense = library                        7.6e-15      3.7e-15      1.0e-14      4.4e-15      1.3e-14      4.6e-15      8.1e-15      5.1e-15
2 retract: widths = library (differ)              0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
2 retract: Tucker, interior masks = library       0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
2 retract: leg slots moved by library             0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      4.0e+00
2 retract: leg slots moved by prototype           0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
3 gradient gauged                                 5.2e-16      6.4e-16      3.5e-17      1.4e-15      1.2e-15      6.2e-16      8.8e-16      1.3e-15
3 objective = dense                               5.9e-16      3.8e-15      0.0e+00      1.1e-15      1.4e-15      1.0e-14      1.7e-16      1.5e-16
3 <grad, v> = derivative (dense)                  1.5e-15      6.9e-15      1.3e-15      7.6e-15      4.9e-15      1.1e-14      9.8e-16      1.0e-14
3 |grad|: inner = dense                           7.1e-16      2.5e-16      4.2e-16      1.2e-15      8.5e-16      6.1e-16      1.3e-15      4.0e-16
3 grad: dense = library                           3.3e-15      2.1e-15      4.0e-16      3.9e-15      4.5e-15      1.0e-14      7.8e-01      2.4e-15
3 grad: norm = library                            5.0e-16      4.7e-16      0.0e+00      0.0e+00      4.0e-15      8.6e-15      1.1e-01      1.0e-15
3 descent: (f_new - f)/(t |g|^2)                 -1.0e+00     -1.0e+00     -1.0e+00     -1.0e+00     -1.0e+00     -1.0e+00     -9.1e-01     -1.0e+00
5 tangent_chain off mask, beyond end blocks       0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
5 retract zero off mask                           0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
5 gradient zero off mask                          0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00

4. traces over the 8 patterns: frame_at 1, tangent_chain 1, inner 1, retract 1, riemannian_gradient 1
wall time 18 s

ALL CHECKS PASSED
```

("leg slots moved by library" on `gappy` is today's `utv_retract`; the `rank-defic.` gradient differences are
informational, as before.)

## What had to change

In the prototype: the internal permute-and-restore of `t3svd`, the roll in `tangent_chain`, the shared-leg `add`.

In the library (under `t3toolbox/`), every place that moves, gathers or special-cases leg slots:

| Where | What it does with leg slots |
|---|---|
| `backend/algebra/ut3_masking.py:159` `_real_slots_first` | moves real slots of every edge, legs included, to the front |
| `backend/algebra/ut3_svd.py:123` (`ut3svd`), `:230` (`ut3_rank_adjustment_sweep`) | call it, so results have prefix legs; docstrings at `ut3_svd.py:117` and `uniform_tucker_tensor_train.py:2026` say so |
| `backend/algebra/utv_operations.py` `utv_retract` (from `:445`) | returns prefix legs, through `ut3svd`; `utv_to_ut3` (`:257`) orders the blocks `[R|L]` (a fixed rule, not a move) |
| `backend/optimization/fitting.py:1880` `uniform_minimal` | calls `_real_slots_first` |
| `backend/algebra/uniform_augmented_frames.py:386-387`, `:1022-1023` | real slots first on frame stores and centers, end bonds included (the first puts them back) |
| `backend/algebra/ut3_masking.py:109`, `:130` `ut3_end_slots`, `ut3_boundary_vector` | a closing vector has the leg's real length and is scattered into the marked slots in order: the k-th entry is not component k. Read at `ut3_conversions.py:135-147` (open legs are gathered), `ut3_linalg.py:399-408`, `ut3_operations.py:110`, `ufv_operations.py:377`, `utv_operations.py:1303`, `sampling_variables.py:1676, 1715, 1757, 1872` |
| `backend/algebra/ut3_linalg.py:365` `ut3_zipper_boundary` | pairs the k-th real slot of one operand with the k-th of the other |
| `backend/algebra/ut3_linalg.py:131` `ut3_add`, `:285` `ut3_sum_stack` | the shared-leg sum (`_share_boundary_legs`, `:343`), real slot by real slot |
| `backend/algebra/ut3_operations.py:114-116`, `ufv_operations.py:382-384` | a closed leg is one slot, slot 0 (this one the model keeps) |
| `backend/algebra/ut3_operations.py:400`, `ufv_operations.py:495` | concatenate refuses seam masks that differ (the statement: AND, no refusal) |
| `docs/boundary_legs.md`, "The uniform layer" (from line 375), and line 232 | describes all of the above as the rule |

Already right: `ufv_conversions.py:130` (`ends=False`) keeps the legs of a uniform frame.

## Where the model strains

| Point | What was found |
|---|---|
| **The tangent chain's end masks are a closing, not a set of slots in use. They do not cut.** | A piece's right end mask marks block 2, the next piece's left end mask marks block 1, and the AND at the seam marks nothing: the joined chain is zero (the FAILING row). The cores join exactly. With `[L|R]` marked at every bond, ends included, masks cut and join too, but then the default closing is wrong (it adds the L-chain and the R-chain to the shifted tensor), and the caller has to give `(a,0)`, `(0,b)`. One mask cannot do both. |
| The same from the other side | The chain holds nonzeros off `tangent_chain_masks` (`R[0]`, `L[d-1]`), so a bare `tangent_chain(...).to_dense()` or `.apply` closes all slots and is not the shifted tensor. Every user of the chain must mask it or pass `(a,0)`, `(0,b)`. |
| Ways out (not built; yours to choose) | (1) End masks mark both blocks and `tangent_chain` zeroes what `(a,0)`, `(0,b)` would discard, i.e. its end cores are `[L, H]` and `[H; R]` in r-wide-times-2 arrays. Then ones-on-marked is right and cutting works, but a piece is then not "the same rule at every site": the chain's ends and a cut are treated differently. (2) Keep the specified masks and say a tangent chain is cut at the level of the frame and coordinates, not of the chain. (3) Keep `[L|R]` masks and give the tangent chain no default closing: the caller supplies `(a,0)`, `(0,b)`. (3) fits "if there are ambiguities we make the user tell us". |
| Cutting a tangent | The point's `Hc[d-1]` belongs to the last piece only. A piece cut at bond k must be built with `Hc = 0` unless it holds site d-1: the point-plus-tangent is not a per-piece rule. The tangent alone (all `Hc` zero) is. |
| Scalar multiple | It is not a per-piece operation: the number goes on one piece. Both gives s^2. "Legs follow the operation's algebra" has no content here, but the cutting test as worded would fail a scalar. |
| Closing before or after | `x.squash_tails(a, b)` on a bare chain contracts whatever is in the unmarked slots. With masks the call is `x.masked(m).squash_tails(a, b)` with `m.squash_tails()`. Sentence 4 covers this; it is easy to get wrong (0.66 relative error in the check). |
| Retraction | No environment: confirmed against the ragged retraction and against the legs made into modes, to roundoff at all three sizes. Closing does not commute: the difference relative to the tangent falls in proportion to the tangent (second order in all), although closing lowers the point's ranks here, (3,4,5,4,2) to (1,3,5,3,1). |

What a caller does to the closing vectors after each operation:

| Operation | Closing vectors of the result | Default (ones on marked) right? |
|---|---|---|
| scalar, `masked`, orthogonalizations, `t3svd`, frame, retraction | unchanged | yes |
| `reverse` | swapped | yes |
| `segment` | the caller's at the outer end; at the cut, the neighbour's message | no at the cut: it sums over the bond |
| `concatenate` | the outer ones of each piece | yes |
| `direct_sum` | joined end to end | yes |
| tangent chain | `(a, 0)` left, `(0, b)` right | yes, with `tangent_chain_masks`; wrong with anything else |
| `squash_tails` | ones (slot 0) | yes |

## Not done

- Stacks C and K, shared factors, product.
- No `masked` on centers or coordinates beyond `FrameMasks.masked`; no `segment` for `UniformFrame` / `FrameMasks` (the check slices the arrays itself).
- `concatenate` requires equal widths; it does not pad.
- `augment.py`, `checks_augment.py` not run or touched.
