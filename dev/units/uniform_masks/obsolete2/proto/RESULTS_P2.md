# Prototype P2 results: the tangent layer over the unbundled uniform T3

Files: `frames.py` (UniformFrame, FrameMasks, frame_at, tangent_chain, retract, riemannian_gradient, inner),
`checks_frames.py`, `demo_riemannian.py`. `uniform.py` and `functions.py` of P1 are imported and unchanged.
C = K = (), one marked slot on each boundary leg, d >= 2. Nothing under the library was modified.

## checks_frames.py

```
d=4, N=9, n=5, r=6, shape=(9, 7, 8, 9), C=K=(), W=40. Junk off the masks on input.

  plain        tucker (3, 3, 3, 3)  tt (1, 3, 3, 3, 1)
  uneven       tucker (2, 4, 3, 4)  tt (1, 2, 5, 4, 1)
  rank 1       tucker (1, 1, 1, 1)  tt (1, 1, 1, 1, 1)
  max minimal  tucker (5, 5, 5, 5)  tt (1, 5, 6, 5, 1)
  non-minimal  tucker (5, 2, 5, 3)  tt (1, 2, 6, 2, 1)
  full         tucker (5, 5, 5, 5)  tt (1, 6, 6, 6, 1)
  rank-defic.  tucker (4, 4, 4, 4)  tt (1, 4, 4, 4, 1)
  gappy        tucker (3, 4, 2, 3)  tt (1, 3, 4, 3, 1)

check                                               plain       uneven       rank 1  max minimal  non-minimal         full  rank-defic.        gappy
1 down orthonormal                                1.3e-15      1.0e-15      2.2e-16      1.3e-15      1.3e-15      1.8e-15      7.8e-16      1.6e-15
1 up orthonormal                                  8.9e-16      1.4e-15      0.0e+00      1.1e-15      7.8e-16      1.2e-15      1.3e-15      1.3e-15
1 left orthonormal                                1.2e-15      1.2e-15      0.0e+00      1.2e-15      1.1e-15      1.7e-15      6.7e-16      6.7e-16
1 right orthonormal                               8.9e-16      8.9e-16      0.0e+00      1.1e-15      7.4e-16      1.8e-15      5.6e-16      7.2e-16
1 frame zero off mask (exact)                     0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
1 centers zero off mask (exact)                   0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
1 masks = library (count of differences)          0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
1 frame - library, entrywise (info)               2.3e-15      5.9e-15      5.6e-17      7.4e-15      2.0e+00      2.2e-14      2.0e+00      6.1e-15
1 |frame| = |library|, entrywise                  2.3e-15      5.9e-15      5.6e-17      7.4e-15      3.7e-15      2.2e-14      1.0e+00      6.1e-15
1 all 2d representations = point                  2.3e-15      2.8e-15      7.4e-16      2.4e-15      2.7e-15      4.8e-15      3.7e-15      1.6e-15
1 tangent_chain at zero = point                   1.4e-15      2.4e-15      7.1e-16      2.1e-15      2.5e-15      4.1e-15      1.3e-15      1.1e-15
1 inner = dense norm**2                           4.3e-16      0.0e+00      5.0e-16      9.8e-16      1.9e-15      2.9e-16      1.5e-15      2.3e-16
1 tangent_chain = point + tangent                 1.4e-15      2.4e-15      8.0e-16      2.0e-15      2.3e-15      3.8e-15      1.3e-15      1.1e-15
2 retract: dense = library                        2.3e-15      2.5e-15      0.0e+00      2.8e-15      1.9e-15      3.2e-15      3.8e-15      3.9e-15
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
5 tangent_chain zero off mask                     0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
5 retract zero off mask                           0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
5 gradient zero off mask                          0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00

4. traces over the 8 patterns: frame_at 1, tangent_chain 1, inner 1, retract 1, riemannian_gradient 1
wall time 22 s

ALL CHECKS PASSED
```

## demo_riemannian.py

```
f = 0.5 sum((x.apply(ww) - b)**2); f at x = 0 is 7.488e-01. 30 steps per level, widths n = r = 8.

Schedule (a): all ranks 1..4
level asked n / r       after n / r       compiles of step  wall s    f start      f end     alpha
1     1111 / 11111      1111 / 11111             5       1    6.75  7.488e-01  5.173e-01  1.60e+01
2     2222 / 12221      2222 / 12221             0       0    0.67  5.173e-01  3.330e-01  1.60e+01
3     3333 / 13331      3333 / 13331             0       0    0.69  3.330e-01  1.801e-01  1.60e+01
4     4444 / 14441      4444 / 14441             0       0    0.69  1.801e-01  5.819e-02  8.00e+00
total: 5 compilations, 8.8 s

Schedule (b): from ranks 2, one edge raised by one, ten times (the same step function)
level asked n / r       after n / r       compiles of step  wall s    f start      f end     alpha
1     2222 / 12221      2222 / 12221             0       0    0.61  7.502e-01  3.821e-01  1.60e+01
2     3222 / 12221      3222 / 12221             0       0    0.65  3.821e-01  3.656e-01  1.60e+01
3     3222 / 13221      3222 / 13221             0       0    0.67  3.656e-01  2.821e-01  8.00e+00
4     3322 / 13221      3322 / 13221             0       0    0.65  2.821e-01  3.204e-02  1.60e+01
5     3322 / 13321      3322 / 13321             0       0    0.69  3.204e-02  1.285e-02  1.60e+01
6     3332 / 13321      3332 / 13321             0       0    0.69  1.285e-02  6.240e-04  1.60e+01
7     3332 / 13331      3332 / 13331             0       0    0.69  6.240e-04  4.340e-04  1.60e+01
8     3333 / 13331      3333 / 13331             0       0    0.65  4.340e-04  2.787e-05  1.60e+01
9     3333 / 14331      3333 / 13331             0       0    0.65  2.787e-05  2.722e-05  1.60e+01
10    4333 / 14331      4333 / 14331             0       0    0.68  2.722e-05  2.405e-05  1.60e+01
11    4333 / 14431      4333 / 14431             0       0    0.67  2.405e-05  1.455e-05  3.20e+01
total: 0 compilations, 7.3 s

Ranks 3 from a full-rank random start, 5 steps of the fixed length 1.000e+00
step            f, prototype    f, library frontend   relative
0      8.533206308066420e-01  8.533206308066420e-01    0.0e+00
1      8.305153310900443e-01  8.305153310900447e-01    5.3e-16
2      8.102963655425793e-01  8.102963655425794e-01    1.4e-16
3      7.922011987202091e-01  7.922011987202094e-01    4.2e-16
4      7.760881829181712e-01  7.760881829181709e-01    2.9e-16
5      7.614044312974125e-01  7.614044312974123e-01    2.9e-16
```

## What did not work or surprised me

| # | Finding | Consequence |
|---|---|---|
| 1 | The library's `utv_to_ut3` orders a doubled bond `[right | left]`, so the left leg lands in the second half (slot `r`), against the statement's "first r slots". | `tangent_chain` rolls the left leg of core 0 by `r`. A port would reorder bond 0 in the construction, or the statement would have to allow the leg elsewhere. |
| 2 | The library's uniform retraction does not keep gappy leg slots: on the `gappy` pattern (leg slots 2 and 4) its output leg masks differ from the input's in 4 entries. The prototype's keep them. | The statement's rule (a function that keeps the legs keeps their slots) is a change to today's `ut3svd`. The dense tensors agree, because each side closes with its own mask. |
| 3 | The retraction keeps a Tucker rank above minimal but drops a TT rank above `r_left * n`. In schedule (b) levels 2 (`3222 / 12221`) stays non-minimal, while level 9 asks `14331` and gets `13331`. | With "a rank increase is `u.masked(m)` with wider masks", a raise the point cannot hold is lost at the first step, without a message. A single edge next to an end of the chain cannot be raised alone and stay minimal (`n[0] = r[1]`). |
| 4 | A frame is not determined by (u, m): basis vectors are fixed up to sign, and at a rank-deficient point the completions are arbitrary. On the non-minimal pattern the signs differ from the library's (under jit; an eager run matched), with equal absolute values. | Entrywise equality with the library was dropped as a test (it was my addition, not asked for) and is printed as information; `|frame| = |library|` is tested instead, except at the rank-deficient point. Coordinates are only meaningful with the frame that made them. |
| 5 | At the rank-deficient point the gradient differs from the library's (0.78 relative in the dense tensor, 0.11 in norm): the two completions span different tangent directions. | Expected at a point where the manifold is not smooth; only validity is checked there (gauged, zero off mask, `<grad, v>` equal to the dense derivative on the prototype's own tangent space, descent). |
| 6 | The frame side cannot use the library's wrappers with traced masks. | Ported to jax.numpy: the orthogonal-representation rank recurrence, `_tt_left_sweep_pad_masks`, `fv_conversions._end_core` (it branches on host masks: `np.cumsum`, `np.all(size_one)`; the port computes both branches and selects), and the sweep's order of steps. |
| 7 | Masks were needed in the gradient: the derivative of the misfit with respect to the coordinates is nonzero on unmarked leg slots (the statement's known catch). | `fm.masked` on the way out. The order of masking and gauge projection does not matter here since the frame is zero off its masks; the code masks on both sides of the projection. |
| 8 | No masks were needed for `tangent_chain` (it is the library's `utv_to_ut3` with all-true masks, constants), and no final masking of `frame_at`'s output: every store and center is exactly zero off its mask. | As the statement says. |

Library kernels used as they are: `down_orthogonalize_tucker_supercores`, `up_orthogonalize_tt_supercores`,
`tt_left_orthogonalize(pad_masks=)`, `tt_right_orthogonalize(pad_masks=, return_coordinate_cores=True)`,
`linalg.pad_safe_svd`, `ufv_frame_widths`, `utv_to_ut3` and `utv_orthogonal_gauge_projection` (both with all-true
host masks), and through P1's `t3svd` the private `_ut3svd_step_pad_safe`.

Check 2 runs the library's `utv_retract` on the prototype's own frame arrays (with host masks), so that both sides
read the same coordinates. The library's own base point enters in the check 3 comparisons and in the 5-step run.
The demo's fixed-step comparison is one start and 5 steps.

## Not done

Stacks (C, K); sharing; corewise geometry; regularizers; d = 1 (`frame_at` assumes d >= 2); legs with more or less than
one marked slot (`_end_core` carries a branch for wider legs that no check exercises); tangents' `to_dense`, sampling
and transposes as functions of their own (the gradient uses `jax.grad` of the chain's `apply`); transport;
`newton_cg` and the Gauss-Newton product; float32; run time against today's static-mask path.
