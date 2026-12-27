# Prototype P4b: rank continuation on the unbundled uniform layer

Files: `continuation.py`, `checks_continuation.py`, `demo_continuation.py` (outputs beside them in `*_out.txt`).
The other files of this folder are imported and unchanged. Nothing under the library was modified. C = () only.
Names are placeholders.

## The loop a user writes

(`fit` is the user's optimizer, `report` is printing; `RUNG = 4`, `TOP_RANK = 6`. The first run used
`rule = dict(tau=1.0, max_grow=1)`.)

```python
    def continuation(u, m, fit, report, rule):
        for level in range(MAX_LEVELS):
            asked = m
            u, m = fit(u, m)
            tucker, tt = continuation_ranks(u, m, **rule)                 # the library's rule on the edge spectra
            report(level, asked, u, m, tucker, tt)
            u = u.masked(m)                                               # outside m is junk; zero it before m grows
            width = RUNG * int(np.ceil(max(*tucker, *tt) / RUNG))         # the ladder: 4, 8, ...
            if width > u.n:
                u, m = widened(u, n=width, r=width), widened_masks(m, n=width, r=width)
            new_m = with_ranks(m, tucker, tt)
            if np.array_equal(new_m.tucker_ranks(), m.tucker_ranks()) and np.array_equal(new_m.tt_ranks(), m.tt_ranks()):
                break                                                     # nothing to grow
            if u.n == 8 and min(*m.tucker_ranks(), *m.tt_ranks()[1:-1]) >= TOP_RANK:
                break
            m = new_m
        return u, m
```

## The four tools

| Step | Call | Traced masks | Notes |
|---|---|---|---|
| choose ranks | `continuation_ranks(u, m, tau=, n_chunk=, max_grow=, kappa_guard=)` | host | `edge_singular_values(u, m)` is the traced half; `cut_spectra(u, m)` gives the spectra at their real lengths for inspection. The rule is the library's `compute_continuation_ranks`, unchanged |
| wider arrays | `widened(u, n=, r=)`, `widened_masks(m, n=, r=)` | yes | zeros, unmarked, on every edge including the legs; refuses to shrink |
| higher ranks | `with_ranks(m, tucker_ranks, tt_ranks)` | yes | an edge gains its **lowest unmarked slots** (a gap is filled first); **never unmarks**; end masks untouched, `tt_ranks[0]`, `tt_ranks[d]` not read; raises, naming `widened`, where concrete and a rank exceeds its width |
| same T3 there | `u.masked(m)`, then use the new masks | yes | no `embedded` function: it would be one call, and did not earn a name |

## Checks

```
a. continuation_ranks against TuckerTensorTrain.continuation_ranks (count of settings that differ)
  continuation_ranks, seed 0                           plain            0.0e+00
  continuation_ranks, seed 10                          plain            0.0e+00
  continuation_ranks, seed 1                           uneven           0.0e+00
  continuation_ranks, seed 11                          uneven           0.0e+00
  continuation_ranks, seed 2                           rank 1           0.0e+00
  continuation_ranks, seed 12                          rank 1           0.0e+00
  continuation_ranks, seed 3                           non-minimal      0.0e+00
  continuation_ranks, seed 13                          non-minimal      0.0e+00
  continuation_ranks, seed 4                           full             0.0e+00
  continuation_ranks, seed 14                          full             0.0e+00
  continuation_ranks, seed 5                           gappy            0.0e+00
  continuation_ranks, seed 15                          gappy            0.0e+00
  continuation_ranks, seed 6                           wide legs        0.0e+00
  continuation_ranks, seed 16                          wide legs        0.0e+00
  cases where the library said stop (at least one)                      0.0e+00
     (the library returned the ranks unchanged 12 times)

b. edge_singular_values against the library t3svd (worst relative error; values past the ranks are exact 0)
  edge_singular_values                                 plain            1.5e-15
    zero past the library ranks                        plain            0.0e+00
  edge_singular_values                                 uneven           1.2e-15
    zero past the library ranks                        uneven           0.0e+00
  edge_singular_values                                 rank 1           6.2e-16
    zero past the library ranks                        rank 1           0.0e+00
  edge_singular_values                                 non-minimal      3.2e-15
    zero past the library ranks                        non-minimal      0.0e+00
  edge_singular_values                                 full             8.8e-15
    zero past the library ranks                        full             0.0e+00
  edge_singular_values                                 gappy            6.2e-15
    zero past the library ranks                        gappy            0.0e+00
  edge_singular_values                                 wide legs        1.7e-15
    zero past the library ranks                        wide legs        0.0e+00

c. widened and with_ranks
  with_ranks: tensor kept                              plain            0.0e+00
  with_ranks: end masks changed                        plain            0.0e+00
  with_ranks: counts not the target                    plain            0.0e+00
  with_ranks: old slot lost                            plain            0.0e+00
  with_ranks: asked lower, changed                     plain            0.0e+00
  widened: tensor kept (new leg slots 0)               plain            0.0e+00
  widened then cut = identity                          plain            0.0e+00
  with_ranks: tensor kept                              uneven           0.0e+00
  with_ranks: end masks changed                        uneven           0.0e+00
  with_ranks: counts not the target                    uneven           0.0e+00
  with_ranks: old slot lost                            uneven           0.0e+00
  with_ranks: asked lower, changed                     uneven           0.0e+00
  widened: tensor kept (new leg slots 0)               uneven           0.0e+00
  widened then cut = identity                          uneven           0.0e+00
  with_ranks: tensor kept                              rank 1           0.0e+00
  with_ranks: end masks changed                        rank 1           0.0e+00
  with_ranks: counts not the target                    rank 1           0.0e+00
  with_ranks: old slot lost                            rank 1           0.0e+00
  with_ranks: asked lower, changed                     rank 1           0.0e+00
  widened: tensor kept (new leg slots 0)               rank 1           0.0e+00
  widened then cut = identity                          rank 1           0.0e+00
  with_ranks: tensor kept                              non-minimal      0.0e+00
  with_ranks: end masks changed                        non-minimal      0.0e+00
  with_ranks: counts not the target                    non-minimal      0.0e+00
  with_ranks: old slot lost                            non-minimal      0.0e+00
  with_ranks: asked lower, changed                     non-minimal      0.0e+00
  widened: tensor kept (new leg slots 0)               non-minimal      0.0e+00
  widened then cut = identity                          non-minimal      0.0e+00
  with_ranks: tensor kept                              full             0.0e+00
  with_ranks: end masks changed                        full             0.0e+00
  with_ranks: counts not the target                    full             0.0e+00
  with_ranks: old slot lost                            full             0.0e+00
  with_ranks: asked lower, changed                     full             0.0e+00
  widened: tensor kept (new leg slots 0)               full             3.1e-14
  widened then cut = identity                          full             0.0e+00
  with_ranks: tensor kept                              gappy            0.0e+00
  with_ranks: end masks changed                        gappy            0.0e+00
  with_ranks: counts not the target                    gappy            0.0e+00
  with_ranks: old slot lost                            gappy            0.0e+00
  with_ranks: asked lower, changed                     gappy            0.0e+00
  widened: tensor kept (new leg slots 0)               gappy            0.0e+00
  widened then cut = identity                          gappy            0.0e+00
  with_ranks: tensor kept                              wide legs        0.0e+00
  with_ranks: end masks changed                        wide legs        0.0e+00
  with_ranks: counts not the target                    wide legs        0.0e+00
  with_ranks: old slot lost                            wide legs        0.0e+00
  with_ranks: asked lower, changed                     wide legs        0.0e+00
  widened: tensor kept (new leg slots 0)               wide legs        0.0e+00
  widened then cut = identity                          wide legs        0.0e+00
  rank above its width raises, naming widened          plain            0.0e+00

d. traces over the rank patterns at two widths (one trace per input width is expected)
  traces of edge_singular_values                                        0.0e+00
     edge_singular_values: 2 traces over 7 rank patterns at each of 2 widths
  traces of with_ranks                                                  0.0e+00
     with_ranks: 2 traces over 7 rank patterns at each of 2 widths
  traces of widened + widened_masks                                     0.0e+00
     widened + widened_masks: 2 traces over 7 rank patterns at each of 2 widths

wall time 12 s

ALL CHECKS PASSED
```

## Demo

```
f = 0.5 sum((x.apply(ww) - b)**2); f at x = 0 is 7.488e-01.
Columns: n / r = Tucker ranks / interior TT ranks after the level's fit; chosen = the edge the rule then raises;
LOWER = the fit returned lower ranks than asked; comp = XLA compilations in the level.

UNIFORM (prototype), masks traced, rule {'tau': 1.0, 'max_grow': 1}; 40 descent steps per level
lvl n / r        widths chosen           comp of step wall s      f end   rel err   condition numbers: Tucker n0..n3 | TT r1..r3
1   1111/111     4      7 edges             2       1   7.07  2.985e-02 2.372e-01   1.0e+00 1.0e+00 1.0e+00 1.0e+00 | 1.0e+00 1.0e+00 1.0e+00
2   2222/222     4      r2                  0       0   0.34  1.338e-03 5.391e-02   7.3e+00 7.2e+00 7.3e+00 7.3e+00 | 7.3e+00 6.5e+00 7.3e+00
3   2222/232     4      n1                  0       0   0.33  1.228e-03 5.256e-02   7.3e+00 7.1e+00 7.3e+00 7.3e+00 | 7.3e+00 7.9e+01 7.3e+00
4   2322/232     4      n2                  0       0   0.33  1.045e-03 4.900e-02   7.3e+00 6.2e+01 7.4e+00 7.2e+00 | 7.3e+00 6.1e+01 7.2e+00
5   2332/232     4      n2                  0       0   0.35  6.899e-04 4.239e-02   7.1e+00 4.8e+01 4.2e+01 7.1e+00 | 7.1e+00 4.5e+01 7.1e+00
6   2342/232     4      r2                  0       0   0.33  6.597e-04 4.317e-02   7.0e+00 4.8e+01 1.3e+02 7.1e+00 | 7.0e+00 4.5e+01 7.1e+00
7   2342/242     4      n1                  0       0   0.33  6.385e-04 4.383e-02   7.0e+00 4.6e+01 1.0e+02 7.1e+00 | 7.0e+00 1.4e+02 7.1e+00
8   2442/242     4      n2                  0       0   0.33  5.957e-04 4.536e-02   7.1e+00 1.2e+02 8.0e+01 7.1e+00 | 7.1e+00 9.0e+01 7.1e+00
9   2452/242     8      r2                  4       1   7.83  5.569e-04 4.686e-02   7.0e+00 9.6e+01 1.1e+02 7.2e+00 | 7.0e+00 7.9e+01 7.2e+00
10  2452/252     8      n1                  2       0   1.03  5.351e-04 4.809e-02   7.0e+00 8.1e+01 9.9e+01 7.2e+00 | 7.0e+00 1.3e+02 7.2e+00
11  2552/252     8      n2                  0       0   0.95  5.040e-04 5.015e-02   7.0e+00 1.2e+02 9.5e+01 7.2e+00 | 7.0e+00 1.0e+02 7.2e+00
12  2562/252     8      r2                  0       0   0.91  4.656e-04 5.166e-02   7.0e+00 1.1e+02 1.1e+02 7.2e+00 | 7.0e+00 8.0e+01 7.2e+00
13  2562/262     8      n1                  0       0   0.91  4.488e-04 5.281e-02   7.0e+00 9.7e+01 1.0e+02 7.2e+00 | 7.0e+00 1.7e+02 7.2e+00
14  2662/262     8      n2                  0       0   0.94  4.169e-04 5.469e-02   7.0e+00 1.3e+02 9.1e+01 7.2e+00 | 7.0e+00 1.1e+02 7.2e+00
total: 8 compilations, 22.0 s
  compiled at level 1: jit(step), jit(_spectra)
  compiled at level 9: jit(_pad), jit(_pad), jit(step), jit(_spectra)
  compiled at level 10: jit(less), jit(greater_equal)

RAGGED (today's library), frontend on numpy, no jit; the same start, rule and 40 steps per level
lvl n / r        widths chosen           comp of step wall s      f end   rel err   condition numbers: Tucker n0..n3 | TT r1..r3
1   1111/111     ranks  7 edges             3       0   0.61  2.985e-02 2.372e-01   1.0e+00 1.0e+00 1.0e+00 1.0e+00 | 1.0e+00 1.0e+00 1.0e+00
2   2222/222     ranks  r2                  0       0   0.59  1.340e-03 5.367e-02   7.3e+00 7.2e+00 7.3e+00 7.3e+00 | 7.3e+00 6.5e+00 7.3e+00
3   2222/232     ranks  n1                  0       0   0.58  1.228e-03 5.255e-02   7.3e+00 7.1e+00 7.3e+00 7.3e+00 | 7.3e+00 7.9e+01 7.3e+00
4   2322/232     ranks  n2                  0       0   0.59  1.045e-03 4.901e-02   7.3e+00 6.2e+01 7.4e+00 7.2e+00 | 7.3e+00 6.2e+01 7.2e+00
5   2332/232     ranks  n2                  0       0   0.60  6.899e-04 4.239e-02   7.1e+00 4.8e+01 4.2e+01 7.1e+00 | 7.1e+00 4.5e+01 7.1e+00
6   2342/232     ranks  r2                  0       0   0.61  6.584e-04 4.321e-02   7.0e+00 4.9e+01 1.2e+02 7.1e+00 | 7.0e+00 4.5e+01 7.1e+00
7   2342/242     ranks  n1                  0       0   0.59  6.456e-04 4.389e-02   7.0e+00 4.9e+01 1.0e+02 7.1e+00 | 7.0e+00 2.0e+02 7.1e+00
8   2442/242     ranks  n1                  0       0   0.61  5.732e-04 4.612e-02   6.9e+00 7.4e+01 8.3e+01 7.1e+00 | 6.9e+00 8.8e+01 7.1e+00
9   2542/242     ranks  r2                  0       0   0.62  5.570e-04 4.694e-02   7.0e+00 1.9e+02 7.7e+01 7.1e+00 | 7.0e+00 7.6e+01 7.1e+00
10  2542/252     ranks  n2                  0       0   0.68  5.204e-04 4.845e-02   7.0e+00 1.0e+02 6.5e+01 7.1e+00 | 7.0e+00 9.7e+01 7.1e+00
11  2552/252     ranks  r2                  0       0   0.63  4.933e-04 5.038e-02   7.0e+00 9.5e+01 1.0e+02 7.1e+00 | 7.0e+00 8.5e+01 7.1e+00
12  2552/262     ranks  n2                  0       0   0.63  4.736e-04 5.119e-02   7.0e+00 8.5e+01 8.5e+01 7.1e+00 | 7.0e+00 1.6e+02 7.1e+00
13  2562/262     ranks  n1                  0       0   0.64  4.431e-04 5.217e-02   6.9e+00 7.9e+01 1.1e+02 7.0e+00 | 6.9e+00 1.2e+02 7.0e+00
14  2662/262     ranks  r2                  0       0   0.65  4.114e-04 5.420e-02   6.9e+00 1.1e+02 9.1e+01 7.0e+00 | 6.9e+00 8.5e+01 7.0e+00
total: 3 compilations, 8.6 s

RAGGED (today's library), frontend step under jax.jit; the same start, rule and 40 steps per level
lvl n / r        widths chosen           comp of step wall s      f end   rel err   condition numbers: Tucker n0..n3 | TT r1..r3
1   1111/111     ranks  7 edges             3       1   1.17  2.985e-02 2.372e-01   1.0e+00 1.0e+00 1.0e+00 1.0e+00 | 1.0e+00 1.0e+00 1.0e+00
2   2222/222     ranks  r2                  5       1   1.41  1.340e-03 5.367e-02   7.3e+00 7.2e+00 7.3e+00 7.3e+00 | 7.3e+00 6.5e+00 7.3e+00
3   2222/232     ranks  n1                  3       1   1.56  1.228e-03 5.255e-02   7.3e+00 7.1e+00 7.3e+00 7.3e+00 | 7.3e+00 7.9e+01 7.3e+00
4   2322/232     ranks  n2                  3       1   1.59  1.045e-03 4.900e-02   7.3e+00 6.2e+01 7.4e+00 7.2e+00 | 7.3e+00 6.1e+01 7.2e+00
5   2332/232     ranks  n2                  2       1   1.61  6.899e-04 4.238e-02   7.1e+00 4.8e+01 4.2e+01 7.1e+00 | 7.1e+00 4.5e+01 7.1e+00
6   2342/232     ranks  r2                  3       1   1.71  6.691e-04 4.302e-02   7.0e+00 4.6e+01 1.5e+02 7.1e+00 | 7.0e+00 4.4e+01 7.1e+00
7   2342/242     ranks  n1                  3       1   1.73  6.436e-04 4.455e-02   7.0e+00 4.6e+01 9.0e+01 7.1e+00 | 7.0e+00 1.2e+02 7.1e+00
8   2442/242     ranks  n2                  2       1   2.31  5.953e-04 4.591e-02   7.0e+00 8.7e+01 7.5e+01 7.0e+00 | 7.0e+00 8.4e+01 7.0e+00
9   2452/242     ranks  n1                  3       1   1.98  5.471e-04 4.832e-02   6.9e+00 6.3e+01 8.5e+01 7.0e+00 | 6.9e+00 6.5e+01 7.0e+00
10  2552/242     ranks  r2                  2       1   1.84  5.161e-04 4.952e-02   6.9e+00 1.6e+02 8.0e+01 7.0e+00 | 6.9e+00 6.5e+01 7.0e+00
11  2552/252     ranks  n2                  3       1   1.95  4.774e-04 5.048e-02   7.0e+00 1.1e+02 8.0e+01 7.1e+00 | 7.0e+00 9.7e+01 7.1e+00
12  2562/252     ranks  r2                  3       1   2.06  4.545e-04 5.265e-02   7.0e+00 8.0e+01 2.2e+02 7.1e+00 | 7.0e+00 7.3e+01 7.1e+00
13  2562/262     ranks  n1                  3       1   2.01  4.185e-04 5.402e-02   7.0e+00 6.7e+01 1.9e+02 7.1e+00 | 7.0e+00 1.2e+02 7.1e+00
14  2662/262     ranks  r2                  2       1   1.90  3.951e-04 5.525e-02   7.0e+00 1.6e+02 1.7e+02 7.0e+00 | 7.0e+00 8.9e+01 7.0e+00
total: 40 compilations, 24.8 s

UNIFORM (prototype), masks traced, rule {'tau': 3.0}; 40 descent steps per level
lvl n / r        widths chosen           comp of step wall s      f end   rel err   condition numbers: Tucker n0..n3 | TT r1..r3
1   1111/111     4      7 edges             0       0   0.36  2.985e-02 2.372e-01   1.0e+00 1.0e+00 1.0e+00 1.0e+00 | 1.0e+00 1.0e+00 1.0e+00
2   2222/222     4      7 edges             0       0   0.34  1.338e-03 5.391e-02   7.3e+00 7.2e+00 7.3e+00 7.3e+00 | 7.3e+00 6.5e+00 7.3e+00
3   3333/333     4      7 edges             0       0   0.36  2.785e-05 9.828e-03   4.0e+01 4.1e+01 4.1e+01 4.0e+01 | 4.0e+01 3.2e+01 4.0e+01
4   4444/444     4      7 edges             0       0   0.36  1.756e-06 3.609e-03   4.1e+02 4.0e+02 3.3e+02 3.5e+02 | 4.1e+02 2.7e+02 3.5e+02
5   5555/555     8      7 edges             0       0   0.95  1.644e-07 1.850e-03   2.3e+03 2.7e+03 2.7e+03 2.4e+03 | 2.3e+03 1.9e+03 2.4e+03
6   6666/666     8      7 edges             0       0   1.00  3.647e-08 1.586e-03   4.9e+03 4.7e+03 5.1e+03 5.2e+03 | 4.9e+03 4.3e+03 5.2e+03
total: 0 compilations, 3.4 s
```

## How it reads

| | |
|---|---|
| Easy | The loop is choose, widen if needed, mark. Nothing is converted to ragged, and between widenings nothing recompiles. `continuation_ranks` needs no knowledge of masks or widths from the caller. |
| Awkward: `u = u.masked(m)` | It must come before `m` grows (and before `widened`), or junk in the newly marked slots joins the T3. In this loop the retraction already returns zeros off its mask, so it is a no-op here and a missing line would go unnoticed until someone fits with another method. |
| Awkward: two objects | Widening is two calls, `widened` and `widened_masks`, always with the same `n`, `r`. |
| Awkward: the stop test | "Ranks unchanged" is compared on the mask counts after `with_ranks`, two arrays each. A method on `Masks` that compares counts would shorten it. |
| When to widen | When a chosen rank exceeds `u.n` or `u.r` (a Tucker rank needs `n`, a TT rank `r`). The demo keeps `n = r` on a ladder 4, 8. Each new pair of widths costs one compilation of the step and of the spectra (about 7 s here, mostly the step). |
| Explicit closing vectors | The legs widen with the bonds, so a caller who holds `r`-wide closing vectors must pad them too. The new slots are unmarked and the chain is zero there, so zeros do. Not exercised: the demo closes with ones. Ranks never touch the legs. |
| Is a rank silently lowered? | `with_ranks` gives what it is asked. A later `frame_at` or retraction lowers a bond the neighbours do not allow, without a message. The loop sees it only by comparing the counts after the fit with the counts it asked (the `LOWER` column). It never happened here: the library's rule returns only minimal ranks. |
| A rule that asks for less | If the current ranks are not minimal, the rule can return a lower rank on some edge. The ragged loop's `resize` then cuts the cores; `with_ranks` keeps the slots, and the loop may stop where the ragged one would go on. Lowering is a truncation (`t3svd` with caps), not this function. |
| Filling new slots | Not needed for this Riemannian descent: the frame supplies directions at the new ranks. A method over the cores would need a fill (RESULTS.md, finding 4). |

## The aligned start (augment.py, read, not ported into the loop)

To replace the zero-padded start by the aligned one, a continuation loop would pass, per level:

| What | Where it comes from |
|---|---|
| old frame, centers, frame masks, as plain tuples `(D,U,L,R)`, `(Vc,Hc)`, `(down,up,left,right)` | `frame_at(u, m)`, unpacked by hand today |
| `target_tucker_ranks`, `target_tt_ranks` | `continuation_ranks`, as it is |
| `ka`, `kb`: static widths of the new block, the most a store grows in one level | `n_chunk` for both (plus any oversampling); new, the one extra number a user must get right |
| `widths = (nD, nU, rL, rR)` to `compact_frame` to | the ladder's widths translated to frame store widths |
| `seed`; `shape`; `split` for `align_pass` | static |
| the misfit-gradient projection for the pass | **not ported**; the open piece |
| reading the `ok` flags | on the host, after the call |

## What did not work or surprised me

| # | Finding | Consequence |
|---|---|---|
| 1 | **With `max_grow=1`, `n0`, `r1`, `r3`, `n3` never leave 2.** At minimal ranks `n0 = r1` and `r3 = n3`, so neither edge of a pair can grow alone; the rule tries one edge at a time and drops each. The uniform bump only fires when no edge at all can grow. Checked on `compute_minimal_ranks` directly: `n = (3,2,2,2)` or `r = (1,3,2,2,1)` alone comes back as all 2; both together stay. The ragged library does the same (second and third tables). | A library finding, independent of this design, for `docs/rank_continuation.md`'s "one edge at a time" setting, the one the spec asked for. The data fit stalls near relative error 4-5e-2 (and drifts up). With `max_grow=None, tau=3.0` (last table) all edges grow and it reaches 1.6e-3. Once the pair is grown the rule would also have to choose a pair; that is a change to the rule, not made here. |
| 2 | 40 gradient steps do not converge a level, and 600 applies are few. | The demo shows the mechanics and cost of continuation, not a good fit. No validation-based selection. |
| 3 | The uniform and ragged runs agree to the printed digits at level 1 and part after the first increase; the two ragged runs (numpy, jit) also part from each other, and at level 8 or earlier choose different edges. | A zero-padded start has arbitrary completions in its frame, so only the first level is comparable number for number. |
| 4 | The step is costlier to compile than the ragged one: about 7 s per width pair against about 1 s per level for the jitted ragged step. | Here two width pairs cost about what 14 ragged recompilations do, so the whole runs take similar time (22 s and 25 s). It pays where levels outnumber width pairs by more than that ratio, or the programs are reused (last table: 0 compilations, 3.4 s for 6 levels). |
| 5 | On this small CPU problem the fastest option in total is the ragged layer on numpy with no jit (8.6 s for 14 levels). Per level after compilation: uniform 0.33 s at width 4 and 0.95 s at width 8, ragged numpy 0.6 s. | The case for the uniform layer is larger problems, GPU, or many fits reusing one program; none of those was measured. Times are one run on a shared machine. |
| 6 | `jit(less)`, `jit(greater_equal)` at level 10 are the loop's own `min(*m.tucker_ranks(), ...)` on jax arrays, and `jit(_pad)` is `widened` called outside `jit`. | Harmless, counted in the totals. |

**What is and is not comparable.** Same data, start, rule, steps per level and Armijo constants. Not the same code: the
ragged step uses the library's frontend (`base_point`, `apply_transpose`, `riesz`, `retract`), the uniform one the
prototype's `frames.py`. Compilation counts include small eager programs inside a level, not those of the printing.
The library's own uniform `newton_cg` was not run again; `experiments/e4` has it at 13 compilations per rank change.

## Not done

The aligned loop and its projection; stacks; sharing; wide or gappy legs inside the loop (the four tools are checked on
them, `frame_at` is not); closing vectors other than ones; lowering ranks; a driver with validation or a stopping rule on
data over manifold dimension; `d = 1`; float32; GPU.
