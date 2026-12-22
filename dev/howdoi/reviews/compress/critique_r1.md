# Critique r1: docs/howdoi/compress.md

Guard: "ok" in all four runs (t3toolbox env and tttt env, each against the main and branch exports).

Every statement below was tested against both exports unless it says otherwise. Scratch scripts
were kept outside the repository.

## Findings

### 1. MUST FIX: the slab method's error claims are false in general

Lines 293 and 304 to 307. The page says "the result matches compressing the whole array" and then
checks `np.sqrt(err2 / nrm2) <= np.sqrt(7) * rtol`, the one-call bound, right after saying that the
bound for the slab method is looser. Both hold for the page's smooth function only.

What the method guarantees. Let `eps = sqrt(2d - 1) * rtol` and `K` the number of slabs.
- The slab compressions have errors on disjoint sets of mode-0 indices, so together they are at
  most `eps * ||T||` (Pythagoras over the slabs). The widening with zeros is exact.
- A T3-SVD of a tensor that is zero outside some mode-0 rows stays zero there, so the roundings
  never spill into slabs not yet added; but they are not orthogonal to the earlier errors, so they
  add by the triangle inequality. Each of the `K - 1` roundings adds at most `eps` times the norm of
  the running sum, which is at most about `||T||`.
- Total: about `K * sqrt(2d - 1) * rtol` relative error (to first order in `eps`). Not
  `sqrt(2d - 1) * rtol`.

Tested with the page's loop (slabs of `T[rows]`, same widening, same `(x + s).t3svd(rtol=rtol)`)
against the dense array, relative error divided by `rtol`, with `sqrt(2d - 1) = 2.65` at `d = 4`:

```text
kink  (page's |x0 + x1 - x2 - x3|)  rtol=1e-02 K=4  err/rtol 2.68   (one call on the whole array: 1.77)
kink                                rtol=1e-02 K=8  err/rtol 3.19
kink                                rtol=1e-01 K=8  err/rtol 2.66
```

So the page's check line prints `False` on the page's own kink function with 4 slabs at
`rtol=1e-2`. And "matches compressing the whole array" fails often: ranks differ from the
whole-array call in about half the cases I ran (kink, `1/(i+j+k)` on (40, 11, 12), random
5-mode T3 plus noise), and even on the page's function at `rtol=1e-2`, `K=8` (sizes 169 vs 196;
error 1.60 rtol vs 0.07 rtol for one call).

Is the method worth teaching? Yes. It is exactly the "add pieces with `+` and round with `t3svd`"
route; the zero-widening of the mode-0 Tucker core is the only extra step, it is exact, and the
library has nothing that does it (`resize` pads at the end, `segment` selects modes, not indices).
It does not need to be reduced. It needs honest claims. Suggestion, either of:
- (a) keep `t3svd(rtol=rtol)` in the loop, say the error can grow by up to `sqrt(2d - 1) * rtol` per
  rounding, so up to about `K * sqrt(2d - 1) * rtol` in all, and check against that; or
- (b) round in the loop at `rtol / K`. Then the roundings add at most about `eps` in total and the
  bound is about `2 * sqrt(2d - 1) * rtol`, whatever `K`. Measured: kink `rtol=1e-2`, `K=8`:
  1.71 rtol (vs 3.19 for the page's loop), at more storage (3233 vs 780 numbers; the whole-array
  call stores 1434). On the page's function, `rtol=1e-2`, `K=8`: 0.54 rtol, 235 numbers.

Then replace "the result matches compressing the whole array" with what is true (for example:
"here it picks the same ranks as one call on the whole array; that is not guaranteed"), and keep the
slab-by-slab error check, which is the real safeguard and a good one. Print a check of a bound that
is guaranteed, not `sqrt(7) * rtol`.

### 2. SHOULD FIX: "Other formats" overstates the T3's advantage

Lines 368 and 369: "the T3 stores the fewest numbers here, and the gap grows with `d` and the mode
sizes". "Here" is true; the second half is not. Same function `1/sqrt(1 + sum x_i^2)`, sizes
(T3, TT, Tucker) from `dense_t3svd`, `dense_ttsvd`, `dense_tucker_svd` at the same `rtol`:

```text
(10, 11, 12)   1e-08   340  385   290     Tucker smallest
(30, 31, 32)   1e-08   640 1085   590     Tucker smallest, larger modes do not change that
(8,)*5         1e-08   730  848  3325
(6,)*6         1e-08   890  852 15805     TT smallest
```

Suggestion: say what is true in general: the Tucker core has `n_1 ... n_d` entries, so it grows
exponentially with `d`; a tensor train stores `N r^2` per mode, so the T3 gains when the Tucker
ranks are well below the mode sizes; which is smallest depends on the data, so compare on yours.

### 3. SHOULD FIX: "each edge keeps the smaller rank" when caps and a tolerance are combined

Line 155. The rank is at most the smaller, and can be below both, because the sweep's later
truncations see an already-capped tensor. Page function, `rtol=1e-8`:

```text
max_tucker_ranks=3:        tolerance alone TT (1,5,6,5,1)  cap alone TT (1,3,9,23,1)  both TT (1,3,5,5,1)
caps [5,3,5,3]/[1,6,2,6,1]: tolerance alone TT (1,5,6,5,1)  cap alone TT (1,5,2,6,1)  both TT (1,5,2,5,1)
```

Suggestion: "each edge gets at most the smaller of the two ranks".

### 4. CONSIDER: `data_size` "before you compress"

Lines 141 to 143. `get_minimal_ranks` is static, but `data_size` is a property of an existing T3,
so it does not give the cost before compressing without one more step. Either say how
(`TuckerTensorTrain.zeros(shape, tucker_ranks, tt_ranks).data_size`, or the core-size formula) or
drop `data_size` from the sentence; the link to ranks.md covers the rest.

### 5. CONSIDER: table cells

- "Count what is stored", backend: `T.size` needs the dense array. In this task the reader has it,
  so it is fine; `math.prod(B.shape[-1] for B in x[0])` would work from `x` alone.
- "A tensor train, or a Tucker decomposition, instead", frontend "none": your own notes give
  `t3svd_dense(T, rtol=...)[0].to_tensor_train()` for the tensor-train half. That is a conversion
  of the T3, not a TT-SVD at that tolerance, so "none" is defensible; a cell reading "none (convert
  a T3: [Tensor trains](tensor_trains.md))" would point the frontend user somewhere.

### 6. Accepted as is (no change asked)

- **Two-column table.** Justified: there is no dense decomposition into a uniform T3, and uniform
  `t3svd` takes no `rtol` (rounding.md shows the `TypeError`), so a uniform column would be mostly
  "none". The intro says so, and "Go uniform" covers the layer. Both column headings link to
  sections that run them. Backend stacked cell checked: `dense_t3svd(TS, stack_shape=(2,),
  max_tucker_ranks=3, max_tt_ranks=3)` gives cores `(2, 3, N)`.
- **4-mode grid (20, 21, 22, 23).** Right for this page: the ratio means something and the sweep
  shows the error passing `rtol` but staying inside the bound. (The note's reason that three modes
  never exceed `rtol` is not quite general: rounding.md's `1/(i+j+k)` on (10, 11, 12) exceeds it at
  `1e-2`. That is about the notes, not the page.)
- **Error bound agrees with rounding.md.** The opening sentence, "Choose the accuracy" and the
  backend check all state `sqrt(2d - 1) * rtol`, with the per-step reading and a link to
  `rounding.md#choose-ranks-from-the-singular-values`. Tested on 20 random inputs (d = 3, 4, 5,
  modes 4 to 8, low rank plus noise) at `rtol` 0.3 to 0.01: worst error / bound 0.81 (main) and
  0.90 (branch); the same for `atol = rtol * ||T||`, so "`atol` is the same rule" holds.
- **Links instead of repetition.** Mechanics are linked to rounding.md (singular values, the bound,
  minimal ranks after a cap) and create.md (save and load, stacked T3s). The `rank_adjustment_sweep`
  block in "Cap the ranks instead" repeats rounding.md's in miniature, but it is two lines on this
  page's data with a link, and a reader capping ranks here needs it; fine.
- Stacked section: the `rtol` `ValueError`, the per-array tolerance route and the padded uniform
  stack are all right and useful.

VERDICT: REVISE
