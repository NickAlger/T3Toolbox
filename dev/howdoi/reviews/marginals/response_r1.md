# Response r1

1. MUST FIX (padding): fixed. The claim is gone. The page now says "pad the weights to `(d, N)` with zeros", and the table cell says "zero-padded". I confirmed the difference: `nan` padding is wrong on main and right on the branch.
2. SHOULD FIX (uniform snippet only for these sizes, unstacked): fixed. `d, N` now come from `x[0].shape`, and the weights are reshaped to `(d,) + (1,) * (x[0].ndim - 2) + (N,)`. Checked on a stacked 5-mode uniform T3 against einsum: True on both exports.
3. SHOULD FIX (`x.size` not on uniform): fixed. The table and the Averages section use `math.prod(x.shape)`, and the table marks the partial mean "ragged only". The uniform section shows `ux.sum() / math.prod(ux.shape)`. `size` is removed from the API reference.
4. CONSIDER (inner twins): done. `t3_inner_product(x, W)` and `ut3_inner(x, W)` are in the table and run in both backend programs, with `W` built in the frontend and taken as `.data`. A note under the table says so.
5. CONSIDER (uniform marks in the frontend cells): done. The weighting cell reads "ragged only (uniform: via `to_t3`)", and the tangent cell adds `u.to_ut3()`. The old note under the table is replaced.
6. CONSIDER (per-element weights): done, as one clause in the stacked section: `B * w[..., None, :]` with `w` of shape `stack_shape + (N,)`.
7. CONSIDER (wording): done. The sentence now reads "some may no longer be minimal".
