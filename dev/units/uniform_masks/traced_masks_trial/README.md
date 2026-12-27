# Can the masks be traced? A trial, 2026-12-27

Yes, all the way through a Newton-CG step, the orthogonalization, the T3-SVD and the retraction included. The library was not changed: `trial.patch` (rough, not to be applied as it is) shows in a copy what stood in the way.

| Script | What it shows |
|---|---|
| `today.py` | a rank continuation with today's `newton_cg(use_jit=True)`: 11 to 17 programs at every rank level, over 90 % of the time spent compiling; fixed padded widths (`today.py fixed`) change little, since the masks are part of the key |
| `each_step.py` | in the patched copy: each step of an iteration as one program for three rank patterns, against the same call on host masks: equal to 6e-13 |
| `fit_with_growing_ranks.py` | in the patched copy: the same continuation, by hand, on masks that are arguments. Everything is compiled at the first level (7 s); the four levels after it compile nothing and take 0.5 to 0.8 s each, where today they take 3.7 to 8.5 s. The errors at each level are about today's |

What stood in the way, in the order met:

1. `match_types` refuses a traced mask (`HOST`), and compares the values of masks.
2. `np.` calls on masks, where `xnp.` would do (the patch sends them to jax by a shim).
3. In-place assignments to arrays of ranks or masks, about eight.
4. Two shortcuts that look at the values (`_real_slots_first` when nothing has to move; an SVD skipped when every column has size one). Without them the work is always done: the result is the same.
5. Checks that raise on values (`require_pads_cover`, `ut3_narrowed`): under a trace there is nothing to raise on.

Not tried: shared factors, the exact Hessian, augmented frames, stacks, sampling kinds other than apply, a GPU, jax 0.4.30.
