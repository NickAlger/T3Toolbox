# Prototype P3: a rank increase of a frame at fixed widths, with traced ranks

Files: `augment.py` (335 lines), `checks_augment.py` (285). Stack C = () only, unshared. Nothing under the library was
modified. P1's and the frame prototype's files were neither imported nor edited.

## Verdict

**Yes.** The hint-free augmented frame, its centers, compaction, the zero-point frame and one aligning pass each run as
one compiled program per static shape, with ranks and masks traced, over all eight rank patterns.
Three changes of contract come with it. (1) The new block has a static width `ka`, `kb`, given by the caller: the most
a store may grow in one step. (2) Seeds are drawn at the widths, so the new directions are not the ragged layer's.
(3) What the library refuses with a `ValueError` becomes a traced `ok` flag that somebody has to read.
The aligning pass needed no new arithmetic: the library's private kernel runs as it stands with traced mask structure.
Not shown: the aligned loop, and above all its `project` (the misfit gradient and Riesz map) with traced masks.
Not measured: what the extra width costs at run time.

## checks_augment.py

```
d=4, N=9, shape=(9, 7, 8, 9), old widths n=6 r=7, ka=3 kb=3. Worst value per check and case; 0.0e+00 is exact.

check                                                one edge     every +1   full ka kb  no increase       rank 1  non-minimal    gappy old  zero tensor
a old block unchanged                                 0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
a orthonormal on marked slots                         1.6e-15      1.6e-15      8.9e-16      1.4e-15      7.8e-16      8.9e-16      8.9e-16      6.7e-16
a zero outside (exact)                                0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
b mask counts = library                               0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
b masks = library, slot for slot                      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
c old frame and centers = the T3                      9.7e-16      9.7e-16      1.7e-15      1.1e-15      1.9e-16      1.9e-15      2.0e-15      0.0e+00
c tensor kept                                         0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
d compact = library compact                           0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
d compact: orthonormal                                1.6e-15      1.6e-15      8.9e-16      1.4e-15      7.8e-16      8.9e-16      8.9e-16      6.7e-16
d compact: prefix masks                               0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
d compact: tensor kept                                0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
d compact: widths as given                            0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
d compact: zero outside                               0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
e zero-point: orthonormal                             4.4e-16      4.4e-16      6.7e-16      4.4e-16      4.4e-16      4.4e-16      4.4e-16      4.4e-16
e zero-point: zero outside                            0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
f one trace per static shape: align_pass (extra)      0.0e+00            -            -            -            -            -            -            -
f one trace per static shape: augmented_centers (extra)      0.0e+00            -            -            -            -            -            -            -
f one trace per static shape: augmented_frame (extra)      0.0e+00            -            -            -            -            -            -            -
f one trace per static shape: compact_frame (extra)      0.0e+00            -            -            -            -            -            -            -
f one trace per static shape: zero_point_frame (extra)      0.0e+00            -            -            -            -            -            -            -
g own: cores = library up to signs                    1.2e-15      8.7e-15      5.8e-15      0.0e+00      2.3e-15      1.6e-15      8.6e-15      1.3e-15
g own: masks = library                                0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
g own: movement = library                             0.0e+00      1.1e-16      8.9e-16      0.0e+00      2.2e-16      2.2e-16      8.9e-16      7.8e-16
g own: old block unchanged                            0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
g own: orthonormal                                    1.6e-15      1.1e-14      1.9e-15      1.4e-15      1.8e-15      2.9e-15      5.4e-15      1.2e-15
g own: zero outside                                   0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
g trunc: cores = library up to signs                  1.2e-15      8.7e-15      5.4e-15      0.0e+00      2.0e-15      1.6e-15      7.3e-15      2.2e-16
g trunc: masks = library                              0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
g trunc: movement = library                           0.0e+00      1.1e-16      4.4e-16      0.0e+00      0.0e+00      2.2e-16      1.3e-15      0.0e+00
g trunc: old block unchanged                          0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
g trunc: orthonormal                                  1.6e-15      1.1e-14      5.3e-15      1.4e-15      6.7e-16      2.9e-15      5.4e-15      4.4e-16
g trunc: zero outside                                 0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
  align ok flag, own (0 = True)                       0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
  align ok flag, trunc (0 = True)                     0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
  augmented ok flag (0 = True)                        0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
  compact ok flag (0 = True)                          0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00      0.0e+00
  refused: boundary rank 2 (0 = ok False)             0.0e+00            -            -            -            -            -            -            -
  refused: compact past its width (0 = ok False)      0.0e+00            -            -            -            -            -            -            -
  refused: grows by 4 > ka (0 = ok False)             0.0e+00            -            -            -            -            -            -            -
  refused: shrinks (0 = ok False)                     0.0e+00            -            -            -            -            -            -            -

traces over the 8 cases: {'augmented_frame': 1, 'augmented_centers': 2, 'compact_frame': 1, 'zero_point_frame': 1, 'align_pass': 1}
passes whose cores differ from the library before the sign gauge: ['full ka kb/own', 'full ka kb/trunc']
wall time 14 s

ALL CHECKS PASSED
```

"full ka kb" is the one case where the pass's cores are not the library's number for number: some singular vectors in
the new block come out with the opposite sign. The check `g ... up to signs` chooses one sign per slot of each edge,
propagates it as a gauge through all four stores, and then requires every core equal. My own eager and jitted runs
differ from each other in the same way, so a pass does not determine the numbers of its new block, only their span. I did
not compare the library's eager and `use_jit` runs, nor work out why only this case flips.

The first run of the checks failed twice for a reason in the checks themselves: `augmented_centers` was expected to be
traced once but is called at two static shapes, and the pass was compared without the sign gauge.

## What was built

| Function | Library counterpart | How |
|---|---|---|
| `augmented_frame(frame, masks, shape, target_n, target_r, ka, kb, seed)` | `ufv_augmented_frame` | rewritten in jnp; returns `(frame, masks, ok)` |
| `augmented_centers(old_centers, old_masks, masks, shape)` | `ufv_augmented_centers` | the same argsort gathers in jnp |
| `compact_frame(frame, masks, widths)` | `ufv_compact_frame` | the same gathers in jnp; returns `(frame, masks, ok)` |
| `zero_point_frame(masks, shape, N, seed)` | `ufv_zero_point_frame` | rewritten: no trip through ragged |
| `align_pass(frame, masks, coords, shape, split, target_n, target_r)` | `utv_align_augmented_frame` | mask preparation redone in jnp; library kernel unchanged |

`zero_point_frame` takes the mode width `N` rather than the four store widths: the masks already have those.

## What resisted

| Where the library depends on mask values | Redesign |
|---|---|
| The completion block's width is the largest increment (`Ka = max(kD, kU)`) | static `ka`, `kb`; an edge that grows by less has unmarked columns. Same arrays as the library's after padding (check b). The pass keeps the input's widths, so truncation only shrinks masks |
| Seeds: host loops, one `RandomState` draw per core and stack element, sized by the real rows | `jax.random`, one key per (store, mode, slot), a vector as long as the padded unfolding. Still slot-indexed: new slot `old + j` gets stream `old + j`, so successive levels never reuse a seed, at fixed widths. Seeds now depend on the widths, not on the ranks |
| `pad_safe_pinned_completion` refuses traced masks (host `argsort`, host count check) | copied and ported: the same sorts and gathers in jnp, about 30 lines, no new idea. Bitwise zeros off the mask survive under jit (check a) |
| `compute_orthogonal_representation_ranks` runs on numpy | the same recurrence in jnp (15 lines). The library function could be made backend-generic instead |
| Raises on: old masks not an orthogonal representation's, shrinking store, boundary rank not 1, count over its width | one traced `ok`. Where False the numbers are garbage and nothing says so. Under jit that is the only choice short of filling the output with nan |
| The end cores branch on "old outer leg is empty" (the zero tensor) | already a `where` in the library; `np.cumsum` on the masks became `jnp.cumsum` |
| The kernel of the pass zeroes its input through `ufv_apply_frame_masks`, whose signature says `HOST bool` | `align_pass` zeroes in jnp itself and hands the kernel constant all-true masks. The kernel reads `masks` nowhere else |
| `_selection`, `ends`, `rows`, `pins` are host numpy | the same expressions in jnp; the kernel already passes them through its scans as data |
| The zero-point frame unpacks to ragged and draws at real sizes | Haar Tucker factors by the traced completion with no pins; identity TT cores from `cumsum(rows) == cumsum(cols)`. Nested across ranks and independent per mode; not the library's numbers |

Two things that did not resist. The zero tensor needs no separate program: the empty frame compacted to the widths is
an ordinary input ("zero tensor" column). Non-minimal and gappy old frames go through unchanged.

**A catch for STATEMENT.md's leg rule.** From the zero tensor, the library's block layout puts the marked slot of
`left[d]`, the end core's outer leg, in the *new* block (slot `r`, here 7). A compaction that left it in place would cut
it off. So `compact_frame` keeps the slots of the two tensor legs only, `left[0]` and `right[d]`, and moves `left[d]`
and `right[0]` like any other basis edge. The rule "a function never moves the slots of a leg" has to say which of a
frame's four end rows are legs.

**The signature language is in the way library-wide.** `tags='HOST bool'` makes `match_types` refuse a traced mask, on
every backend function that names a mask. Unbundled masks need that tag dropped or changed wherever masks are only used
arithmetically.

## The aligned loop

Read, not ported: `_ufv_aligned_loop_kernel` and `ufv_aligned_augmented_frame`. Ported: the three things a pass of it
calls besides `project` (start, pass with optional truncation, compaction).

| Piece | What it needs |
|---|---|
| `project` (`fitting._augmented_misfit_gradient`) | **The open question.** It calls `ufv_augmented_centers` (ported here), builds `UniformManifoldGeometryOps.from_frame(frame, masks)`, runs the engine and applies the Riesz map (gauging), all with static masks. I did not try any of it with traced ones. This depends on the traced geometry, not on anything in the augmented frame |
| Working (oversampled) ranks | No port needed if the host computes them and passes them in as data, as it does the target: continuation is driven from the host. `oversampled_ranks` would need porting only for a jit around the whole continuation |
| Width of the new block | `ka + oversampling`, `kb + oversampling`: the working ranks have to fit. All passes then share one shape and one compiled pass |
| After the truncating pass | The later passes run at the oversampled width unless the new block is cut to `ka`, `kb`. After truncation the new masks are prefixes, so the cut is a static slice. Not tried |
| `n_over` (0 where working and target stores agree) | a traced bound of `fori_loop`, or always run them |
| Early exits ("nothing to complete", `max_passes == 0`) | `max_passes` is static. With no increase the augmented frame is the old one and the pass changes nothing (column "no increase"), so that exit can be dropped or be a `lax.cond` |
| Pair schedule and stop | already `lax.while_loop` / `cond`; movement is traced |
| `movements[:count]` | cut on the host after the jit, as today |
| Compaction at exit | `compact_frame` |
| The jit's key | today `skeleton` (holds the masks) and `schedule` (holds the ranks); both become data, leaving widths, `max_passes`, `alternate`, `project` |

## Not done

- The aligned loop and `project`.
- Stacks `C` (per-element ranks would fit the same code as more leading axes, but `[:-1]`, `axis=1` and the like
  assume C = () here) and sharing (the seed keys and the pass's group tables would change; the check that a group has
  one layout would join `ok`).
- Wide or gappy boundary legs, which the library's augmented frame refuses as a limitation anyway; `d = 1`; `ka = 0`
  or `kb = 0`; float32; `vmap`; gradients.
- An old frame that is not an orthogonal representation: `ok` should be False, no check exercises it.
- Run time and compile time against the library, and the cost of passes at width `n + ka` instead of `n`. The whole
  check script takes 14 s.
