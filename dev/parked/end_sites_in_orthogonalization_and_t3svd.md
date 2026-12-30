# The end sites at their own size in the uniform orthogonalizations and T3-SVD

Noted 2026-12-30 and parked the same day, before anything was tried. It is the sibling of U31 (`dev/units/closed_ends/`), which does the same for the sampling engine.

## The idea

A uniform T3 stores its two end TT cores at `r x n x r`, though a boundary leg usually has one real slot. The orthogonalizations and the T3-SVD run an SVD at every site, on the unfoldings of a core of that full size. With the end core cut down to its leg's real slots, `k x n x r`, the SVDs at an end site are about `r / k` times smaller: the left unfolding `k n x r` in place of `r n x r`, the up unfolding `k r x n` in place of `r r x n`. In the retraction the chain has doubled ranks, so the factor is `2 r / k`.

What a function takes and returns would stay as it is. Inside, each sweep would take its first or last step on the smaller core, and put the result back on the leg's slots. A setting would turn it off.

## Why it may be worth it

This work does not grow with the number of samples, so it weighs little in Newton-CG on a large batch and much in gradient and stochastic gradient methods, where a step is one cheap gradient, one frame and one retraction. Measured on one CPU thread at padded widths 12, three to six sites: a retraction 9 to 26 ms and a frame 2.5 to 9 ms, against 3 to 7 ms for one iteration of CG (a Gauss-Newton product and two projections) on 500 samples at three sites. The gain would be on the end sites only, so about `d / (d - 2)` on the part of the work that is in the TT cores: most with three or four sites.

## What makes it harder than the engine's version

| | Issue |
|---|---|
| A | **The reduced size cannot be read from the masks.** Under `jax.jit` the masks are data, and a shape cannot depend on data. The engine's version needs no size, because "closed by one vector" is in the form of an argument. These functions return a chain and take no environment, so the size has to be a static fact given from outside: a cap on each leg's real size, say. On the host it can be read from the masks and checked; inside a compiled program it can only be trusted. A fit has the fact already: legs of size 1 are its stated limitation. |
| B | **There is no vector to contract, and the leg is kept.** The end core's real slots are gathered into a small leg, the end steps run on that, and the result goes back on the same slots. With one real slot that is "contract with the mask, multiply back by the mask". Real slots may differ between the elements of a stack `C`. |
| C | **On and off agree as tensors and as valid frames, not entry by entry.** An SVD of a smaller matrix may return other signs, and at a rank-deficient point another completion: the pad-safe SVD's sketch depends on the size. Tests have to be free of the gauge. |
| D | **More code is touched.** The sweep steps assume `r x n x r` and carry masks for each step: the TT sweep (`tt_orthogonalization.py`), the up-orthogonalization (one batched SVD over all sites, whose two end sites would be done apart), the T3-SVD scan and its leg spectrum (`ut3_svd.py`), the end cores of a frame (`fv_conversions.py`). The Tucker SVD has no bond in it and is not affected. Not sized: a guess is a few hundred lines. |
| E | **Compiling.** Each step taken outside a scan is another pad-safe SVD in the program, and the geometry is already most of what a run compiles. |
| F | **On a GPU the saving may not show.** It is a saving in flops, and small SVDs there are probably dominated by the cost of each call, of which this adds some. To be measured before anything goes into the library. |
| G | **Shared factors** run a grouped sweep of their own, which a first trial would leave as it is. |

## A saving on the same cost that is already listed

`docs/contributor/fitting_internals.md`, "Not built yet": the frame at a new point orthogonalizes again from scratch what the retraction just left left-orthogonal. Skipping that sweep saves work at every site on every step, and does not depend on this idea.

## If it is taken up

A trial on a copy of the library, as was done for U31: the frame (`ut3_orthogonal_representations`) and `ut3svd`, and so the retraction, unshared; checked against dense tensors and against the setting off by the tensor, the orthogonality, the masks and the spectra; timed on a CPU and, before any decision, on a GPU. The first thing to settle is A: what the static fact is and who gives it.
