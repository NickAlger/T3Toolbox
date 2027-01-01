# U36. The augmented frames

**State.** Built on both layers (2027-01-01). One investigation is open, below.

## What it is

Frames for a fit that goes on at larger ranks. Two operations, each a function of its own:

- **Augment.** A frame of larger ranks whose space contains that of the given one, completed at random: `fv_augment_frame`, `ufv_augment_frame`.
- **Align.** The new vectors of a frame turned towards a covector, such as the gradient of a misfit: `fv_align_frame`, `ufv_align_frame`. The old vectors stay.

`fv_aligned_augmented_frame`, its uniform twin and `fitting.augmented_start` compose them. What they compute is in `docs/aligned_augmented_frame.md` and the docstrings, how and why in `docs/contributor/augmented_frame_internals.md`.
A frame at the zero tensor is the augmented empty frame; the reference gradient of a fit has one of its own, `fv_zero_point_frame` (`docs/contributor/curvature_internals.md`).

## To investigate: fits that are stuck at the start of a level

Found on 2027-01-01, in a test of the rank continuation. Script: `stuck_start.py`.

**What happens.** A fit at ranks 1 is put at ranks 2 with random new directions, and never moves: every step is rejected, until the trust region is at its floor. The gradient there is not small. With the
default Hessian the line search fails as well.

**Why.** At the raised ranks the old point has singular values that are zero, and the retraction cuts a part of first order off every step, however short. What is left of the negative gradient can go uphill. The
change of the loss along it, over what the gradient predicts, for steps of 1e-2 to 1e-4:

| Start | Change over prediction | Newton |
|---|---|---|
| random, seed 0 | +0.35 to +0.37 | stuck |
| random, seeds 1 to 5 | -0.42 to -0.88 | converges, 12 to 18 steps |
| aligned | -0.99 to -1.00 | converges, 8 steps |

The problem: a tensor of shape 7 x 6 x 7 x 5 whose spectra are flat and then a cliff (0.85, 0.53, 0.01, 0), 1200 applies without noise. The maintainer has seen the like with such spectra before.

**Another, not understood.** On the ragged layer a fit of the same tensor to 100 probes does not leave the zero tensor at ranks 1: it stops at the floor of the trust region with an error of 1.0. The next level, with an
aligned start, goes on from there and finds the tensor (`tests/test_rank_continuation.py`, `TestALoopOnTheRaggedLayer`).

**What to find out.**

- How often does it happen? Search over tensors with flat-then-cliff spectra, sizes, ranks, kinds and numbers of samples, and the ranks a level starts from.
- How often does alignment fix it? It did in the 12 tensors that were tried, of this one kind. One can be built for which it does not, or there is a reason why not: with the new directions aligned, the
  step may lie nearly within the new ranks, so that little is cut off.
- The change over prediction can be measured before a fit, with one retraction and two evaluations of the loss. Is it a useful warning, or a reason to draw again?

## Known limits

- **Two pieces aligned together.** A hint may reach into an environment that stands still. Pieces that are aligned at the same time would have to exchange messages in every pass: U33 (`../alignment_of_a_segment/`).
- **The frontends** take legs of size 1, and no stack for the alignment. The backend takes both.
- **`fv_zero_point_frame` and `zero_base_point` take a frame only to read its shapes.**
- **The schedule was not measured on real fits.** That cutting last holds more of the hint is from small random problems. The scripts are outside the repository, in `/media/nick/Expansion/t3toolbox_work/augmented/` (`measure_*.py`).
