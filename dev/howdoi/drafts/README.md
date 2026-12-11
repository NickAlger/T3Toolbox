# Drafts held back

Pages that are written but not yet in `docs/howdoi/`.

- `contractions/`: "How do I compute grouped and jetted contractions?", written 2026-12-04 by the
  second validation run of the contributor page (a fresh agent with only
  `docs/contributor/howdoi_pages.md` as instruction), against the refactor head. It passed the
  drift guard and a `-W` Sphinx build there. It cannot pass on `main`: `jet_contract`,
  `GroupLengths` use and `affine_jet` are refactor-branch API, and it leans on
  `x.apply(..., order=)`, which the refactor is still changing. To adopt it: copy
  `contractions.md` to `docs/howdoi/`, the three `contractions_*.py` to `examples/howdoi/`, add
  the entry to `docs/howdoi/index.md`, and run the guard.

  **To do when we come back to it (Nick, 2026-12-04):** add one or two examples with unusual
  group lengths, a group of more than one axis and an empty group, to show that the engine
  handles them with the same string. The page is otherwise good.
- `weights_singular_values/weights_with_singular_values.md`: the weights page as signed off by
  its critic on 2026-12-04, before the singular-value material was removed at Nick's ruling. It
  has the sections "Singular values as weights" and "Use the frame the singular values belong
  to", the `from_t3svd` rows, and the finding that the reciprocal blows up when a lossless
  `t3svd()` keeps a zero singular value. To be mined when the Grasedyck-Kramer ideas are
  revisited; its mathematics has not been checked by Nick.
- `slab_compression/compress_slabs.py`: see `dev/howdoi/FEATURE_IDEAS.md`.
