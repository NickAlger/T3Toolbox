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
