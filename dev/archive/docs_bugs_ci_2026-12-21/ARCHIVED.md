# Archived 2026-12-21: U3, U4 and U20, the small lists

This folder is history: the pages of U3 (docs that were false, the how-do-I guard), U4 (the bug list) and U20 (CI, tests,
tooling), done in one session of independent work on `matcher-arc` (`0ba1f1a4e` on). Nothing here is kept up to date.

**Read first:** `report_2026-12-21.html`, what was built and the decisions the maintainer might have made differently.
`bugs/PROGRESS_2026-12-21.md` is the working note, with what was settled item by item.

The old findings (`dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`) were re-run on 2026-12-21. Fixed or refused
clearly: A, 2, 3, 5, 6, 7, 11, 14, 27, 29, 31, 32, 34 to 37, 42, 53, 67, 68, 70, 83, 84, 92, 94, 101, 106, 107, 109,
112, S11, S13, S14, S16. Documented: 10, 12a, 33, 41, 61, 65, 66, 76, 77, 79, 87, 91.

Where the live parts went:

| What | Where |
|---|---|
| `X + x`'s message; the accuracy of `(x - y).norm()` | U18 |
| Complex cores and `norm()`; the float32 SVD that once did not converge | U13 |
| Signatures that need one class twice; the parser's "exchanged" hint | U2 |
| The README's how-do-I section (after the pages are on `main`; text in `docs_corrections/howdoi_wiring/README.md`, step 7) | U22 |
| Sphinx `nitpicky` (about 80 dead links), `vmap` on old jax, the local floor environment, long lines, shorter CI runs | left, by agreement: `ci_tooling/README.md`, items 2, 3, 5, 6, 8 |
| The old backlog (08 §5) | routed at the reorganisation: `dev/parked/README.md` and the units |
