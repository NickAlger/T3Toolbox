# The "How do I ...?" pages: where things are and what is owed

Started 2026-12-04. Twenty task-oriented pages are written and signed off by Nick. They live on the
branch `howdoi-docs` (off `main`; new files only). This folder is the project's working record.

## Where things are

| What | Where |
|---|---|
| The pages and the landing page | `docs/howdoi/*.md` |
| The standalone programs, generated from the pages | `examples/howdoi/*.py` |
| The drift guard | `docs/howdoi/check_howdoi.py` |
| How to write a page | `docs/contributor/howdoi_pages.md` |
| Page ideas, Nick's rulings, the status of each wave | `dev/howdoi/PAGE_IDEAS.md` |
| Library behaviours found while writing, and their schedule | `dev/howdoi/LIBRARY_FINDINGS.md` |
| Feature ideas that a page reached for | `dev/howdoi/FEATURE_IDEAS.md` |
| An idea for Part 2: no recompile when uniform ranks change | `dev/howdoi/IDEA_traced_masks_for_part2.md` |
| Writer and critic exchanges, one folder per page; scout reports | `dev/howdoi/reviews/` |
| Drafts held back | `dev/howdoi/drafts/` |

## How a page is checked

`python docs/howdoi/check_howdoi.py docs/howdoi/*.md` from the repository root, with the library
importable. Every page passes against the released library and the refactor head, each under the
oldest supported Python / numpy / jax and the current ones. The Sphinx build with `-W` is the
second check. Neither is wired into CI yet.

## What is owed, by milestone

**Any time the refactor allows edits outside `docs/howdoi/`:**

- Run the guard in CI (at least one leg needs jax, scipy and optax installed, or the programs that
  use them are never run).
- Link the landing page from `docs/index.rst` and the contributor page from
  `docs/contributor_guide.rst`, and remove their `orphan` marks. Consider a "How do I ...?" list
  in the README.
- When `howdoi-docs` is merged into a branch whose working tree holds these files untracked,
  remove the untracked copies first.

**After Part 1 of the graded-messages refactor (before the matcher/validator arc):**

- Fix the silent wrong answers and the high-priority items in `LIBRARY_FINDINGS.md` ("The promoted
  set"). Pages that demonstrate one will then fail the guard: that is the prompt to update them
  (the stopgap passages are listed in that file under "To undo on the pages").
- Pick up the contractions page from `drafts/contractions/` (add examples with unusual group
  lengths).
- Write the pages that waited on the sampling and fitting API (items 11, 12, 13, 14, 16 in
  `PAGE_IDEAS.md`); add packing of per-mode vectors to `ragged_uniform.md`.

**When planning Part 2 (performance):**

- Raise the traced-masks idea (`IDEA_traced_masks_for_part2.md`).

**After Part 2:**

- The differentiation theme: items 10, 17 and 28, assessed together.
- Items 25 (memory and cost), 26 (own jit function on uniform T3s), 27 (a backend function for
  both NumPy and JAX), and 29 (the SVD helpers, probably a contributor document).
- Add fitting to `shared_factors.md`.
- The rest of `LIBRARY_FINDINGS.md`, possibly as Part 3.

**When the Grasedyck-Kramer ideas are revisited:**

- Re-add weights built from singular values to `weights.md` (the earlier page is in
  `drafts/weights_singular_values/`), and settle the open design question on a guard for
  reciprocal weights.

**At the end of the refactor:** item 32 (upgrading between releases).

## How to commit while the refactor session is active in this checkout

Do not check out `howdoi-docs`. Build the commit with a separate index: `GIT_INDEX_FILE=<temp>`,
`git read-tree howdoi-docs`, `git add -- docs/howdoi docs/contributor/howdoi_pages.md
examples/howdoi dev/howdoi`, `git write-tree`, `git commit-tree -p howdoi-docs`,
`git update-ref refs/heads/howdoi-docs`, then push. This touches neither the working tree, nor the
shared index, nor `HEAD`.
