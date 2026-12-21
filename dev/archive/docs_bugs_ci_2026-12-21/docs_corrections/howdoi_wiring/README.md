# Wiring plan: making the "How do I ...?" pages prominent, and checked in CI

_Note of 2026-12-06: the branch `howdoi-docs` was merged into `graded-messages` on 2026-12-05, so the reasons
given below for not applying these steps (a separate session that could not touch the refactor's files; untracked
copies in the working tree) no longer hold. The steps themselves are still not applied and are still owed._

A plan, not applied: every step edits a file that the documentation session may not touch while
the refactor is in flight. Nick's requirements (2026-12-05): the pages should be one of the
top-level categories, shown near the start of the documentation landing page and along the top of
every page ("Getting started", "User guide", "How do I ...?", "Glossary", ...), and the project
`README.md` should link to them.

Steps 1 to 4 were test-built in a scratch copy on 2026-12-05 (refactor head plus the twenty
pages): the build is clean with `-W`, and the results quoted below are what it produced.

## 1. A top-level category: `docs/index.rst`

In the main `toctree`, insert `howdoi/index` third:

```rst
.. toctree::
   :maxdepth: 1

   getting_started
   user_guide
   howdoi/index
   glossary
   design_notes
   contributor_guide
   api_reference
   release_notes
```

Result in the test build. The bar along the top of every page reads:
**Getting started · User guide · How do I …? · Glossary · Design notes**, with
API reference, Contributor guide and Release notes under "More". (The theme shows five entries
and folds the rest; today "Contributor guide" is the fifth and would move under "More".)

Optional, in `docs/conf.py`, to show all eight entries in the bar instead of folding three:

```python
html_theme_options = {'header_links_before_dropdown': 8}
```

Not test-built. Eight entries may wrap on a narrow window; the theme collapses the bar into a menu
on small screens either way.

## 2. Remove the `orphan` marks

Delete the front matter

```
---
orphan: true
---
```

from the top of `docs/howdoi/index.md` and `docs/contributor/howdoi_pages.md`. They exist only so
the `-W` build passes while nothing links to those pages.

## 3. The contributor page: `docs/contributor_guide.rst`

Add it to the first `toctree`, after `contributor/doctest_style`:

```rst
   contributor/doctest_style
   contributor/howdoi_pages
```

## 4. Short names in the section's sidebar: `docs/howdoi/index.md` (DONE 2026-12-05)

Inside the section, the left sidebar lists the twenty pages. With bare page names it shows twenty
long questions. Give each a short name in the landing page's own `toctree`:

````markdown
```{toctree}
:hidden:

Create, read, save <create>
Arithmetic <arithmetic>
Rounding <rounding>
...
```
````

Result in the test build: the sidebar reads "Create, read, save", "Arithmetic", "Rounding",
"Stacking", ... (twenty entries). The page titles themselves stay as questions.

This file is ours, so it can be done at any time; it is listed here because it only matters once
the section is in the navigation. The order of the entries should follow the grouping in step 5.

## 5. Group the questions on the landing page: `docs/howdoi/index.md` (DONE 2026-12-05, approved by Nick)

The landing page lists the twenty questions in the order they were written. Grouping them makes
the page scannable, and gives it section headings that appear in the "On this page" column:

- **Make and convert**: create, read back and save · compress a dense array · tensor trains and
  porting · ragged and uniform · outside tools (scipy, jax, optax)
- **Compute**: arithmetic · sums, means and marginals · rounding · ranks · orthogonalizing ·
  modes (segment, reverse, join) · stacked objects
- **Tangent vectors and geometry**: tangent vectors · weights · shared factors
- **NumPy, JAX and jit**: NumPy and JAX
- **Check and troubleshoot**: checking and comparing · shape and rank errors · safety checks ·
  reproducibility

Each question keeps its sub-list of deep links. When the sampling and fitting pages are written
they form a sixth group, "Sample and fit".

## 6. A teaser on the documentation's front page: `docs/index.rst`

After the two introductory paragraphs and before the installation section, a short block, so a
visitor sees the questions without clicking:

```rst
How do I ...?
-------------

Short, runnable answers to common tasks, each in every layer of the library
(:doc:`all of them <howdoi/index>`):

* :doc:`do arithmetic with Tucker tensor trains <howdoi/arithmetic>`
* :doc:`round a Tucker tensor train with t3svd <howdoi/rounding>`
* :doc:`compress a dense tensor to a given accuracy <howdoi/compress>`
* :doc:`work with tangent vectors <howdoi/tangent_vectors>`
* :doc:`use NumPy or JAX arrays, and jit-compile my code <howdoi/numpy_jax>`
* :doc:`fix a shape or rank error <howdoi/errors>`
```

Six questions, chosen as the ones a newcomer meets first; the list on the section's landing page
is the complete one. (When the fitting page exists it belongs here.)

## 7. The project `README.md`

The README is also the PyPI long description, so its links are absolute URLs to the published
documentation, as its existing links are. Add a section after "Quickstart":

```markdown
## How do I ...?

The documentation has short, runnable answers to common tasks, each shown in every layer of the
library (ragged and uniform, T3s and tangent vectors, frontend and backend):
[How do I ...?](https://nickalger.github.io/T3Toolbox/howdoi/index.html)

- **Make and convert:**
  [create, read back and save](https://nickalger.github.io/T3Toolbox/howdoi/create.html),
  [compress a dense array](https://nickalger.github.io/T3Toolbox/howdoi/compress.html),
  [tensor trains and porting](https://nickalger.github.io/T3Toolbox/howdoi/tensor_trains.html),
  [ragged and uniform](https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html),
  [scipy, jax and optax](https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html)
- **Compute:**
  [arithmetic](https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html),
  [sums and marginals](https://nickalger.github.io/T3Toolbox/howdoi/marginals.html),
  [rounding](https://nickalger.github.io/T3Toolbox/howdoi/rounding.html),
  [ranks](https://nickalger.github.io/T3Toolbox/howdoi/ranks.html),
  [orthogonalizing](https://nickalger.github.io/T3Toolbox/howdoi/orthogonalize.html),
  [modes](https://nickalger.github.io/T3Toolbox/howdoi/modes.html),
  [stacked objects](https://nickalger.github.io/T3Toolbox/howdoi/stacking.html)
- **Tangent vectors and geometry:**
  [tangent vectors](https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html),
  [weights](https://nickalger.github.io/T3Toolbox/howdoi/weights.html),
  [shared factors](https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html)
- **NumPy, JAX and jit:**
  [NumPy and JAX](https://nickalger.github.io/T3Toolbox/howdoi/numpy_jax.html)
- **Check and troubleshoot:**
  [checking and comparing](https://nickalger.github.io/T3Toolbox/howdoi/checking.html),
  [shape and rank errors](https://nickalger.github.io/T3Toolbox/howdoi/errors.html),
  [safety checks](https://nickalger.github.io/T3Toolbox/howdoi/safety.html),
  [reproducibility](https://nickalger.github.io/T3Toolbox/howdoi/reproducible.html)

Every code block on those pages is run by the test suite, and each section is also a standalone
program in [`examples/howdoi/`](https://github.com/NickAlger/T3Toolbox/tree/main/examples/howdoi).
```

and add "[How do I ...?](https://nickalger.github.io/T3Toolbox/howdoi/index.html)" to the list in
the README's "Documentation" section, after "user guide".

**Order matters.** Those URLs exist only once the pages are on `main` and the documentation
workflow has deployed them (it deploys on a push to `main`). So: merge the pages, let the docs
deploy, then change the README, or change it in the same merge and accept that the links are dead
for the minutes the deploy takes. The copy on PyPI changes only at the next release. The last
sentence of the block ("run by the test suite") is true only after step 8.

## 8. Run the drift guard in CI

- Copy `dev/units/docs_corrections/howdoi_wiring/test_howdoi.py` to `tests/test_howdoi.py`. The existing test step
  (`pytest tests/ -q -n auto`) then runs it with no workflow change: one test per page, so the
  parallel runner spreads them, plus one test for program files that no page links to. Tried in a
  scratch copy on 2026-12-05: it runs the programs and reports the guard's errors.
- **Optional packages.** The guard skips a program whose optional package is missing. The two
  test legs install jax but not scipy or optax, so `outside_tools_scipy.py` and
  `outside_tools_optax.py` would never run there. The separate examples job installs both: add one
  step to it,

  ```yaml
  - name: How-do-I pages (programs that need scipy or optax)
    run: python docs/howdoi/check_howdoi.py docs/howdoi/*.md
  ```

- The examples job's own loop is `for f in examples/*.py`, which does not descend into
  `examples/howdoi/`. Leave it so: the guard is what checks those programs, against the pages.
- Cost: the guard takes about three to four minutes for all twenty pages on one core.

## 9. Housekeeping at the merge

- The documentation session's files sit untracked in the refactor's working tree. Before merging
  `howdoi-docs` into a branch checked out there, remove the untracked copies, or git refuses to
  overwrite them: `docs/howdoi/`, `docs/contributor/howdoi_pages.md`, `examples/howdoi/`,
  `dev/howdoi/` (now `dev/archive/howdoi_pages_2026-12-05/`).
- Update the project guide (`CLAUDE.md`): the routing rule gains a line for task-oriented pages
  (`docs/howdoi/`, checked by `docs/howdoi/check_howdoi.py`, written per
  `docs/contributor/howdoi_pages.md`), and the testing section a line for the guard.
- After the refactor's documentation slice (P19) rewrites pages, re-run the guard and the `-W`
  build: the how-do-I pages link into `docs/*.md` by section anchor, and a renamed heading there
  breaks a link here. The `-W` build catches it.
