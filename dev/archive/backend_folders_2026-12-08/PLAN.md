# Plan: move the backend modules into folders by stratum

_Drafted 2026-12-06 by Claude; approved by Nick the same day, with the changes he asked for folded in. He read
the content and did not check the module lists name by name; the script asserts them against the tree._

## Goal

Make the structure of the backend visible from where a file is. Today the 47 backend modules sit in one
flat folder, and a reader (human or agent) who learns the aims of the tensor algebra sees them
contradicted by the engine and optimizer code beside it. After the move, the files next to a module are
the same kind of code, and "a folder imports only from the folders before it" is true and tested.

This is a move. No function changes, no behaviour changes, no number changes.

## The layout

| Folder | Modules |
|---|---|
| `backend/base/` (4) | `common`, `contractions`, `linalg`, `corewise` |
| `backend/algebra/` (27) | `t3_constructors`, `t3_conversions`, `t3_operations`, `t3_linalg`, `t3_orthogonalization`, `t3_svd`, `tt_operations`, `tt_orthogonalization`, `tv_operations`, `fv_conversions`, `fv_operations`, `ranks`, `stacking`, `sharing`, `padded_frames`, `ut3_constructors`, `ut3_conversions`, `ut3_linalg`, `ut3_masking`, `ut3_operations`, `ut3_orthogonalization`, `ut3_svd`, `utv_operations`, `ufv_conversions`, `ufv_masking`, `ufv_operations`, `uniform_padded_frames` |
| `backend/sampling/` (10) | `jets`, `packing`, `data_preparation`, `sampling_steps`, `sampling_variables`, `probing`, `apply`, `entries`, `ut3_sampling`, `utv_sampling` |
| `backend/optimization/` (6) | `geometry`, `optimizers`, `fitting`, `uniform_fitting`, `regularization`, `optimizer_display` |
| `backend/reference/` (1) | `sampling_definitions` |

Checked against the import graph as it is today (imports inside functions included): with this
assignment every import goes to the same folder or an earlier one in the table. `corewise` comes from
`t3toolbox/corewise.py`; the other 47 come from `t3toolbox/backend/`.

## Decisions (Nick, 2026-12-06)

| Decision | Firmness |
|---|---|
| `corewise` and `linalg` go in `base/`. `corewise` is moved, with no copy left at the top level; users who want arithmetic on raw cores are pointed to the backend. | stated plainly; firmness not given |
| `stacking` goes in `algebra/` | firm |
| Modules that hold two kinds of code are not split in this change (`geometry`'s four algebra functions; the dense helpers in `probing`, `apply`, `entries`) | lean |
| `sampling/` is flat: the engine modules sit beside the public functions | firm |
| No aliases for the old import paths | firm |
| Each folder has an `__init__.py` holding only a short docstring (drafts below) | lean |
| One new test asserts the folder import rule | lean |
| A short paragraph naming the five folders goes in `docs/naming_conventions.md` | firm |
| The full suite is run at least once at the end; runs in between are Claude's call | stated plainly |

## What is in scope

1. `git mv` the 48 files. Add five `__init__.py` files and update the docstring of `backend/__init__.py`.
2. Rewrite every reference to a moved module in `t3toolbox/`, `tests/`, `docs/`, `examples/` and
   `README.md`. Counted today: about 1,600 import lines in three forms, 180 references to
   `t3toolbox.corewise`, 100 mentions of a file path such as `backend/probing.py`, and the dotted names
   in documentation links and cross-references.
3. Regenerate the "How do I" programs in `examples/howdoi/` from their pages with the guard's own update
   mode, so pages and programs stay identical.
4. `tests/test_import_graph.py`: update the paths its existing tests name, and add the one new test.
5. `docs/naming_conventions.md`: a short paragraph naming the five folders, placed with its module map.
   `docs/api_reference.rst`: paths only (the API pages themselves are generated from the tree).
6. One line in `dev/HANDOFF.md` giving the old-to-new mapping, and a note that the CHANGELOG entry for
   this move belongs to the documentation slice with the rest of the refactor's entries.

## What is not in scope

- `CLAUDE.md`: Nick is editing it. Left alone unless he asks for its paths to be fixed.
- Other files under `dev/` (the refactor documents cite old paths in many places; the archive is a record).
- T3Polynomial. Its port is already a planned slice and will pick up the new paths then.
- Renaming, splitting or merging any module; touching any function body, signature or docstring beyond
  the module paths written in it.
- The layout of `tests/`.

## The folder docstrings (for review)

Only the algebra's aim is in Nick's words. The others say what the folder holds.

`backend/__init__.py`:
> The backend: functions on raw core tuples and supercores. It is in five folders, each importing only
> from those before it: `base`, `algebra`, `sampling`, `optimization`, `reference`. Nothing is
> re-exported here; import the module you need, e.g. `from t3toolbox.backend.sampling import probing`.
> Module names follow the prefix grammar in `docs/naming_conventions.md`.

`base/`:
> Supporting utilities shared by the other folders: array-library dispatch and small helpers (`common`),
> the grouped-einsum interpreter (`contractions`), linear algebra on plain arrays (`linalg`), arithmetic on
> trees of arrays (`corewise`). The library's subject matter starts in `algebra`. Imports nothing else
> from the library.

`algebra/`:
> The tensor algebra: mathematical functions on arrays, tuples of arrays and integers, for Tucker tensor
> trains, tensor trains, frames and tangent vectors, in ragged form (`t3_`, `tt_`, `tv_`, `fv_`) and
> uniform form (`ut3_`, `utv_`, `ufv_`). Each function aims to be as close as possible to the
> mathematical function it computes. Imports from `base`.

`sampling/`:
> Sampling a tensor without forming it (entries, apply, probe), with jets, tangent forms and
> transposes, and the handling of sample data. The public functions (`probing`, `apply`, `entries`,
> `ut3_sampling`, `utv_sampling`) are thin: each makes one call to the engine (`sampling_variables`,
> built from `sampling_steps`). Imports from `base` and `algebra`.

`optimization/`:
> Optimization, whose main purpose is fitting Tucker tensor trains to sampling data: geometries, the
> least-squares objective, regularizers and the optimizers. The classes bind parameters to functions of
> the folders before this one; the optimizers are iterative algorithms built on those classes. Imports
> from `base`, `algebra` and `sampling`.

`reference/`:
> Dense definitions of the sampling quantities, written to be read and used as test oracles. The rest of
> the library does not import it.

## How it is done

One script (`dev/backend_folders/move.py`, kept with this plan as the record of what was done; the whole
folder goes to `dev/archive/` together when the change has landed) does the
moves and the rewrites, so the whole change can be thrown away and redone. Cases it has to handle, each
of which has bitten a past rename here:

- the three import forms, including the 93 lines of the form `from t3toolbox.backend import a, b`, which
  become one line per folder when `a` and `b` land in different folders;
- the same forms inside doctests and documentation code blocks;
- dotted names in prose, cross-references and page links;
- module names that are substrings of others (`linalg` in `t3_linalg`, `fitting` in `uniform_fitting`);
- names built from strings in two tests.

Whatever the script cannot do safely is fixed by hand and listed for Nick with the diff.

## How it is checked

While working (seconds each): every module imports; no old path is left anywhere in scope; every dotted
backend name written in the docs resolves to a real object; the "How do I" guard passes; the import-graph
tests pass.

At the end, once each, one at a time: the full suite, the slow tier (it reaches test modules and imports
the ordinary suite never loads), the module doctests, the page doctests, the examples, the documentation
build with warnings as errors. Runs in between are at Claude's judgement. Not run locally: the floor
environment; CI covers it after a push.

Prose is the hard part (Nick): a broken doctest fails loudly, a stale path in a sentence does not. So,
beyond the checks above, every line in scope that still names a moved module near the word "backend" in
a form the script did not rewrite (globs such as `backend/ut3_*.py`, brace lists, a module named in
running text) is listed and read by hand, and the list goes to Nick with the diff.

No reviewer agent: the scripted checks cover what a reviewer would look for in a pure move.

## Size, and when I stop

Expected: about 250 files touched, almost all one-line path changes; about two hours, most of it the
suite and the documentation build running. I stop and report instead of working around it if the script
leaves more than about 20 places needing hand edits, if any module turns out to need splitting to keep
the import rule, or if any test fails for a reason other than a path.

## Git

A branch `backend-folders` off `graded-messages`. Nothing is committed until Nick has looked at the
diff; then one commit, on his word. Pushing (which runs CI through pull request #26) is his call.

## Before starting

- Is any other session working in this checkout? The move touches most files that import the backend.
- Nick's uncommitted edits to `CLAUDE.md` come along onto the branch untouched.
