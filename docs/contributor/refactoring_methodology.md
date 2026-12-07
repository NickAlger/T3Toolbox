# Refactoring and rename methodology

Mechanics for renames, module moves, and file re-shelving in this codebase; each item comes from a
real mistake. [`naming_rules.md`](naming_rules.md) says what to know about names; this note says *how*.

## Before you start

- **Exhaustive inventory first.** Grep every inbound reference to the tokens/files you will
  touch — code, tests, docstrings, docs prose, `CLAUDE.md`, `dev/` — before changing anything. For
  a file move, plan the reference sweep from the inventory: build failures find only some of the
  references.
- **Inventory BOTH import forms**: `import x.y as z` *and* `from x import y as z`. A missed
  `from`-alias once silently broke the uniform seam.
- **Plan longest-token-first substitution order**, so substring collisions cannot fire; renames
  of bare names that other layers share must be **word-bounded and module-scoped**.
- **A module move must respect the folder strata**: `tests/test_import_graph.py` checks that a module
  imports only from its own folder and the ones above it.

## During the rename

- **Frontend-method collisions need scoped renames.** Many backend names double as frontend
  method names (`apply_corewise_transpose`, `retract`, `rank_adjustment_sweep`); those need
  *qualified* (alias-scoped) renames, with bare renames only inside the defining module — a blind
  bare rename mangles the frontend.
- **Substring module names need lookbehinds** (`t3_svd` ⊂ `ut3_svd`).
- **`getattr(module, 'name')` string references are invisible to token renames** — the suite
  catches them, loudly; expect and fix them rather than being surprised.
- **Slash-glob prose** (`t3_probe/apply/entries`) and **brace-glob docstrings**
  (`probing.{a,b,c}_*`) never match a token sweep — find and fix them by hand.

## Running the checks

- `pytest ... | tail` reports the *pipe's* exit status, not pytest's — use `set -o pipefail`, or
  capture the status directly.
- Leave tracked files alone while tests run: a run on a tree that is changing checks neither version.
- The docs build with `sphinx -W` (zero warnings) is what catches missed cross-references after a
  change to docstrings, doc pages, or file locations.
- Two editors on one file lose each other's edits; different files in parallel is fine.
