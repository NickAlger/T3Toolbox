# Renaming and moving

For someone about to rename a function, module or file, or move a module between folders. What to
know about the names themselves (which parts of a name carry meaning) is in
[`naming_rules.md`](naming_rules.md); this page is about doing the change without breaking anything.

## The goal

A rename is done when every reference to the old name has changed and nothing else has. Several
kinds of reference are invisible to a find-and-replace on the token; each hazard below has broken
something here.

## Before you start: the inventory

Grep every reference to the names and files you will touch (code, tests, docstrings, doc pages,
`CLAUDE.md`, `dev/`) before changing anything, and plan the sweep from that list. A failing build or
test finds only some of the references; prose and docstrings fail nothing.

| What a plain token sweep misses | Example | How to catch it |
|---|---|---|
| An import alias | `import x.y as z` and `from x import y as z` both rename the module locally; a missed `from`-alias once silently broke the ragged/uniform seam | Inventory both import forms |
| A name inside a longer name | `t3_svd` inside `ut3_svd` | Match whole words (`\bt3_svd\b` does not match inside `ut3_svd`), and substitute the longest tokens first |
| A frontend method with the same name | the method `x.rank_adjustment_sweep()` beside `t3_rank_adjustment_sweep`; `retract` on every geometry and tangent class | Rename bare names only inside the defining module, and qualified (`module.name`) references elsewhere |
| A string reference | `getattr(m, 'tv_%s' % kind)` in `tests/test_sampling_typed.py` | The tests fail loudly on these; expect them |
| Globbed prose | `t3_probe/apply/entries`, `probing.{a,b,c}_*` | By hand: read the inventory |

A module that moves must still import only from its own folder and the folders above it
(`tests/test_import_graph.py` checks this).

## Checking the result

- **The docs build** with warnings as errors (`python -m sphinx -W --keep-going -b html docs
  docs/_build/html`, as in CI) is what finds missed cross-references in docstrings and doc pages.
  The test suite does not look there.
- **Read the test's exit status, not the pipe's.** `pytest ... | tail` reports `tail`'s status, so a
  failing run looks green. Use `set -o pipefail`, or capture the status directly.
- **Leave the tree alone while tests run.** A run over files that are changing checks neither
  version.
- **One editor per file.** Two agents editing the same file lose each other's edits; different files
  in parallel are fine.
