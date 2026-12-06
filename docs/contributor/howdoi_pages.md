---
orphan: true
---

# Writing a "How do I ...?" page

The pages in `docs/howdoi/` each answer one task: "How do I do arithmetic with Tucker tensor
trains?", "How do I round a T3?". They are organized around what a user wants to do, not around
the modules of the library, so one page shows the same task in every layer that supports it.

This page says how to write one. **Read the exemplar first:
[How do I do arithmetic with Tucker tensor trains?](../howdoi/arithmetic.md)**, and its source,
`docs/howdoi/arithmetic.md`. A new page should look like it.

## The reader

A reader arrives with a task. They want to confirm they are on the right page, find the line for
their case, copy code that works, see what it prints, and follow a link if they need more. Many
read only the table at the top.

## Principles

In priority order.

- **A. Be helpful to users of the library.** This outranks everything below.
- **B. Get to the point.** Brevity and clarity.
- **C. Show, don't tell.** Some telling is fine; showing comes first.
- **D. Copy and paste.** A reader copies snippets from the page into their own code.
- **E. Automatic drift guards.** A tool checks the page against the library.
- **F. Complete programs.** Every self-contained unit of code is also a standalone program.
- **G. Links, links, links.** To other pages and to the API reference.
- **H. Within reason.** Use judgment. Follow the spirit of these rules, not the letter.

## The layers

A user works in one cell of {ragged, uniform} × {T3, tangent vector} × {frontend, backend}.

- **Ragged or uniform.** `TuckerTensorTrain` holds tuples of differently shaped cores.
  `UniformTuckerTensorTrain` holds padded supercores plus masks, for `jit` and GPUs.
- **T3 or tangent vector.** A T3, or a `T3Tangent` (a frame plus variations). These two are the
  default scope. Add frames and variations on their own, or weights, only when the task is about
  them or a user would be stuck without them; otherwise a one-line pointer is enough.
- **Frontend or backend.** The classes, or the plain functions in `t3toolbox.backend` that act on
  the raw arrays the classes hold (`.data`). Some users work only in the backend. **Treat the
  backend-only user as a first-class citizen**: every backend spelling gets a table cell and code
  that runs it.

Stacking (a batch of objects held in one object) cuts across all of them.

Cover the cells where the task exists. Where it does not, say so: a table cell reads "none".

## Research before writing

Most of the work is finding out what the library does.

- **Find every way to do the task, in every layer.** Read the frontend class, follow each method
  to the backend function it delegates to, and look for the uniform and tangent twins.
- **Then look past the task's own functions.** Ask what else a person doing this task will need:
  the diagnostic that tells them whether it worked, the clean-up they will want afterwards, the
  neighbouring operation they will reach for next. Consider each for the page. The rounding page
  brings in `minimal_ranks` and `squash_tails`, which are not rounding functions but which anyone
  rounding will want. The arithmetic page has a section on rounding, because arithmetic grows the
  ranks and the reader's next question is how to bring them down. Include what a user would be
  glad to find, keep it brief, and link to the page that covers it in full. A page that lists
  exactly the task's functions in each layer and stops is not finished.
- **Run everything.** Check each operation against dense ground truth (`to_dense()` and numpy).
  Do not trust a docstring, an existing docs page, or your own expectation without running it.
  The rounding page's first draft repeated a sentence from an existing page that turned out to be
  false.
- **Check a stated bound against the library's own.** If the page states an error bound or other
  mathematical fact, find where the library documents and tests it
  (`docs/contributor/t3svd_verification.md`, the docstrings, `tests/`) and make the page agree.
  Test it over many seeds and several shapes, not on one example.
- **Choose example inputs with care.** A behaviour can hold on one input and fail on another. Use
  ranks that are minimal, so rank changes read cleanly, and prefer the inputs the docstrings use.
- **Note what surprises you.** A missing operator, a misleading error, a silent wrong answer.
  Report these to the maintainers; do not paper over them. Show the ones a user will meet (see
  [Judgment calls](#judgment-calls)).
- **Keep scratch scripts out of the repository.**

## Anatomy of a page

1. `# How do I ...?`, then the back link `[← All "How do I ...?" pages](index.md)`.
2. The answer, in two or three sentences.
3. One or more tables that map the whole task: rows are operations, columns are layers, usually
   Frontend, Ragged backend, Uniform backend. Use one table per kind of object when the operations
   differ. The frontend spelling is usually the same on ragged and uniform objects; mark the
   exceptions ("ragged only"). Each column heading links to the section that runs that column,
   and each cell links to the API reference.
4. Frontend sections, building up from the simplest case: the ragged T3 first, then stacked,
   uniform and tangent vectors, as the task requires.
5. Backend sections that mirror the frontend ones.
6. `## See also`: related pages, ending with the back link.
7. `## API reference`: a link to everything the page uses, grouped by class and backend module.

**The tables are the map; the sections run the columns.** A user of any cell finds their line in
the table and reaches running code in one click.

Depart from this when the task calls for it.

- On the page about [converting between ragged and uniform](../howdoi/ragged_uniform.md) the task
  is the same two calls for every kind of object, so its table rows and its sections are kinds of
  object, not operations.
- Some tasks do not live on the layer grid at all: a backend tool that acts on plain arrays has no
  frontend spelling and no ragged or uniform form. Then the columns are whatever the reader
  chooses between (the functions, the variants of one function), the introduction says in a
  sentence that the grid does not apply, and the frontend methods built on the tool appear as
  neighbours. Name the programs `<page>_<topic>.py`.

Use `##` and `###` headings only (deeper ones get no link anchor), keep them to plain words (no
code, symbols or arrows), and make each unique on the page. A heading's anchor is its text in lower case with punctuation
removed and spaces turned to hyphens: `### Add, subtract and scale` is `#add-subtract-and-scale`.

Then add the page to the landing page, `docs/howdoi/index.md`: a bold question, a few deep links
to its sections, and an entry in the `toctree` at the bottom.

## Code, output and programs

A page is plain markdown, and it is the single source of truth. Code is written once, on the
page. The outputs and the standalone programs are generated from it.

````markdown
## Tucker tensor trains

Complete program: [rounding_t3.py](../../examples/howdoi/rounding_t3.py)

```python
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results
```

### Round losslessly

```python
z, _, _ = (x + x).t3svd()
print(np.allclose(z.to_dense(), 2 * X))
```

```text
True
```
````

- **Code** goes in ```` ```python ```` blocks, with no interpreter prompts. Every python block on
  the page is run.
- **A program** starts at a link to `../../examples/howdoi/<name>.py`. Every python block after
  it, up to the next such link, belongs to that program, in page order. Name it
  `<page>_<layer>.py`. The usual grain is one program per table column.
- **Every program stands alone.** Its first block has the imports, `np.random.seed(0)` and the
  setup. Repeating a few setup lines in each program is intended: a reader who lands mid-page from
  a link must see complete code.
- **Output** goes in a ```` ```text ```` block directly under the block that printed it, with
  only blank lines between. Never write it by hand. Write the code, run the guard with `--update`,
  and it inserts or replaces the output.
- **Output must be the same on every machine.** Print shapes, ranks and booleans
  (`np.allclose(...)`, `np.isclose(...)`). Avoid raw floats and arrays of floats; where a number
  helps, print it through an f-string with one or two digits. Avoid tuples of numpy scalars, which
  print differently across numpy versions. For a claim about size or speed, print a comparison
  (`size_at_order_5 == size_at_order_3`), never the measurement.
- **Keep the dense checks**, such as `np.allclose(z.to_dense(), X + Y)`. They say exactly what an
  operation means, and they are the test.
- **Show an exception with `try` / `except`** that prints a line, so the program runs to the end.
  Print the library's message when the message helps the reader, and a line of your own otherwise.
- **Conventions:** `import t3toolbox as t3t`; shape `(10, 11, 12)`; `x`, `y` for T3s and `X`, `Y`
  for their dense copies; `u`, `v` and `U`, `V` for tangent vectors; `ux` for a uniform object;
  `xs` for a stacked one.
- **Keep optional packages out of a program that does not need them.** Put code that needs jax in
  a program of its own, and code that needs scipy or optax in another. The guard skips a program
  whose optional package is not installed, so the remaining programs are still checked there. Code
  that uses jax must run on the oldest jax the library supports as well as the newest.

## Links

- **Another docs page:** `[Batching and stacking](../batching_and_stacking.md)`. A section of
  one: `(../file.md#heading-anchor)`. A section of this page: `(#heading-anchor)`. Another
  how-do-I page: `(rounding.md)`. Link to a sibling page instead of repeating it.
- **The API reference:** an ordinary markdown link whose target is `#` and the dotted name of the
  place the object is defined.

  | To link | Write |
  |---|---|
  | a method | `` [`t3svd`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd) `` |
  | an operator | `` [`x + y`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.__add__) `` |
  | a dataclass field | `` [`tucker_cores`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.tucker_cores) `` |
  | a backend function | `` [`t3_add(x, y)`](#t3toolbox.backend.algebra.t3_linalg.t3_add) `` |
  | a module | `` [`corewise`](#t3toolbox.backend.base.corewise) `` |
  | a method of `MANIFOLD` | `` [`MANIFOLD.inner`](#t3toolbox.manifold.ManifoldGeometry.inner) `` |

  The last row is the trap: `MANIFOLD` is an instance, and its methods are defined on the class
  `ManifoldGeometry`. The guard tells you the right name when you get it wrong. Do not use
  `{py:...}` roles: a dead one fails silently, and they do not render on GitHub.
- **Link an operator or a name where the target is clear.** Leave it unlinked where the prose is
  deliberately generic across layers: `+` in a sentence about T3s and tangent vectors alike.

## The drift guard

`docs/howdoi/check_howdoi.py` checks that:

1. every program runs, in a subprocess, as a user would run it;
2. every block prints exactly what the page shows;
3. each program file in `examples/howdoi/` equals the code on the page;
4. every API link names something that imports, by its defining name;
5. every relative link points at a file that exists;
6. no program file is left that no page links to.

Run it from the repository root with the project's Python:

```text
PYTHONPATH=$PWD python docs/howdoi/check_howdoi.py --update docs/howdoi/<page>.md   # write outputs and programs
PYTHONPATH=$PWD python docs/howdoi/check_howdoi.py docs/howdoi/*.md                 # check; must print "ok" for every page
```

After `--update`, **read the outputs it wrote**. A `False` where you expected `True` means the
code or your understanding is wrong; the output is not. Never edit a file in `examples/howdoi/` by
hand, and delete one only when its page no longer links to it.

The Sphinx build (`python -m sphinx -W --keep-going -b html docs <out>`) is the second guard: it
fails on an API link or a heading anchor with no target. It is slow, so run it once at the end.

Until the guard runs in CI, run both by hand before committing a page.

## Judgment calls

- **How much to show by code.** There is no hard rule. A claim shown by code is tested from then
  on, and a claim in prose can go stale without anyone noticing. Against that, every snippet
  makes the page longer. Decide case by case, with principle A as the guide: what helps the user
  most. Behaviour a user will rely on or trip over deserves code. A rationale or a passing remark
  can stay prose, or go.
- **Warts.** When something raises, is missing in one layer, or silently gives a wrong answer,
  and a user is likely to meet it, show it with code and show what to do instead. The exemplar's
  "What raises" and "gauge first" sections do this. When the library is later fixed, the guard
  fails, which is the prompt to update the page.
- **One spelling for all layers.** Do not teach a spelling that works in one layer if another
  works in all. The exemplar scales tangent vectors with `0.25 * u`, never `u / 4`, because only
  one of the tangent classes has `/`.
- **No function for it.** If a layer has no function for an operation but a short expression does
  the job, put the expression in the cell. If there is no reasonable way, write "none".
- **No backend constructor.** Look hard before concluding that the backend cannot build an input:
  it can build frames (`t3_orthogonal_representations`) and random variations
  (`fv_variations_randn`, then a gauge projection). Where it truly cannot, or where building the
  input is beside the point of the page, build it in the frontend and take its `.data`.
- **No new algorithms.** A page documents what the library does. If the task needs something the
  library does not have, say so in a sentence and report it to the maintainers as a feature idea.
- **Length.** As short as covers the task. The exemplar is long because arithmetic exists in
  every cell; a page about a narrower task should be shorter.
- **Areas under change.** Leave out a part of the API that is being reworked, and tell the
  maintainers what was left out so it can be added later. The "Current state" section of the
  repository's `CLAUDE.md` says what is being reworked; ask a maintainer if unsure.

## Writing

Write plainly and briefly, in your own voice. Say what a thing does before how. A lead-in
sentence says what the next block shows; it does not narrate the code line by line. Prefer a table
to a paragraph that lists cases.

Use the library's own vocabulary, so the page connects to the reference pages it links to: the
names in the [glossary](../glossary.md), and the letters the reference pages use (the frame stack
`C` and the tangent stack `K`, the padded sizes `N`, `n`, `r`). Define each term where it first
appears, in a clause.

## Checklist

- [ ] Every way to do the task, in every layer, found and run against dense ground truth.
- [ ] Neighbouring functions a user of this task will want considered, and the useful ones included.
- [ ] Title, back link, short answer, tables with linked column headings and cells.
- [ ] Frontend sections from the simplest case up; backend sections that mirror them.
- [ ] Each program stands alone, and is named `<page>_<layer>.py`.
- [ ] Outputs written by `--update` and read afterwards; nothing unexpected.
- [ ] Stated bounds agree with the library's documented and tested ones.
- [ ] See also and API reference sections; sibling pages cross-linked.
- [ ] Page added to `docs/howdoi/index.md`.
- [ ] The guard prints "ok" for every page; the Sphinx build has no warnings.
- [ ] Surprising library behaviour reported to the maintainers.
