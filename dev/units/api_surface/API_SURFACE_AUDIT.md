# To do after the matcher arc: an audit of the complete API surface

_Opened 2026-12-15 at the maintainer's request ("some time after this arc is complete"). Not started, and not part of
the matcher arc. Work to do with him: what a user can call is his decision._

## Why

"Historically we have been overly broad in what functions we make public, which is making these decisions more
difficult." Everything in the backend without a leading underscore counts as public today (the README calls the
backend "a first-class, fully documented surface"), so each change to what a helper accepts has to be weighed as if
a user might rely on it.

## What was settled on the way (2026-12-15)

Three classes, read one function at a time:

| Class | Public? | Examples |
|---|---|---|
| mathematics | yes | `truncated_svd`, the directional SVDs and their pairs, the corewise lifts |
| tools for our conventions, where a user meets them | yes; "arguably the most important tools for the user, since they can't lean on the mathematical meaning to figure out what to do" | the `check_*` functions of `packing.py`; `partition_static`, `rebuild_static` |
| plumbing: serves our conventions where a user never meets them | no: out of `__all__`, and the module's docstring says so | `xcat`, `tt_boundary_is_open`, `require_open_or_size_one` |

- **No simple metric decides.** He warned against "used in an example" and "computes something with the library's
  objects" as tests: they "would exclude a huge amount of things which are useful to users". Usage counts are not
  evidence that a function should go.
- In doubt, a function stays public.

## What has been read so far, and what has not

- About 90 backend functions, the ones that neither the user docs nor the frontend name, were read for their purpose.
  The plumbing agreed among them is listed in `carried_over.md` beside this page (copied from the matcher arc's
  `workshop_2026-12-14/OUTCOMES.md`, "Settled (2026-12-15): three classes, not two") and was marked during that arc.
- **Not read: the other 450 or so backend functions, the frontend's classes and methods, and the module-level data.**
  The first group may hold plumbing too.

## Questions for the audit

1. Which class is each public name in? Which are plumbing, and which belong together under one clearer name?
2. Is each tool for our conventions named on the user page where its convention is met? On 2026-12-15 no user page
   named the `check_*` functions looked up, `partition_static` or `rebuild_static`. (The matcher arc's stages B5 and B6
   are to fix those.)
3. Does the API reference show what `__all__` says, and nothing more?
4. Does the README's sentence on the backend still say what is meant?
5. What is said to users about names that stop being public: a changelog entry, a deprecation, or nothing?

Related, still open: `OPEN_QUESTION_extension_surface.md` (what extension the fitting layer is meant to support).
