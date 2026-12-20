# Stage A2: the tools that read the comments

_2026-12-14, by the orchestrator, for the implementer of stage A2. Read `PLAN.md` sections 0 to 3, 5 and 6 first,
then `docs/type_patterns.md` (the language as built in A1), then this page. `STATUS.md` says where the arc
stands._

## The goal

After A2 we know, for every function of the library: whether each of its signature comments can be read as a type
pattern; and whether what the comment says is true of the values the test suite passes in and gets back. Nothing
a user sees changes: no library file is edited, no comment is rewritten. The outcome is a set of tests and tools,
and a report of findings for the maintainer.

Three things are built, on one shared reader:

| Piece | What it does |
|---|---|
| the reader | finds every signature comment in `t3toolbox/` (each parameter, each return element) and turns it into a `TypePattern`, or says why it cannot |
| the ratchet | a test holding, per file, the number of comments that claim a shape and cannot be read. The number may only go down |
| test mode | a switch, off by default, under which every library function's arguments and returns are matched against its own comments while the ordinary suite runs. It records and never raises. From its records: the comments that are false, the functions whose accepted inputs differ from their comments, and the functions whose parse leaves a block of groups unsplit |

## The reader

- Start from `dev/validator/tools/extract_signature_comments.py` (how comments are found: trailing comments with
  continuation lines, one return element per line inside a `typ.Tuple[...]`) and
  `dev/validator/prototype/lint_comments.py` (the rewrite rules of the older survey, with their counts in
  `scouting_2026-12-14/1_signature_comment_corpus.md`). They are references; the old grammar is not the language.
- Put it where both tests and command-line tools can import it, following the repository's precedent for test
  helpers (`tests/_typing_laws.py` is one). A thin command in `tools/` prints the corpus and the classification.
- Each comment is put in one class:

  | Class | Meaning |
  |---|---|
  | words | it claims no shape, value or container (a description). Not counted, not checked |
  | read | `type_pattern` reads it, as written or after the rewrites below. Keep the list of rewrites applied |
  | unreadable | it claims a shape and cannot be read. Counted by the ratchet, with a short reason |

- **The rewrites** are the older spellings of `PLAN.md` 3.8, turned into the canonical language: the glued
  families `Ni`, `r(i+1)`, `r0`, `rd`, `rL0`, `rRd`; `(N0,...,N(d-1))`; `stack_shape` as the group `C` where the
  function has a stack of base points and `stack` otherwise (if that cannot be told, `stack`); `[K]` as `K`; a
  bracketed leg `[rL0]` as `[(rL[0],)]`; `or None` as an alternative; a role before the body without its colon;
  prose after the body without its `;`. They live in the reader, not in the library: `type_patterns.py` reads
  the canonical language only and stays as it is.
- A rewrite must not guess. Where a comment can be read two ways, it is unreadable, with the reason. A wrong
  reading would later show up as a false finding, so every finding in the report shows the comment as written,
  the pattern it was read as, and the rewrites applied.
- Weaker readings, marked as such in the records: `[W]` with no guard where no boolean parameter decides it (try
  it present and absent; pass if either fits); a shape that depends on the kind, written
  `probe ...; apply ...; entries ...` or with bars (pass if any alternative fits).
- A tuple of parts whose comment omits its lengths (83 of 87 do) is read with `each len=d`, and the omission is
  recorded as a rewrite.

## The ratchet

A test that computes, per file of `t3toolbox/`, the number of unreadable comments, and compares it with a
committed baseline (plain data: a JSON file or a dict). It fails when a file's count is above its baseline, and
also when it is below, with a message giving the command that rewrites the baseline; so the baseline always
states the present and each improvement is a deliberate one-line change. A new file has baseline 0.

## Test mode

- **Off by default**, with no effect at all on an ordinary run. On with an environment variable (so that xdist
  workers inherit it), read in `tests/conftest.py`. Propose the variable's name; it is recorded in the report.
- When on, before tests run, every function and method defined in `t3toolbox` that has at least one comment of
  class "read" is replaced by a wrapper, in every module namespace and class that holds that same function
  object (names bound by `from x import f` included). What cannot be reached this way (a function captured in a
  closure or a `partial` at import, a function already wrapped by a decorator, a scan body) is left alone and
  listed.
- The wrapper binds the call's arguments by name, then:
  1. matches the inputs: one `match_types` call with every parameter whose comment was read;
  2. calls the function;
  3. if it returned, matches the inputs and the returned values together in one call, so that a return's sizes
     are compared with the inputs'.
  It records and never raises; whatever the function returns or raises passes through untouched.
- **What the wrapper supplies beyond the arguments:** each boolean parameter as a flag of its own name;
  `left_open` and `right_open` from parameters named `left_boundary` and `right_boundary` (also when their own
  comments could not be read); `F` from a parameter named `order` (`tuple(n + 1 for n in order)`). Any other
  value a pattern needs and the call does not supply makes that call "not checkable", with the reason.
- **What is recorded**, keyed by function and by the first line of the message, with a count and one example:

  | Record | Meaning |
  |---|---|
  | inputs fit, returns fit | nothing to report; counted |
  | inputs refused, the function raised too | the comment and the code agree; counted |
  | inputs refused, the function returned | the accepted inputs differ from the comment: the comment is false or stricter than the code |
  | inputs fit, returns refused | a return comment (or an input comment) is false |
  | not checkable | the matcher raised `SyntaxError`, or a needed value was missing: why |
  | a block left unsplit | the function is on the list of unpinned splits (`PLAN.md` P1), with the block |

  Each xdist worker writes its own file at the end of the session; a command merges them into the report.
- It must work when a function is called while jax traces it (the arguments are tracers; only shapes are read)
  and must not change what `jit` caches.
- **Cost.** Measure the suite's time with the mode off and on. It decides later whether the mode runs in CI or as
  a release gate; that is the maintainer's decision, so report the numbers and do not wire it into CI.

## The report

Generated by a command, into `dev/validator/a2_findings/` (`report.md` and the merged records as JSON). Tables:

1. Totals: comments by class, per backend folder and for the frontend; functions wrapped, called by the suite,
   never called.
2. Return comments false of a value the suite passes, grouped by function, with the comment as written, as read,
   the shapes, and the message.
3. Functions whose accepted inputs differ from their comments, likewise.
4. The functions with an unsplit block.
5. Not checkable, by reason.
6. Unreadable comments, by reason, with counts per file (the ratchet's baseline).
7. What the mode could not wrap.

The dense reference (`backend/reference/`) is read and checked like any other folder. It has no stack `C`.

## Expected size, and how to work

- Roughly: the reader 400 to 600 lines; the ratchet test under 100; test mode 300 to 400; the report command
  about 200; tests of the tools themselves (the reader on small synthetic sources, each rewrite once, the wrapper
  on a toy module with one true and one false comment) 300 to 400. If it grows well past this, stop and say why.
- Environment: Python `/home/nick/miniconda3/envs/t3toolbox/bin/python`, `PYTHONPATH` the repo root; Python 3.9
  and numpy 1.22 must also work. The gate script needs `PATH=/home/nick/miniconda3/envs/t3toolbox/bin:$PATH`.
- The machine has 13 GB and 4 cores. Develop on a handful of test files (`tests/test_boundary_arguments_t3.py`,
  `tests/test_sampling_stacks.py`, one frontend file, one uniform file). The whole suite under test mode is run
  at most three times in all, on four workers (`-n 4`), with nothing else heavy running, and never the whole of
  `tests/test_dispatch.py` beside another run. A whole-suite run takes 15 to 35 minutes.
- Do not edit any file under `t3toolbox/` or `docs/`. Do not rewrite any comment. Do not add anything to the
  language: if a comment needs a form the language lacks, it is unreadable and its reason says so.
- Do not spawn helper agents. Do not commit or push, and do not use `git add` or `git mv`; leave the work in the
  working tree.
- Small and medium decisions inside the tools are yours; note the few a reader might have made differently.

## Done when

- the tools' own tests and the ratchet pass, and `tests/test_import_graph.py` still does;
- an ordinary run of a few test files is unchanged with the mode off (same counts, no measurable slowdown);
- the whole suite has run once under test mode with the same pass and fail counts as without it, the cost is
  measured, and the report is generated;
- `tools/check_signature_columns.py` passes on any new Python file that has signatures.

## The final message

Return the report as your final message, in markdown (do not rely on a report file for this): the files
created, with line counts; how to run each tool; the cost; the headline numbers of the findings report and its
ten most telling findings; what the reader's rewrites could not handle, by kind; any place where the language of
A1 or `match_types` got in the way or looked wrong; decisions a reader might have made differently; what was
noticed and left alone.
