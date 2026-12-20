# Stage A3: three static checks of the comments

_2026-12-15, by the orchestrator, for the implementer of stage A3. Read `PLAN.md` sections 0 to 3 and 5 first, then
`docs/type_patterns.md`, then this page. `STATUS.md` says where the arc stands._

## The goal

Stage A2 checks a comment against the values that flow. Three things about a comment cannot be seen that way, and
each has gone wrong in this library before. Stage A3 adds a static check for each, as a test in the suite. Nothing
a user sees changes: no file under `t3toolbox/` or `docs/` is edited and no comment is rewritten. The outcome is
three tests, each with a committed list of today's findings, and a report of those findings.

All three read the library's signature comments through the reader of stage A2
(`tests/_signature_comments.py`; the command `tools/signature_comments.py corpus` shows what it yields). A comment
the reader cannot read, or that has no space, is skipped by the checks that need it (`PLAN.md` P12).

## 1. A comment agrees with itself

A comment's parts constrain each other. The check reads the parsed pattern (`TypePattern`: `.name`, `.space`,
`.tags`, the body) and reports each disagreement.

| The comment says | So its body must |
|---|---|
| a space with the factor `P` or `P*` | lead with a jet block, `F` or `F_in[i]` |
| no `P` | not lead with a jet block |
| the factor `V_i` or `V_i*` | be per mode, with last axis `(N[i],)` (beside a bracketed right leg, the axis before it) |
| `X` or `X*` | have the shapes of a tangent's or a corewise tangent's coordinates (the Tucker block `(nU[i], N[i])` or `(n[i], N[i])`; the TT block three axes with a Tucker rank in the middle), after its stacks |
| `index^d` | be per mode, with the tag `int` |
| `ℝ` | have no mode axis |
| a name that is a registered sampling variable (a row of `_SHAPES` in `backend/sampling/sampling_variables.py`: `z`, `mu`, `nu`, `xi`, `eta`, `Jp`, `r`, `w_tilde`, ...) | agree with the row: a sequence of `d+1` for a bond variable and of `d` for a site or mode variable (or one member of it, where the function is a step at one site); jet axes present unless the row says none; the last axis the row's size letter (`rL`, `rR`, `nD`, `nU`, `N`; `rG` is the point's bonds, written out). By kind, `_KIND_SHAPES` |
| stacks | appear in the order `W`, `K`, `C` (`STACKS`) |

`SPACES` in `type_patterns.py` says in words what block each space occupies; the table above is its formal
reading for this check. Where a row of the table is wrong about the library's conventions (read
`docs/sampling_variables.md`, the section "Types", and `docs/reading_signatures.md`), the conventions are right:
correct the check and say so in the report.

## 2. Families across the seam

A return may name a size that no input binds (the kept rank of an SVD). It is suspicious when both of these hold
for one function: some input binds a family that no return uses, and some return uses a family that no input
binds, of the same sort (both mode families, or both bond families). That is one family written two ways: the
return comment of `t3_zeros` writes the TT cores as `(rLi, ni, rR(i+1))` where the inputs give `r`
(`PLAN.md` section 12). The check lists every function where this holds, with the two families. Functions whose
return really has new families (an SVD's kept ranks; a frame made from a T3, whose `rL`, `rR` come from `r`) will
be on the list too: that is expected, and the committed list separates "looked at, intended" from "a comment to
correct in Part B", each with a few words.

## 3. Flow

A value of one declared space is not passed where another is due. Static, by reading source: within one function
body (and one doctest, and one example script), a name assigned from a call whose return comment declares a space,
then passed directly as the argument of a call whose parameter comment declares a different space. Only direct
passes are seen; that is accepted. The scope is `t3toolbox/`, `examples/`, the doctests in docstrings, and the
code blocks of `docs/**/*.md`.

- The old prototype is `dev/validator/prototype/duality/lint_flow.py` (207 lines; its output beside it). It
  found no wrong flow inside the library, 32 flows in examples of which 2 are wrong and still there
  (`examples/fit_hilbert_from_apply_derivatives.py:145` and its `_flat` twin pass a `Y*` where a `Y` is due), and
  46 in doctests. Renames since then have partly blinded it
  (`scouting_2026-12-14/4_engine_duality_coming_work.md`). Use it as a reference for the approach.
- Methods of the frontend classes are resolved by name where the name is unambiguous across the library's classes;
  where it is not, the pass is skipped and counted.
- The two examples stay as they are: whether they change is the maintainer's decision. They are on the committed
  list of findings.

## How each check is committed

Each check is a test that computes its findings and compares them with a committed list (plain data: a JSON file
or a dict in the test file), as the ratchet of A2 does: a finding not on the list fails the test, and so does a
listed finding that no longer occurs, with the command that rewrites the list. Each listed finding carries a
status in a few words (`to correct in Part B`, `intended`, `the maintainer's decision`), written by you from
reading the function. Do not mark a finding "intended" without having read the code it is about.

## The report

`dev/validator/a3_findings.md`, generated by a command in `tools/` (extend `tools/signature_comments.py` or add a
file beside it): for each check, the counts (comments or functions examined, skipped and why, findings) and a
table of the findings with the comment as written, as read, and what disagrees.

## Expected size, and how to work

- Roughly 150 to 250 lines per check, tests of the checks themselves (each rule on a small synthetic comment or
  source, one passing and one failing) 200 to 300, the report command about 100. If it grows well past this,
  stop and say why.
- Environment: Python `/home/nick/miniconda3/envs/t3toolbox/bin/python`, `PYTHONPATH` the repo root; Python 3.9
  and numpy 1.22 must also work.
- The machine is small and other agents may be running tests: run only your new test files, the A2 tools' tests
  (`tests/test_signature_comment_tools.py`, `tests/test_signature_comment_ratchet.py`), and
  `tools/check_signature_columns.py` on new files. Never the whole suite.
- Do not edit any file under `t3toolbox/` or `docs/`, or `examples/`. Do not rewrite any comment. Do not add
  anything to the language or to the vocabulary: where a check needs a declaration the vocabulary lacks, list it.
- You may extend `tests/_signature_comments.py` where a check needs something more from the reader; keep its
  existing tests passing and its ratchet baseline unchanged.
- No commit, no push, no `git add`, no `git mv`, no helper agents. Leave the work in the working tree.

## The final message

Return the report as your final message, in markdown (do not rely on a report file for this): the files, with
line counts; how to run each check; for each check its counts and its ten most telling findings; every row of the
table in section 1 that you corrected, and why; what could not be checked and why; decisions a reader might have
made differently; what was noticed and left alone.
