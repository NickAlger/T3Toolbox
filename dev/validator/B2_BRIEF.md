# Stage B2: `backend/base/` parses its arguments

_2026-12-15, by the orchestrator, for the implementer of stage B2, the first slice that converts function bodies.
Read first: `PLAN.md` sections 1 to 4, section 6 ("A slice is done when"), section 7 (converting one function),
section 9 (when to stop); `WORKED_EXAMPLES.md` (example 2, `left_svd`, is in this slice); `docs/type_patterns.md`;
the last two sections of `workshop_2026-12-14/OUTCOMES.md` (the maintainer's answers at the two check-ins). Then
this page._

## The goal

Every public function of `t3toolbox/backend/base/linalg.py`, `corewise.py` and `common.py` that has implicit type
constraints opens with a parse of its arguments by `match_types` and uses what the parse returns; its signature
comments are written in the canonical language and are true; a wrong input is refused by name where today it
gives a numpy error or a wrong answer. `contractions.py` is not part of this slice (stage B1 made it exact), and
`type_patterns.py` is changed only if this slice finds a defect in it (report it; fix it only if it is small and
clear).

## The rules that the maintainer has set

1. **A parser, used at the top of the function** (P1, P2, P14): an explicit `match_types` call in the body, kept
   in step with the comments. The body reads sizes from the result in place of reading shapes.
2. **Which functions parse is judged case by case** (P5): a body that is `contract` strings is parsed by them
   and gets no call (its comments are still made canonical); a trivial one-array helper need not parse; a public
   one usually does, for the refusal. List every public function you did not give a call, with the reason.
3. **Hoist and let helpers disappear** (P6): a helper that only validates or reads sizes is replaced by its
   caller's parse. List what you removed.
4. **Do not bloat the language** (P7): a one-off condition is a note in the comment and a line of Python on the
   parse result. If a function cannot be stated without a new form, stop and report (section 9 of the plan).
5. **Comments spell their shapes out** (the maintainer, twice): named patterns are for the calls, not for the
   comments. One signature at a time, columns straight (`tools/check_signature_columns.py --changed FILES`), no
   scripted rewrite. A comment answers "what is this?"; what the function does with it goes in the docstring.
6. **`stack`** is the word for leading axes the function does not tell apart; a named stack (`C`, `K`, `W`) is
   used where the function does tell them apart. Sequence in, tuple out (P9), and the annotation says so.
7. **Inputs accepted today beyond the comment are judged function by function** (the maintainer at check-in 2;
   there is no default). For each function, write in a line what it computes, then put each such input in one of
   three classes:
   - (i) the function's mathematics has it (a value the same for every element of a stack, as the scalar `eps`
     of `damped_pseudo_inverse` on a stacked matrix; an operand with an extra leading stack; `None`; a default):
     write it into the pattern, as an alternative, as two named stacks, or with `~`;
   - (ii) a looser container for the same value (a list for a tuple): it stays accepted;
   - (iii) no meaning can be given to it: do NOT refuse it on your own judgement. Leave the function accepting
     it, and list it in your report for the maintainer, with what the function does with it today.
   Nothing that works today is refused without being on a list in your report.
8. **Known false comments in this slice** (`a2_findings/report.md` section 2; `PLAN.md` section 12): the
   singular values of `right_svd` and `up_svd` are commented `shape=(nx,)` and carry the stack; `left_svd`'s
   `rtol` comment contradicts `truncated_svd`'s; the rank-range comments are false (the code clamps). Correct the
   comment to what the code does; where you think the code is what is wrong, report it and leave the code.

## What else this slice builds, because it is the first

- **Call against comment** (`PLAN.md` section 5): a static test that, for every function with a `match_types`
  call, the call states what the comments state: each parsed argument's pattern in the call equals the pattern
  its comment reads as (a named pattern is compared by its text), and each parameter whose comment claims a
  shape is either parsed or on a short list in the test with the reason. Put it with the tools of stage A3
  (`tests/_comment_checks.py`, `tests/test_comment_checks.py`), with tests of the check itself.
- **The ratchet** (`tests/signature_comment_baseline.json`) goes down for the files you convert: aim for zero
  unreadable comments in each, list what remains and why, and rewrite the baseline with
  `python tools/signature_comments.py write-baseline`.
- **Refusal tests**: for each converted function a wrong input refused, pinning the function's name and the
  argument's name in the message, not the sentence. Existing tests that pin old message text are re-pinned to
  names (about 490 assertions in the whole suite depend on message text; change only those your slice breaks).
- Not in this slice: test mode as a leg of CI. The orchestrator builds it after this slice lands.

## How to work

- Expected size: the three files have about 60 public functions; expect 20 to 35 to gain a call. If the slice
  grows well past what this page describes, or the conversions keep needing exceptions, stop and say why.
- Callers in other folders must keep working: a refusal that a caller in `algebra`, `sampling` or the frontend
  trips is a finding (class (i), (ii) or (iii) above), not something to patch around in the caller.
- Environment: Python `/home/nick/miniconda3/envs/t3toolbox/bin/python`, `PYTHONPATH` the repo root; Python 3.9
  with numpy 1.22 and jax 0.4.30 must also work. The gate needs
  `PATH=/home/nick/miniconda3/envs/t3toolbox/bin:$PATH`.
- The machine has 13 GB and 4 cores; one heavy run at a time; check `free -m` first. While working, the tests the
  change can reach. At the end: `tools/run_gate.sh -n 4 -l LOGS affected docs-check`, then the tests `affected`
  does not select (`tests/test_contractions_interpreter.py`, `tests/test_signature_comment_ratchet.py`,
  `tests/test_comment_checks.py`, `tests/test_signature_comment_tools.py`, `tests/test_import_graph.py`), then
  one run of the whole suite under test mode
  (`T3TOOLBOX_TYPE_TEST_MODE=FOLDER tools/run_gate.sh --detach -n 4 -l LOGS suite`, then
  `python tools/signature_comments.py report FOLDER`): the report's findings for your three files should be gone
  or explained. At most two whole-suite runs in all.
- A new function or a changed public behaviour gets its line in `CHANGELOG.md` under Unreleased, in the style of
  the entries there; a docstring that describes checking or refusals is brought up to date.
- No commit, no push, no `git add`, no `git mv`, no `git stash`, no helper agents. Leave the work in the working
  tree.

## The final message

Return the slice's report as your final message, in markdown, to be read by the maintainer in a few minutes: what
a user sees differently (new refusals, with one example message; anything accepted before and refused now, which
should be nothing outside your lists); the functions that gained a call, and those that did not, with reasons;
helpers removed; comments corrected because they were false; the class (iii) list for the maintainer; anything
where `match_types` or the language got in the way; the ratchet before and after; the gate's results; decisions
a reader might have made differently; what was noticed and left alone.
