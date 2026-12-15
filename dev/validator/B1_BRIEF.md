# Stage B1: `contract` and `jet_contract` exact

_2026-12-15, by the orchestrator, for the implementer of stage B1. Read `PLAN.md` section 3.7 and the first row of
section 12, `docs/grouped_contractions.md`, `docs/contributor/contractions_internals.md`, then
`t3toolbox/backend/base/contractions.py`, then this page. `STATUS.md` says where the arc stands._

## The goal

Today `contract('ab,bc->ac', A, B)` with `b` of size 1 on `A` and size 3 on `B` returns silently: numpy
broadcasts. So does a group: `W` of shape `(7,)` on one operand against `(1,)` on another. A mistake in a stack
therefore gives a wrong answer and no error. After B1 both interpreters are **exact**: on a labelled axis, a size
of 1 on one operand against another size on another operand is refused, with a message that names the string,
the operands and the letter. Where the mathematics does mean "this operand is the same for every element of the
group", the string says so by marking that operand's group with `~`:

    'Caib,P~WCi,PWKCb->PWKCa'      the leaf xi has W's number of axes, each of W's size or 1

- Exact means the group letters (`W`, `K`, `C`, and any other uppercase group) and the single lowercase letters.
- For the jet group `P` of `jet_contract` nothing changes: the string pins the number of jet axes, and their
  sizes may differ per operand (a jet shorter than the box is zero beyond it). Jets are forgetful; there is no
  mark for an exact jet.
- `~` is written only on a group of an input operand, never on the output and never on a single letter. A single
  letter of size 1 against another size is always refused.
- The result's axis has the group's size (the larger one), as today.
- The check reads shapes only and sits where the string is expanded for a call pattern, so that it costs once
  per distinct set of shapes, not once per call. Measure the cost of a call on shapes seen before, before and
  after, and report it.
- A size of 0 is a size like any other: 1 against 0 is refused too.

This changes what the library accepts, on purpose (the maintainer's decision, a lean: `PLAN.md` section 11).

## What relies on a size of 1 today

Measured on the whole suite on 2026-12-14 (`scouting_2026-12-14/5_contract_size_one_probe.md`; the recording
plugin `scouting_2026-12-14/contract_broadcast_probe.py` can be rerun): 37 of about 1,500 strings.

| Where | Strings | What to do |
|---|---|---|
| the engine's steps, through `jet_contract` (`contractions.py` 878, 928, 963) | 25 | On purpose: an open boundary leg runs as extra sample axes, and the leaves carry them at size 1 (`dev/refactor/IDEA_open_leg_leaves_for_part2.md`). Mark the operand's group `~` in the step strings of `backend/sampling/sampling_steps.py`, and say in one comment there why |
| `backend/algebra/padded_frames.py`, lines 464 to 604 | 12 | By accident. The message sweeps start from an empty message past each end (`edge_end`, `coordinates_end`, lines 683 and 684: an axis `k` of width 0), and where the end core's completion block has width 1, numpy broadcasts 1 against 0 to an empty sum, which is the intended zero. Repair: start each sweep from zeros of the end's own completion width, so that the widths agree and the sum is zero honestly. The numbers must not change |

Anything else you find (in the suite, the doctests, the examples, the how-do-I pages) is listed in your report
with what you did. Mark `~` only where you can say in a sentence why the mathematics has it. If a case is unclear,
or a test, an example or a docs page relies on broadcasting that looks like a mistake, do not mark it to make it
pass: stop and report it.

## What else must follow

- `tests/test_contractions_interpreter.py` holds the frozen vocabulary of the library's strings and scans the
  source for them; `tests/test_contractions_sharding.py` scans too. Read how they treat a new or changed string
  and follow their rules. The static typing of the engine's steps (`tests/_step_typing.py`) reads the step
  strings: its reader must accept `~` (it is the one place that knows how a step is written).
- Tests of the new behaviour, in the interpreter's test file: a size of 1 against another on a single letter and
  on a group, refused, for `contract` and `jet_contract`; the same with `~`, accepted, with the value compared to
  a plain `np.einsum` on explicitly broadcast operands; `~` on the output or on a single letter refused when the
  string is read; `P` unchanged; a refusal under `jit` raised at trace time; the padded-frame results unchanged
  (the existing tests of `padded_frames.py` are the check).
- Docs: `docs/grouped_contractions.md` (the rule and `~`, with an example that runs),
  `docs/contributor/contractions_internals.md` where it describes the expansion, and `docs/type_patterns.md`
  section 8, which says "Planned: exact contractions" and now describes what is built. The project guide's
  paragraph on `contract` is the maintainer's: propose a sentence in your report, do not edit `CLAUDE.md`.
- A changelog line, where the release notes keep unreleased changes (`docs/release_notes.md`; read how the last
  entries are written): this is a change a user can meet.

## How to work

- Expected size: about 100 lines in `contractions.py`, about 40 strings touched elsewhere, 150 to 200 lines of
  tests. If it grows well past this, stop and say why.
- Environment: Python `/home/nick/miniconda3/envs/t3toolbox/bin/python`, `PYTHONPATH` the repo root; Python 3.9
  and numpy 1.22, jax 0.4.30 to 0.10 must also work. The gate needs
  `PATH=/home/nick/miniconda3/envs/t3toolbox/bin:$PATH`.
- The machine has 13 GB and 4 cores; one heavy run at a time. While working, run the tests the change can reach
  (`tools/run_gate.sh -n 4 -l LOGS affected`, the two source-scanning contraction test files by name, the
  padded-frame tests). At the end, the whole gate once: `tools/run_gate.sh -n 4 -l LOGS suite doctest-modules
  doctest-quickstart doctest-pages docs-check examples`, then the how-do-I guard
  (`python docs/howdoi/check_howdoi.py docs/howdoi/*.md`; read its usage first). At most three whole-suite runs
  in all. A run of the suite takes about 18 minutes; use `--detach` and `wait`.
- Signature comments and docstrings follow the project guide; the comments are content: keep the columns
  straight (`tools/check_signature_columns.py --changed FILES`).
- No commit, no push, no `git add`, no `git mv`, no `git stash`, no helper agents. Leave the work in the working
  tree.

## The final message

Return the report as your final message, in markdown: what changed, file by file; every string marked `~`, with
the sentence that justifies it; the padded-frames repair and the evidence that its numbers did not change; every
other reliance on a size of 1 you found, and what you did; the cost before and after; the gate's results; the
sentence you propose for the project guide; decisions a reader might have made differently; what you noticed and
left alone.
