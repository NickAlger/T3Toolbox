# The new tests of the uniform layer: working notes

Started 2026-12-28. The tests of `t3toolbox/uniform/` and of the uniform backend are being written anew, family by family, by agents: a writer, a
checker who plants faults before reading the tests, one revision.

**Open `status.html` first.** It says which of the 46 families are done and which remain, and lists every issue found on the way, sorted by kind.
A script writes it after each round.

| Here | What |
|---|---|
| `status.html` | the families, done and to go; the issues, sorted: what waits for the maintainer, what is to be repaired, what is wording |
| `findings.md` | every issue in full, one row each, with how it was seen and its state. Nothing in the library is changed for them |
| `families_2026-12-28.html` | the families as first proposed, each with its functions and the older tests that exercise them |
| `round1_2026-12-29.html`, `round2_2026-12-29.html`, ... | what each round showed and cost |
| `reports/` | the writers' reports (what they found, what of the older tests they left out and why) and the checkers' reports |
| `../tests_trial_2026-12-28.html` | the trial on three families that settled the process |

In the repository: `docs/contributor/test_guidelines.md` (what a test aims for), `tests/_uniform_reference.py` (hard inputs and dense
definitions), `tools/planted_faults.py`, and the tests in `tests/uniform/`. The process itself is a skill outside the repository (maintainer-local).
Drafts, scores and the agents' scratch copies are on the maintainer's machine and are not needed to go on.
