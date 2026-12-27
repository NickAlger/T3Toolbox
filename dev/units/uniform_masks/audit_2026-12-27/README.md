# Old uniform modules against `t3toolbox/uniform/`, 2026-12-27

The new package was written beside the old modules, not moved from them, so it was compared with them afterwards. Five read-only audits, of the library as of `dc3fade99`. They were made by agents: the findings that
were acted on were checked, the rest are to be checked before use.

| Report | Question | What became of it |
|---|---|---|
| `old_against_new.md` | what the old modules offer and the new do not, name by name | open: what to move and what to drop is the maintainer's to decide, and **nothing is dropped without their yes** |
| `types_and_checks.md` | types and checks: frames, vectors, geometries | done in `d7ca4af1e` and `acf503064`, but for what follows from holding masks apart (its S1 to S4) |
| `checkers.md` | the same for the T3 module | done in the same commits; left: `narrowed` and `concatenate` have logic that could be in the backend |
| `docstrings.md` | what the old docstrings said and the new did not | done: the docstrings were written anew |
| `tests.md` | which old test protects what in the new code | **open, and the most important**: 24 faults were put into a copy of the new package, where a gap was expected, and its tests saw one |

`adapter/bundled.py` gives the new arrays and masks the interface of the old classes, so that an old test file runs on the new code with other imports. In the trial 854 of 943 tests passed, and none failed on a number.
`tests.md` says what the others failed on, and proposes to run the old files on both layers in this way. The adapter is a trial, not reviewed.

## For the maintainer to decide

- What to move, what to drop: `old_against_new.md`, part 1. Without an equivalent: saving frames, points and vectors; augmented frames; stacking, `allclose` and conversion of core-space vectors and covectors.
- The tests: the adapter, or another way.
- Transposes leave numbers in slots that are not in use; the old ones cleared them. No public function clears them for a covector.
- `base_point_consistency_residual` divides by `max(1, norm)`, so it is absolute for a small point.
- One term: the glossary says "real slot", the package "slot in use".
- A uniform `share`: tying by the mean, as `shared(...).base_point` does, changes a tensor whose factors are unrelated altogether.
- Older docs say that `retract` is of first order above minimal ranks (it is of second order, measured), and that Newton in the core space needs a regularizer (conjugate gradients do not).
- `==` on the new classes recommends a method they do not have; `print(masks)` prints both arrays; a refused tuple of indices points to a backend function where `np.stack` would do.
