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

## The smaller questions

For a conversation, one at a time; what seems right is said, and is only a suggestion.

- ~~Numbers in slots that are not in use.~~ **Settled:** they stay, in derivatives too. They reach nothing in the library, and do not build up over steps, since the gradient does not see the padding of `x`. They matter only to outside code that takes dots or norms of raw arrays (scipy's BFGS did worse with them);
  that caller takes `riesz` and masks the vector, with `tangent_apply_masks` or the new `corewise_apply_masks`.
- ~~One term.~~ **Settled:** a slot is *real*, as in the glossary and in `real=`; the package said "in use" and was reworded.
- ~~`base_point_consistency_residual`~~ **Settled:** it is the plain error, and `is_consistent` asks `error <= atol + rtol * norm`, on both layers. The zero point needs no rule: its error is exactly 0 now that a zero center is not scaled by 1.
- ~~A uniform `share`~~, and `shared(...).base_point` tying by the mean: **left for the arc on shared factors**, `dev/units/shared_factors/README.md`.
- ~~The order of `retract`~~ **Settled:** second order wherever no singular value is zero inside the minimal ranks, redundant ranks or not. Proved in `docs/retraction_order.md`; the docs that said first order are corrected.
- ~~Older docs on the core space~~ **Settled:** Newton-CG runs there without a regularizer; the docstring of `COREWISE` and the table in `fitting_and_optimization.md` 2.4 say so.

**Parked (2026-12-27)**, so that fitting and the optimizers come next. None of these blocks them:

- **Comments in signatures are not on the documentation pages** where a signature has a `Spec` (`docs/conf.py`), nor in `help()`. The whole library writes facts there. Show them on the pages?
- **Small fixes**: `==` on the new classes recommends `a.allclose(b)`, which they do not have; `print(masks)` prints both arrays; a tuple given as `index` is sent to a backend function where `np.stack` would do; a uniform T3 is loaded with messages that name the old classes; `import *` replaces Python's
  `sum`, as numpy's does.
- **Masks of the right widths and the wrong slots** give a wrong number without an error, `MANIFOLD.retract` with last step's masks among them. It follows from holding them apart; the docs say so. Is that enough?

## The larger ones

- **What to move, what to drop**: `old_against_new.md`, part 1. Without an equivalent: saving frames, points and vectors; augmented frames; stacking, `allclose` and conversion of core-space vectors and covectors; unit covectors, `random_orthogonal_like`, `has_numerically_minimal_ranks`; `zero_padding=` of `randn`.
- **The tests**: the adapter, or another way. After the rest of the code is in.
