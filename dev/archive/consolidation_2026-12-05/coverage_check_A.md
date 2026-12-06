# Coverage check A: surveys 01, 02, 03 against `dev/refactor/07` to `10`

Checked 2026-12-05 against the tree at `8530f679` (working tree). Method: every item of §5 of each report (and §7
"Doubts" where it names an unresolved point) searched in `07_REMAINING_PART1.md`, `08_ROADMAP.md`,
`09_DECISIONS.md`, `10_PROCESS.md` by distinctive words, the hit read in context; code checked with grep where a
claim could be settled that way. "Present" includes items recorded as closed in `07`'s appendix, where that record is
right.

## 1. Counts

| Report | Items checked | Present | Missing | Present but wrong or misleading |
|---|---|---|---|---|
| `01_decisions_K_and_M.md` | 29 (§5) + 4 doubts | 27 + 4 | 1 (item 27) | 1 (item 17) |
| `02_slice_log.md` | 86 (§5) + 10 doubts | 84 + 10 | 0 | 2, both minor (items 23, 83) |
| `03_target_decisions.md` | 69 (§5) + 14 doubts | 63 + 14; 6 need no home (items 23, 24, 26, 27, 31 closed by the report; item 30 closed by the code, see note) | 0 | 0 |

Note on 03 item 30 ("where the dtype casting is done — not stated"): the engine computes the output dtype from the
counted inputs in one place (`t3toolbox/backend/sampling_variables.py:2313`, `_lowest_precision_dtype` over the
inputs' leaves), so the question is answered by what was built; no home needed.

## 2. Missing items

### 01 item 27: the "frames equal but distinct" gap in the zeroing guidelines

- **Source.** Survey 01 §5 item 27; `dev/archive/graded_messages_2026-12-05/implementation/K_ARC_DECISIONS.md` entry
  215 (the one validation run of `docs/contributor/padding_zeroing_guidelines.md`; record
  `dev/archive/consolidation_2026-12-05/zeroing_validation/AGENT_ANSWERS.md`).
- **The item.** The validation agent named two "smaller gaps" in the page: (a) which object to hand back when two
  operands' frames are numerically equal but distinct objects; (b) slots real in an input that become padding in a
  smaller result. Entry 216 added (b) to the page ("are made, too", page line 39). (a) was never addressed: the page
  says nothing about it (grep: no "distinct", "equal but", "same frame"). Today the uniform tangent `+` and `-`
  return the first operand's frame (`t3toolbox/uniform_manifold.py:275, 281`), so when the same-frame guard
  accepts two frames that differ only in padding (K7's fix), the sum carries the first operand's padding. By entry
  218 (firm) the page changes only for a strong, stated reason, so this is a question for the maintainer, not work.
  Not in `09` A8 (which lists the other three questions of the last session), nor in `08` §5e.
- **Where.** `09_DECISIONS.md`, Part A, "A8. Three small questions left by the last session", appended to point 3
  (the second validation run), since it comes from the same run.
- **Text to insert** (end of A8 point 3, before "**If unanswered.**"):

  > The run also named two smaller gaps. One went into the page (slots real in an input and padding in a smaller
  > result are made, KD 216); the other did not: which operand's frame to hand back when two frames are numerically
  > equal but distinct objects (today tangent `+`, `-` keep the first operand's, padding included,
  > `uniform_manifold.py:275`). By KD 218 it enters the page only with a strong reason; say whether it has one.

## 3. Present but wrong or misleading

### 01 item 17: the unseeded same-frame-guard test is recorded as fixed; it is not

- **Where.** `07_REMAINING_PART1.md`, Appendix "carried items found closed", line 1208: "The unseeded
  `test_fitting::TestUniformLayerLocalModel::test_same_frame_guard`: now seeded (S19 5.6; S01 #17)."
- **Why wrong.** `tests/test_fitting.py:620-630`: `rng = np.random.default_rng(0)` seeds only the batch. The two
  `t3.TuckerTensorTrain.randn(...)` calls and `ut3m.UNIFORM_MANIFOLD.randn(...)` draw from the global `np.random`
  stream (`t3toolbox/backend/common.py:439-445`, `np.random.randn`), and the class `TestUniformLayerLocalModel`
  (line 537) has no seeding `setUp`; `tests/conftest.py` seeds nothing. The `default_rng(0)` line already existed when
  KAD 135 recorded the finding (it is in the K1 diff, `6229d101`), so survey 19's "now seeds" misread it.
- **Correction.** Delete the appendix line; add to `07` §7.3 "Small test nits", after item 28:

  > 28a. `tests/test_fitting.py:620` (`TestUniformLayerLocalModel.test_same_frame_guard`): `default_rng(0)` seeds only
  > the batch; both `TuckerTensorTrain.randn` calls and `UNIFORM_MANIFOLD.randn` draw from the global `np.random`
  > stream and the class has no seeding `setUp`. Add `np.random.seed(0)` [checked] (KAD 135; S01 #17).

### 02 item 83 (minor): the `-n 1` memory threshold is pointed to `10`, which lacks it

- **Where.** `07_REMAINING_PART1.md` line 1134 (Caveats for loose ends): "Machine and gate practice (memory: `-n 2`,
  `-n 1` below 1.5 GB free, ...) are in `10_PROCESS.md`."
- **Why misleading.** `10_PROCESS.md` §8.1 and §8.6 give "at most `-n 3`, and `-n 2`", and the 1.56 GB incident, but
  not the rule "if the lowest free memory falls below 1.5 GB, the gate goes to `-n 1`"
  (`dev/archive/graded_messages_2026-12-05/implementation/LOG.md:986`). The substance survives only in `07`'s caveat.
- **Correction.** In `10_PROCESS.md` §8.6, the **Memory** bullet, after "(`-n 2` since P9b).", add: "If the lowest
  free memory of a run falls below 1.5 GB, the gate goes to `-n 1` (LOG 986)."

### 02 item 23 (minor): "the old kinds" phrases in tests: one missed, one count stale, and a duplicate

- **Where.** `07` §7.3 item 18 says only `tests/_fits.py:19` remains ("the others listed in K0 are gone");
  `08_ROADMAP.md` §6 item 8 says "history phrases about 'the old kinds' in five test files".
- **Why wrong.** `grep -rn -i "old kinds" tests/` finds three: `tests/_fits.py:19`, `tests/test_fitting.py:42`
  ("independent dense oracles for the six old kinds"), `tests/oracle_sweeps/oracle.py:146` (already `07` item 8). So
  `07` item 18 misses `test_fitting.py:42`, and `08`'s "five" is stale.
- **Correction.** `07` item 18: "`tests/_fits.py:19` and `tests/test_fitting.py:42` (`oracle.py:146` is item 8)".
  `08` §6 item 8: drop the "old kinds" clause (it is a Part 1 loose end).

### Duplicates between `07` §7 and `08` (not a loss; against "exactly one")

Several test and tool nits sit both in `07` §7.3/§7.5 and in `08` without a cross-reference: `TestTheEngineShardsOverW`
lacking `skipUnless(jax)`, `type_column()`, the eager-products assertion, `test_dispatch` coverage of `PackedVectors`,
the stale comment at `tests/test_sampling_typed.py:180` (`08` §5f item 44); the SIGTERM gate limit and `-rx`
(`08` §5f item 47, which itself says "placement uncertain"); the junk helpers, `_by_old_order`, `_flat_inner`,
`_curvature_oracles.py`'s "Two oracles" (`08` §6 item 8). Suggest keeping them in `07` §7 and replacing the `08`
copies with "see `07_REMAINING_PART1.md` §7".
