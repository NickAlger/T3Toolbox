# K5 part R: the fix of four review minors (step R10)

Written by Claude (the fixer), 2026-12-04, on the orchestrator's ruling that minors 1, 2, 4 and 6 of
`K5_partR_REVIEW_r1.md` are fixed in K5 as one step. The step is `k5/steps/stepR10.py`, applied after R9
(`BASE=8f420e40 TREE=<dir> k5/steps/remake.sh R1 R2 R3 R4 R5_tests R6 R7 R8_item5 R9 R10`; `remake.sh`'s part R line
names `R10`). Annotations, two comment columns and test rows: no value, message or behaviour changes. Scratch and
tools: `/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k5_partR_fix/`
(`tools/numbers_probe.py`, `numbers_probe2.py`, `comment_columns.py`, `astproof.py`, `which_kills.py`).

## 1. The items

**Minor 1, the annotations.** Measured first (`tools/numbers_probe.py`, `numbers_probe2.py`, on R1 to R9, point
`(4, 5, 3)`, `N = 7`, `W = ()`), a Python number for `y` and the full weight:

- the engine, both layouts: apply and entries run for `f`, `r` and `g` (the `g` of `y=0.5, full_weight=2.0` equal to
  that of the 0-d arrays); probe refuses (on ragged, the tuple-or-list `TypeError`; on uniform, the packed-array
  `TypeError`), since a probe `z` is never 0-d;
- `computed_names`: runs for every kind (presence only, the weight not read);
- the steps, called directly with `kind` apply and entries: `r_step(z, 0.5)`, `f_step(0.5, None, 2.0)`,
  `r_block_sumsq_step(0.5, None, 2.0)`, `w_tilde_step(z, None, 2.0)`, `Jp_norm_sq_step(Jp, None, 2.0)`, `_modes`,
  `_weighted_sum` and `_with_K` with a number weight all run; with probe and a ragged `z`, `r_step` and `f_step` refuse a
  number (`'float' object is not subscriptable`).

So `numbers.Number` is written into the unions, as the rule core writes it
(`typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]`, under `typ.Optional` where `None` is allowed), at:
`sampling_variables.sampling_variables` `y`, `full_weight`; `computed_names` `y`, `full_weight`; `sampling_steps`
`full_weight` of `_modes`, `_weighted_sum`, `Jp_norm_sq_step`, `w_tilde_step`, `f_step`, `r_block_sumsq_step`;
`r_step`'s `y`; `f_step`'s and `r_block_sumsq_step`'s `r`; and the `value` of `_modes` and `_weighted_sum` (the `r` of
`f_step` and `r_block_sumsq_step` is passed there as it is). `sampling_steps` gains `import numbers`;
`sampling_variables` imported it already. Every one of these types already sat alone on its line with its comment
wrapped below, so the longer type moves no comment and no signature is re-grouped.

Left, with the reason: the `RaggedOrPacked` annotations (`_with_K`'s `full_weight`, `w_tilde_step`'s `r`, `r_step`'s
`z`): the `TypeVar` says "the form in is the form out", and a number in gives an array out (`_with_K` with `K`
placed returns a `(1,)` array), so the `TypeVar` cannot take a number and stay true; `Jp_norm_sq_step`'s `Jp`, which
also runs with a number (`Jp = 0.5`, `K = 0`), but is neither `y`, the full weight nor `r` (named neither by the review
nor the ruling; for the `typ.Any` / annotation audit); `_require_uniform_engine_arguments`' `typ.Any`s (a refuser).

**Minor 2, the comment columns.** `t3toolbox/optimizers.py:282` and `:308`: `# an old packed dataset, to its modes`
from column 59 back to 66 (0-based), its neighbours' (`:285`, `:311`), 7 spaces each. The scan of part R's whole diff
(`tools/comment_columns.py REPO 8f420e40`: every added or changed line of `t3toolbox/` with a trailing comment after
code, against the trailing comments within 3 lines) found, besides these two:

- `ut3_sampling.py:83, 95, 199`, `utv_sampling.py:45` (`) -> NDArray:` at 44, the arguments at 57): the module's
  pattern before part R too (`ut3_probe`'s `) -> Vectors:` at 44 at `8f420e40`). Not a slip; left.
- `sampling_variables.py:1960` and `:1962` (in `_require_uniform_engine_arguments`, written by R1): two adjacent
  trailing comments at 59 and 60. Line 1960 is the ragged checker's line moved out one level (its comment was at 63
  there, alone); 1962 is new. One column apart, neither keeping an older column: **unsure, left for the orchestrator**
  (one space on 1960 would align them). **Ruled by the orchestrator: left.**
- `sampling_variables.py:1278` (`_check_data_space`, written by R1): `value`'s long type with its comment at 80, the
  others at 44, no blank line around it, where the rule core's `_check_data` gives that argument its own blank-delimited
  group (`signature_style.md`, "own group"). A grouping question, not a moved comment: **unsure, left.** **Ruled by the orchestrator: fixed** (§3, the
  addition).

**Minor 4, the store test.** `test_a_store_given_as_a_sequence_of_cores` keeps `assertRaises((ValueError, IndexError))`
and now also asserts that the message does not start with `sampling_variables:`; its docstring says so. Passes on
numpy 2 (`ValueError`, inhomogeneous shape) and on the floor (numpy 1.22, `IndexError`).

**Minor 6, the three test gaps** (`tests/test_ragged_sequences.py::TestTheUniformBackend`):

- **F2:** `test_S1_S2_S3_ut3_unscale_coordinates` gains S3 rows with the packed scales cut to `(1, 7)` and `(2, 7)` (the
  frame's `d = 3`): the `ValueError` "scales has shape (k, 7)", ending "packed: (d, N) = (3, 7)".
- **D7:** the class's `refused` helper asserts that the message **ends with** the fix (`message.endswith(fix)`, was
  `assertIn`), so T1's twin name, and every fix of the class, is asserted to its end: a name that extends the right one
  fails. Four fixes stopped short of the message's end and are given to it (no message changed): `fix8` and `fix9`
  of E8/E9 (`... converts ragged variations`, `... converts a ragged one`), and the two float rows of
  `test_a_number_as_the_sample_or_a_held_Jp` (`... packing.pack_vectors(ww, N=7)`, `... packing.pack_index(index)`).
  Measured first by running the class with `endswith`: those two tests, and only those, failed.
- **C8:** `test_E1_the_input_jets` gains two subtests with `y` given (packed) and `('f',)` wanted: a ragged sample at
  the modes' widths and one at the padded width (the released R24 case), each the E1 `TypeError` ending in the fix.

## 2. The evidence

- `remake.sh R1 ... R9` on a scratch copy equals the working tree before the step (`diff -r` of `t3toolbox`, `tests`,
  `docs`, `examples`: empty but `docs/make.bat`'s line endings and the untracked `docs/_build`, `docs/_static`).
  `remake.sh R1 ... R10` on a second copy: its diff against the working tree was exactly the step, every hunk one of
  the four items (4 files: `sampling_steps.py` 13 lines, `sampling_variables.py` 4, `optimizers.py` 2,
  `test_ragged_sequences.py` the rows of §1). After `stepR10.py` was applied to the working tree, `diff -r`
  against that copy: empty.
- **No behaviour, by AST** (`tools/astproof.py`): `optimizers.py` AST-equal (whitespace only);
  `sampling_steps.py` and `sampling_variables.py` AST-equal once every argument and return annotation and the
  `import numbers` are stripped; comment texts equal in all three; tokens added only `numbers` and `Number`.
- On the copy: the three modules import; their doctests 9 passed (`--doctest-modules`); `test_ragged_sequences.py`
  41 passed, 1,025 subtests; `test_data_preparation.py` 30 passed, 175 subtests (each alone, `-n 2`).
- **The mutants** (`k5/reviewer_tools/r4_mutants.py run COPY <t3toolbox python> C8 D7 F2`; every anchor still found
  once, `list`): **C8 KILLED** (2 failed: the two new `y='given'` subtests of `test_E1_the_input_jets`, SUBFAILED);
  **D7 KILLED** (1 failed: `test_T1_...`, SUBFAILED `twin='ut3_apply'`); **F2 KILLED** (1 failed:
  `test_S1_S2_S3_ut3_unscale_coordinates`, FAILED). Named by `tools/which_kills.py`. Each new row passes unmutated.
- The floor (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30) on the copy: `test_ragged_sequences.py` 41 passed,
  `test_data_preparation.py` 30 passed, the three modules' doctests 9 passed; the store test passes there.
- Sphinx not run: no docstring of a rendered function changed (`autodoc_typehints = 'description'`, no nitpicky; the
  engine's signature already names `numbers.Integral`).

## 3. The suite

The working tree after `stepR10.py`, `pytest tests/ -v -n 2 -p no:cacheprovider` (t3toolbox env, detached), kept as
`k5/partR_final_suite_v.log.gz`: **2,034 passed, 7 skipped, 1 xfailed, 95,204 subtests passed; no failure, no error**
(34 min 33 s). Tallied with `k1/tally.py` against `k5/partR_suite_v.log.gz` (2,033 passed, 95,183 subtests; it predates
R9): 7 nodes differ, each accounted for:

- R9's: `test_each_twin_refuses_each_of_its_per_mode_arguments` new (1 node, 18 subtests);
  `TestTheTwinsWithJunk::test_each_twin_against_its_ragged_twin` 18 -> 19 subtests (`ut3_full_sum` given the junk);
  `test_packing.py`'s two tests read under `TestABackendUsersWalk` in the old log and `TestTheModule` now (R9's move of
  the walk's class; the same tests, the same counts: 4 rows of the tally, no net change).
- R10's: `test_E1_the_input_jets` 4 -> 6 subtests (the two `y='given'` rows). The S3 rows of another `d`, the end-of-
  message assertions and the store test's assertion add no node or subtest.

2,041 + 1 = 2,042 nodes; 95,183 + 18 + 1 + 2 = 95,204 subtests.

**The orchestrator's addition, after this suite** (ruled on my two unsure cases): `_check_data_space`'s `value` is
given its own blank-delimited group, as `packing._check_data` gives the same argument; the last replacement of
`stepR10.py`. Lines 1960 and 1962 are left (comments on two separate statements, not a column). **The suite's log
above predates this one change**, which is two blank lines inside a signature: `sampling_variables.py` AST-equal and
its comment texts equal (`tools/astproof.py`, R1 to R10 rebuilt from `8f420e40` on a copy, the diff against the working
tree exactly the two lines); applied to the working tree, `diff -r` against the copy empty; the module imports, its
doctests 7 passed; `tests/test_sampling_variables.py` 15 passed (2,349 subtests), `tests/test_engine_data_space.py`
16 passed (398 subtests), each alone. No second suite run (the orchestrator's ruling).

## 4. Left alone

Minors 3, 5 and 7 (carried elsewhere, by the ruling); lines 1960 and 1962 (ruled left); `Jp` and the
`RaggedOrPacked` annotations (§1); `dev/validator/` (another session's).
