SIGN OFF

# K5 part R: review, round 2 (a short second look at step R10)

Reviewer 4 of K5 (Claude), 2026-12-04. Under review: step `R10` (decision 157; record `K5_partR_FIX_r1.md`), which
answers minors 1, 2, 4 and 6 of `K5_partR_REVIEW_r1.md`. Scratch: `scratchpad/k5_reviewer4/` (`R10/` the remake,
`R2/` my reviewed tree R1 to R9, `Rm10/` the mutants' copy, `runs/r2_*` the records).

**Reproduction.** `BASE=8f420e40 TREE=R10 remake.sh R1 ... R9 R10` gives the working tree's `t3toolbox/`, `tests/`,
`docs/` and `examples/` (`diff -rq`; `docs/make.bat`'s line endings and the untracked Sphinx folders aside). Against
my reviewed tree the diff is four files: `backend/sampling_steps.py`, `backend/sampling_variables.py`,
`optimizers.py`, `tests/test_ragged_sequences.py`.

**Verdict: SIGN OFF.** No finding. R10 is what its record says, and nothing else.

## What I checked

1. **The library diff is annotations, one import and whitespace only.** Each of the three library files parses to
   the same AST as on R1 to R9 once every annotation is stripped and `import numbers` removed. Their comments are the
   same in number (335, 319, 147) and in text; only positions moved.
2. **Each new `numbers.Number` annotation is true of what the function accepts.** I bound every step's arguments
   from a real engine call (entries, `W = ()`, `y = 0.5`, `full_weight = 2.0`, on a frame with variations). Then I
   called each annotated parameter again with a Python float:
   - parameters: `_modes`' and `_weighted_sum`'s `value` and `full_weight`; `_with_K`'s, `w_tilde_step`'s and
     `Jp_norm_sq_step`'s `full_weight`; `r_step`'s `y`; `f_step`'s and `r_block_sumsq_step`'s `r` and `full_weight`;
   - result: all 12 run, and each equals the call with the same number as a 0-d array.

   Through the engine, `y` and the full weight reach the steps cast to arrays. But `r` and `value` truly arrive as
   numpy scalars, which are numbers. The engine's and `computed_names`' `y` and `full_weight` take a number on both
   layouts (round 1, minor 1).

   What is left for the audit, as the record says: the `RaggedOrPacked` annotations, and `Jp_norm_sq_step`'s `Jp`.
   Both also receive a numpy scalar.
3. **The comment columns.** In `optimizers.py`, lines 282 and 308 are back at column 67, with their neighbours 285
   and 311. `_check_data_space`'s `value` now sits in its own blank-line group, as `packing._check_data` does; the
   other columns are unchanged.
4. **The tests.**
   - The refusal class's helper now asserts that the message ends with the fix (`endswith`). The four fixes extended
     to the message's end match the table's words; no library message changed. My `r4_table.py` on R10 still holds
     150 of 150 rows, whole messages included.
   - S3 has rows for scales of shape `(1, 7)` and `(2, 7)`.
   - Two E1 subtests have a packed `y` given; one of them gives a ragged sample whose modes are all of the padded
     width, which is the released silent case.
   - The store test also asserts that the message does not start with `sampling_variables:`.
5. **My three surviving mutants are now killed.** On a copy of R10 (`r4_mutants.py`; restored and checked with
   `diff -r`):
   - C8 (the sample's refusal skipped when `y` is given): 2 failed;
   - D7 (`ut3_apply` naming the wrong ragged twin): 1 failed;
   - F2 (the scales' `d` not checked): 1 failed.

   Each new row passes on the unmutated tree.
6. **Runs:**
   - `tests/test_ragged_sequences.py` alone, `-n 2`: 41 passed, 1,025 subtests (1,023 before, plus the two E1
     subtests).
   - `tests/test_data_preparation.py` alone: 30 passed, 175 subtests.
   - Both files on the floor (`tttt`: Python 3.9, numpy 1.22): 71 passed. The store test's new assertion holds on
     numpy 1.22's `IndexError` too.
   - The module doctests of `sampling_steps`, `sampling_variables` and `optimizers`: 9 passed.

   I made no second whole run of the suite. The changes are annotations, whitespace and test rows, and the fixer's
   suite on R10 is recorded (`k5/partR_final_suite_v.log.gz`: 2,034 passed, 95,204 subtests, which is mine plus the
   two new subtests). The S3 rows are not subtests.

## Can K5 be squashed and pushed

Yes, as it stands. Minors 3 (E8/E9's fixes without the widths) and 5 (E7's ending) stay with K7 or P19, and minor 7
(the records) stays with the records, as round 1 said.

Nothing of mine is running.
