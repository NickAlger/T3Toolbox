# K5 part R: a first read before it goes onto the tree (K5's third reviewer, 2026-12-04)

This is not a verdict. It is a static and light read of part R's steps, made on a scratch copy, for its closer to act
on before the heavy runs and for the reviewer who takes the build review. The tree was built with
`BASE=8f420e40 remake.sh R1 R2 R3 R4 R5_tests R6 R7 R8_item5` in `scratchpad/k5_reviewer3/R/`. The same steps run
after `S1 S2 S3_tests` on `BASE=31bd509d` give the identical tree (`diff -rq`).

## Findings

1. **should fix: decision 152's "every uniform path to the core-by-core branch closed" is not true for the stores.**
   Part R drops `_core_shapes`' sequence branch. Its docstring (`backend/sampling_variables.py:1073` on the built
   tree, written by `stepR7.py`) says: "On the uniform layout only one array reaches here: a tuple or a list is
   refused on entry". But `_require_uniform_engine_arguments` checks the sample, the data, the directions, `Vc` and
   the held variables, not the frame's stores, and `frame_form` reads the layout off `frame[0]` only.

   So a uniform frame whose `U`, `L` or `R` is a tuple or a list of slices still reaches `_core_shapes(...,
   uniform=True)`, and so does a point whose `G` is one (`scratchpad/k5_reviewer3/reach.py`, part S and part R the
   same):
   - **A tuple of the padded slices runs,** through the engine, the twin `ut3_probe`, and `LeastSquaresOracle.query`.
     `np.shape` stacks a homogeneous tuple.
   - **A tuple of the ragged cores gets numpy's "setting an array element with a sequence ... inhomogeneous shape".**
     This is the closer's C-3 case, now for a store.

   Not a regression against part T. It is outside the refusal table: no row covers a store's container, since
   `frame_form` is "unchanged, a frame is not a per-mode object". What to do, one of:
   - **(a)** refuse it, a `TypeError` naming the store ("every store of a uniform frame is one supercore"), in
     `frame_form` or the reader. This is the layer's rule: a wrong container is a `TypeError`.
   - **(b)** narrow the docstring and record that a frame's stores are read by `frame[0]`'s layout only.

   I recommend (a). It costs only a Python type test per store, which adds no equation to the traced program.
2. **minor (my tool's gap, closed here): `r3_verdicts.py`'s full-weight rows pass no `y`.** They therefore stop at
   "'r' needs the argument y" on both trees. Checked by hand on part R with a `y` given:
   - a ragged, list or `PackedVectors` full weight gets the reader's `TypeError`;
   - a 0-d one gets the rule's `ValueError` ("the full weight of the probe kind has shape (); it is of the type of
     z, ...");
   - a packed one, or one with a size-1 `W`, runs with part S's `f`.

   All as the table says.
3. **minor: the words of the rules stated once carry no `sampling_variables:` prefix.** Example: `ValueError: the
   data y of the probe kind has shape (3, 2, 3, 6); it is of the type of z, ...`, while the engine's own rows carry
   the prefix. This is the prose's design: the "rules stated once" paragraph gives these words without a name. I
   note it only so that the next reviewer does not count it as a slip.

No blocking finding.

## What I checked, and what it shows

1. **The refusal table:**
   - `k5_refusals.py` on part R: **65 of 65 rows pass**, including U10 (S1). Its regexes are the first reviewer's,
     not the table's exact words. The exact words are the refusal class's own assertions:
     `tests/test_ragged_sequences.py` passes, among the five files below.
   - `r3_verdicts.py`, part S (`Spkg`) against part R, 195 calls: 61 raise the same way on both, 45 run on both
     **bitwise**, and 89 change. Of the 89, 17 ran on part S and are refused on part R, every one a designed row:
     - the ragged or list sample (E1), the index as a tuple or list (E2), a ragged probe `y` (E3);
     - padded tuples or lists as `V`, `H`, `D_dot`, `L_dot`, `Vc` (E8 to E10);
     - ragged scales (S2), 0-d scales (S3), the TT supercore as a tuple (S4).

     The other 72 raised on both trees and now raise in the table's words. Grouped by their first words, each group
     is a table row: E1 to E14, the rules stated once, S2 to S5, T1.
   - **Nothing the design keeps running is refused:**
     - every packed call of the right form runs bitwise;
     - the frontend files pass (`test_packed_frontend`, `test_frontend_sampling`, `test_import_graph`: 67 passed);
     - the ragged layer's calls are unchanged in the five files below.
2. **Rows S4 and S5** (`backend/data_preparation.py`, `ut3_unscale_coordinates`, from `stepR7.py`):
   - The words follow the table exactly: `x[1] (the TT supercore) is one array, ...; got <given>`, and `<part> has
     shape <shape>; <pattern> = <expected> is expected (d, C and n read off ...; r off the TT supercore's last
     axis)`.
   - The exception rule holds: a wrong container is a `TypeError`, a wrong shape a `ValueError`.
   - **The checks come before any selection,** and they are Python shape comparisons only.
   - Valid objects pass: the junk matrix's unscale block is 27 of 27 clean, `test_data_preparation` passes, and
     `r3_verdicts`' packed and float32 scales run bitwise.
   - Reading `r` off the TT supercore's last axis and expecting `(r, n, r)` assumes equal left and right bond
     widths. A uniform tensor has exactly that: one `r`, a TT mask `(d+1,)+C+(r,)`.
   - `ut3_unscale_coordinates` is not on the program-size gate's path.
3. **Decision 152 as built:**
   - A Python float as the sample or a held `Jp` gets the reader's `TypeError`; a 0-d array gets the engine's
     `ValueError`, for probe, apply and entries. Both are pinned with their words by
     `test_ragged_sequences.py::...::test_a_number_as_the_sample_or_a_held_Jp`.
   - The dropped branch: see finding 1.
4. **The diff as code (partly):**
   - **Values:** `k5_values.py`, part S against part R, gives **550 of 550 arrays bitwise**.
   - **Junk:** the junk matrix on part R has every block clean (engine 444, held 444, twins 822, oracle 84, unscale
     27); cast has only the four designed `'w'` rows.
   - **The gate:** `TestTheProgramIsTheSameInD` and the gradient class pass on part R, so the reader costs the gate
     nothing.
   - **Not done:** the annotations of `R6` checked function by function against what passes, the alignment of the
     signature comments, and the three pages.
5. **The tests:**
   - Of the 21 nodes part T left (`k5/partT_LEFT_FOR_PARTS_S_AND_R.txt`), 19 exist by name. Two are replaced as
     §5.2 designs: `test_the_re_exports_are_the_same_functions` by `test_the_packers_are_not_re_exported`, and
     `test_a_ragged_sample_is_packed_by_the_engine` by `test_a_ragged_sample_is_refused_naming_the_packer`. None is
     lost.
   - **Item 5** (`test_sampling_typed.py::TestTheTwinsWithJunk::test_each_twin_against_its_ragged_twin`) behaves as
     the design asks:
     - each of the 19 twins is checked against its ragged twin (`probing.t3_*`, `apply.t3_*`, `entries.t3_*`,
       `tv_*`) on the ragged objects, at `C = (2,)`;
     - `inf`, `-inf` and `nan` are put in every padding;
     - it runs on **numpy**, which is the right choice: under jax the old product masking hid junk in the stores
       (decision 151);
     - `ut3_full_sum` is rightly outside it (a product; the cores' padding must be finite).
   - I did not read the refusal class row by row to confirm that each named fix is run.

## What I ran

Everything ran on scratch copies, light, one process at a time:
- the remake, twice;
- `k5_refusals.py`;
- `r3_verdicts.py` (part S against part R);
- `reach.py` (the stores as sequences, on both trees);
- `k5_values.py` (both trees);
- `k5_junk_matrix.py`;
- `test_ragged_sequences`, `test_data_preparation`, `test_sampling_typed`, `test_oracle_data_space`, `test_packing`:
  141 passed, 2,645 subtests;
- `test_packed_frontend`, `test_frontend_sampling`, `test_import_graph`: 67 passed;
- the two `test_dispatch` classes of part S: 2 passed.

Nothing is left running.
