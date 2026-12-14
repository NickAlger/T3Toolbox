# K3, fifth reviewer: the plan of part A's build review

Fifth reviewer of K3 (Claude), 2026-12-02, on `k3-wip` at `c155da40` (library = part T's `c63e7886`; part A being
brought onto the working tree by its builder). Replaces the fourth reviewer. **`REVIEWER4_PLAN.md` stands unchanged**
(its §1 long runs, §2 the six risks and their checks, §3 (a) to (e), §4 the order); this file is what I add.

**Traced** (at `c63e7886`, then the same units on my copy of the build): `TuckerTensorTrain.entries` (through
`_as_index` and `jets.check_sample`), `probe`, `apply`, `entries_ambient_transpose` and `_sample_shape`,
`entries_corewise_transpose`, `__add__`; the engine's entry (`sampling_variables`: the entries count on
`np.shape(sample)[0]`, `_uniform_index`, `_read_setting`, `_check_form` / `_check_held`); on the build, the ragged
entry rule, `_uniform_index`'s dtype read, `_check_form`'s `per` with `_PER` / `_per`, `_require_layout`;
`packing._index_member`, `_require_index_members`, `pack_index`, `check_vectors`' head; the batch's `take`, `_w_axes`,
`_W`, `check`'s tail; `w_one_hot_step`; `dense_entries`' head; `probing._require_per_mode`; the reference's
`_modes_of_data` and `_setting` guards. Not traced line by line: `manifold.py`, `uniform_fitting`, `_old_fit`,
`t3toolbox/fitting.py` (read through the tools' rows and the diff at the review).

## 0. Scratch

`scratchpad/k3_reviewer5/`: `base/` (`git archive c63e7886`: t3toolbox, tests, docs, examples, README.md,
pyproject.toml), `impl/k3/` (a snapshot of `k3/steps/` and `prose_edits.md` taken 2026-12-02 ~02:00, mid revision 6),
`build/` (base + steps `2 3 3_tests 4 4_tests 5 5x 6` from that snapshot), `out/` (every tool's record), `runs/R1.*`
(the part T reviewer's witness records of part T's tree, copied: `k3_reviewer2/runs/` may be cleared). **At the
handover**: `build/` is rebuilt as `git archive HEAD` plus `git diff HEAD | git apply` of the working tree (never
touching the working tree), and every tool below is rerun on it.

## 1. What I add to `REVIEWER4_PLAN.md`

**(a) The long runs: unchanged order** (suite `-v -n 2` with `-p r2_witness`, `K3W_VALUES=1`; the gate without its
suite; the mutants; the slow tier serially; the floor). Two additions:
- **"Nothing moved" against part T:** `r5_compare.py runs/R1 <A prefix> base build`: the values node by node on
  every node whose test is UNCHANGED between part T and part A (test function, its class's other code, its module's
  top level, the helper modules; validated: R1 against itself PASS, 1,123 UNCHANGED + 822 CHANGED nodes on my
  snapshot; a perturbed hash is reported). Bar: 0 UNCHANGED nodes differ. CHANGED nodes read against the handover's
  EXPECT list. Plus `r2_tally.py` against `r2_R1_partT_suite_v.log.gz` by node and label.
- **The floor (`tttt`, numpy 1.22):** besides R3's known class, expect the page passage's line
  `X[[[3, 0], [1, 2], [2, 1]]].shape` to print `(2,)` there (numpy < 1.23 reads a list of lists as a tuple, with a
  FutureWarning). CI's floor is numpy 1.26, where it prints `(3, 2, 5, 6)` as on 2.x: not a finding, a fact for the
  floor run (run the page there only if CI cannot).

**(b) The rulings after the tools were written:** `r5_partA_extra.py` (new), run beside `r4_partA.py`:
- **H, decision 107:** every slot of `HeldVariables` held as one array on a ragged point and frame, for the three
  kinds: a `TypeError` (never a `KeyError`: `_PER[None]` would be one), the count equal to the length of the value
  the engine returns (an independent count), the words by what the tuple runs over, `unpack_vectors` only for the
  per-mode objects of the type of `z`; `g[1]`, `JtJp[1]` one level down. On my snapshot: 101 rows ok.
- **F, decision 110 (b):** the frontend ambient transposes given one array, `None`, a generator: "a tuple or a list
  of d arrays", never "0 arrays". On my snapshot (revision 6's `_sample_shape` already in it): 6 ok.
- **O, decision 111:** each bad batch (an entries index as one array, `d - 1` and `d + 1` members, a bool, uneven,
  two shapes; probe and apply jets as one packed array), on a point and a frame, queried for `'f'`,
  `'y_block_sumsq'`, `'f_resolution'`: one exception type, one message up to the prefix (`LeastSquaresBatch: ` on the
  sums path's member reader, `sampling_variables: ` on the engine's); good batches' sums against `sum(y**2)`. On my
  snapshot, before the builder's §5.7 (h): **10 rows fail, as they should** (`'y_block_sumsq'` accepts the one-array
  index, the `d +- 1` index, the packed jets). Bar at the build: 0 failed.
- `r4_partA.py`'s rows stay (229 ok on my snapshot, `--jax`); its loose C1 regex on the ambient transposes is
  superseded by F.

**(c) Mutants:** `r4_mutants.py` (26 found on my snapshot; `TAKE-PACKED` NOT-FOUND: the build's `take` reads the
reader in a generator, and mutants6's take mutant covers it), `k3/steps/mutants6.py` (12, the builder's), and
**`r5_mutants.py` (new, 12 hand pairs, all FOUND on my snapshot):** `_sample_shape` back to `()` (110 (b)); `take`
without the reader; the blocks of `g` worded per mode, a site worded per bond (107); A7, A8, D1 removed in the
reference; `w_one_hot_step` stacking with numpy; `_require_per_mode` off (A2, A3); `dense_entries` without its count
(A5); E4 removed; R1u read off `np.asarray` for an array (fails under `jit`). Two to write from the final text: C1's
form-before-shape in `check_vectors`, and 111's `_require_ragged_sample` call skipped in `query`. Runner validated
(clean targets run first; killers by node, `SUBFAILED` lines parsed). Bar: every mutant KILLED by a named test. **On
my snapshot, against `TestTheRefusals` alone, `_sample_shape` back to `()` SURVIVES** (finding 1 below, unless the
build pins the words elsewhere).

**(d) The new texts (prose §8, no reviewer yet):** read as a first reader; each claim run (the 35 examples pass on my
snapshot, numpy 2.4; the quickstart and the module doctests too); each output pasted (the gate reruns them on both
generations). Checks of claims: a list is accepted but not `X[list]` (true from numpy 1.23); members are not
broadcast and `np.broadcast_arrays` is the fix (true; it returns a list on numpy 1.x, which the frontend accepts); the
stacked comparison `np.moveaxis(Xs[(slice(None),) + idx], 0, -1)` (true: adjacent advanced indices keep their place).

**(e) The new test file:** each oracle independent (numpy indexing, an index loop, adjoint identities against dense
tensors built from replaced cores, `np.eye`, written-out tables: read, sound; the Hessian oracle sums ordered pairs
`k != l` of replaced cores, which is the second derivative of a multilinear map); refusal rows matched on exact type
and exact words before the first `;` (no bare `assertRaises`). What mutants6 does not mutate is (c)'s list.

## 2. Found while preparing

1. **(should fix, the new test) Decision 110 (b) is not pinned.** `test_the_ambient_transposes_read_the_form_first`
   matches `^vectors must be a tuple or a list of .*unpack_vectors`, which "0 arrays" also matches; the mutant
   `H1-SAMPLE-SHAPE-0` survives `TestTheRefusals`. Resolve: the regex `^vectors must be a tuple or a list of d arrays,
   one per mode` (or a row of the table). To recheck on the final build with the full targets.
2. **(minor, for the orchestrator: P19's list) The ragged twin of F1.** A member LIST mixing bools and integers is
   read by numpy as an integer array: `x.entries(([True, 0], [0, 1], [1, 2]))` returns `X[1, 0, 1], X[0, 1, 2]`
   (`r5_partA_extra.py` M). As in 2026.5.0. Unlike F1, no later slice closes it (the ragged form is final); the
   docstrings' "not bool" is true of the member as read, not of its leaves. Recommend: record it in P19's list and
   say in `_require_index_members`' docstring that a member's dtype is numpy's reading of it; a leaf scan is not
   worth its cost.
3. **(minor, the new test) `TestTheReleasedCallForm` compares forms on the same tree** (its oracle is the array form
   through the built translation, not the numbers of the tree before K3 that plan §2 names); the absolute anchor is
   `test_optimizers_frontend::TestTheTranslation` and `k3_values_witness.py` (0 of 134 differ from `569baaa6` on my
   snapshot). Acceptable; the handover should say so.
4. **(minor, the page) The `np.ix_` example builds the open grid by hand** ("as `np.ix_` makes it"). Calling
   `np.ix_([0, 2], [1, 3, 4], [5])` (an open grid of `W = (2, 3, 1)`) would teach numpy's own maker, as the passage
   does for `np.nonzero` and `np.unravel_index`. A suggestion, not a defect.
5. **Checked, not findings:** `r4_scope.py`'s UNNAMED units are each explained (`_require_per_mode`: the builder's
   declared choice; `_check_form` / `_per` / `_check_held`: 107; `_sample_shape`: 110 (b); the reference's `f`: its
   comment); its four form flags are blank-line groups of one long type each (the house rule) or pre-existing
   (`_check_stacks`' two type columns are in the base). `r4_unchanged.py`: 268 numpy and 244 jax rows, base vs my
   snapshot, 0 differ. `k3_values_witness.py --form new`: 0 of 134 differ. `k3_dense_index.py --api new --jax`: PASS.
   `r4_inline.py`: 24 DONE, 3 BEFORE-GONE, 8 NEITHER (each a quote with an elision or a table cell: read at the
   review). `r3_texts.py`: 9 "after" blocks ABSENT or PARTIAL, each by a later revision (§7, §8's inserted sentence,
   revisions 4 to 6) or a block that spans code: each to be attributed at the review.
