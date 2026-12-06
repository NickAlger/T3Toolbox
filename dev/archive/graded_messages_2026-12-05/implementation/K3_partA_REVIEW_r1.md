SIGN OFF

# K3 part A: build review, round 1

Fifth reviewer of K3 (Claude), 2026-12-02. The build is the uncommitted working tree on `k3-wip` (base `c63e7886`,
part T's commit). The plan of this review is `k3/REVIEWER5_PLAN.md` on `k3/REVIEWER4_PLAN.md`. Scratch:
`scratchpad/k3_reviewer5/` (`base/` = `git archive c63e7886`, `build/` = a copy of the working tree, `out/`, `runs/`,
`gate/`, `mut4/`, `mut5/`).

## 0. The build is the scripts

`git archive c63e7886` + `k3/steps/step{2,3,3_tests,4,4_tests,5,5x,6,7_tests}.py` gives a tree identical to the
working tree (`diff -r`): the only differences are `docs/make.bat`'s line ends (CRLF in the checkout, LF in the
archive; `git status` clean on it) and untracked, ignored folders (`docs/_build`, `docs/_static`,
`t3toolbox/backend/.claude`). So the scripts are the whole of the change, and every check below reads one tree.

## 1. Findings

No blocking or should-fix finding. Five minors, and two points for the orchestrator's ruling, on which my view is
asked.

**1. For the orchestrator: the local floor (numpy 1.22) and the 21 "uneven nested list" rows.** (`tests/
test_ragged_sequences.py`, `_refusal_rows`.) The library is right there. numpy 1.22 reads `[[1, 2], [3]]` as an
object array (with a `VisibleDeprecationWarning`; it raises only from 1.24). The reader then refuses the member by
R1, `index[0] must be an integer array; got dtype object`: a `ValueError`, and its words are true. **I agree with the
lean: the row states the version.** For example, with `np.lib.NumpyVersion(np.__version__) < '1.24.0'`, the row
expects R1's exact words with `got dtype object`, and a comment names numpy's change. Keep the exact words, not a
looser regex: the row still pins one message per version. I considered and do not recommend the alternative, a
library change that makes `_index_member` raise R3 for an object-dtype result. R3 ends "numpy cannot read it as one
array", which is false for an object array (numpy reads it, as objects). It would also reword the `[None, 1]` member,
which is R1 today and correct. Keying the row on what numpy does (call `np.asarray` in the test) would only restate the
library's own reading inside the test; the version number is plainer, and easy to delete once the floor rises.

**2. For the orchestrator: the page line `X[[[3, 0], [1, 2], [2, 1]]].shape`.** (`docs/entries_apply_probe.md`, the
passage of prose §8.) I agree that the page must not depend on it. But `X[np.asarray(lst)].shape` together with "numpy
reads a list as that array" makes the same version-dependent claim in prose: on numpy 1.22 a list of lists IS read as
a multi-index, with a `FutureWarning`. **Recommended form:** keep the warning in prose and state the version ("from
numpy 1.23 a list is a fancy index along axis 0; earlier versions read a list of lists as a multi-index, with a
`FutureWarning`: either way, compare against the tuple"). Drop the line that prints `X[list].shape`, and keep the line
that shows the right practice (`np.allclose(e, X[tuple(lst)])`, or the existing comparison with the two entries
written out). The same sentence in `TuckerTensorTrain.entries`' docstring (`tucker_tensor_train.py:3482-3483`, "a list
is not: to numpy it is a fancy index along axis 0") needs the same version note, or a version-free wording such as "do
not index the dense tensor with the list; use the tuple". Minor, the same edit.

**3. (minor) Two private functions named `_require_ragged_sample`.** K2's `packing._require_ragged_sample(kind,
sample)` (`packing.py:598`: the checkers' container check, with its own words) and decision 111's new
`sampling_variables._require_ragged_sample(kind, sample, d)` (`sampling_variables.py:1860`: the engine's container and
count check, with the engine's words) are two backend functions with one name, different signatures, different words
and overlapping jobs. A reader who greps finds two, and a backend user who reads one may call the other. Resolve: give
the engine's a name of its own (for example `_require_ragged_engine_sample`), or add one sentence to each docstring
naming the other and saying why both exist. Neither is a behaviour change.

**4. (minor, the page) The `np.ix_` comment says "the same grid".** `np.ix_([0, 2], [1, 3, 4], [5])` has `W = (2, 3,
1)`, not the meshgrid's `(2, 3)`, and the output printed two lines later is `(2, 3, 1)`. A first reader is told
"the same" and then sees another shape. Say "the same points, as `np.ix_` makes them (`W = (2, 3, 1)`: one axis per
mode)". Also a nit: the `full = np.broadcast_arrays(...)` line's comment starts at column 57, where the block's other
comments start at 72.

**5. (minor, records) The handover's surface and tally claims are a little loose.** It says the surface diff shows no
changed first docstring line, but `r2_surface.py` shows one: `dense_entries`' first line ("``T[index[0], ...,
index[d-1]]``" became "``T[index]``, numpy's multi-index"). It is prose §5.5's designed text, so this is not a defect.
Its tally is by subtest counts (`k1/tally.py`). My label tally (§2) agrees with it, and also accounts for the two
`test_contractions_interpreter` nodes whose subtest labels carry a source line of `sampling_steps.py`, shifted by one
line by the new import.

**6. (minor, for P19's list) `docs/fitting_and_optimization.md:125`** still describes the old call form's entries
sample as "`(d,)+W` integer grid". That is still accepted by the translation, which now takes a tuple or a nested list
too. Narrative pages are P19's (decision 97), but the handover's §7 does not name this line. Add it there, with the
version note of point 2.

**7. (minor) `TestTheReleasedCallForm` compares the index forms on one tree.** The handover now states this, and the
absolute anchor holds: `k3_values_witness.py` gives 0 of 134 values differing from `569baaa6`, and the handover's
battery 774. Nothing to do.

**The question on `test_curvature::test_uniform_supercores` (step 7, TWIN): it is still the test it was, less one
claim that K3 deliberately removes.** The old docstring said the ragged kernels are polymorphic: given packed uniform
supercores, they give the ragged real block. After K3 a ragged face refuses a uniform object (decision 97, row L1),
and that refusal, naming exactly this twin, is pinned by `test_ragged_sequences::TestRaggedFacesRefuseAUniformObject`
(all 18 faces, exact message; the TWIN and LAYOUT mutants are killed there). What the test measured is kept: the
engine on packed supercores with clean padding, now reached through `ut3_sampling.ut3_<kind>_corewise_hessian`. The
oracle is unchanged: the real block against the ragged two-hole on the ragged operands, to 1e-13. The lambda maps
the twin's argument order `(x, sample, c, dirs)` onto `_plain_ops`' `(z, s, th, dd)` correctly. Its witness values
are SAME against part T, and the node's outcome and subtests are unchanged (§2).

**The list for K4, K5 and P19 (handover §6, §7) is complete against decisions 106, 109, 110 and 112:** 106, the
uniform `(True, 0, 1)`, is in §6 (K4/K5) and in §7. 109's uniform examples are owed by K4 (§6). 110 (b)'s table of
old argument orders in `entries_apply_probe.md` §4 is in §7 ("outside K3"). 112's ragged `[True, 0]` member is in §7,
closed by no slice. Add point 6's line.

## 2. What was run, and what it showed

Environment: `t3toolbox` (Python 3.11, numpy 2.4, jax 0.10.2); the floor `tttt` (Python 3.9, numpy 1.22.4, jax
0.4.30). One heavy run at a time; MemAvailable never below 9 GB.

**The long runs.**
- **The suite, `-v -n 2`, with the witness plugin** (`r2_witness.py`, value hashing; on my copy of the working tree):
  **1,946 passed, 5 skipped, 1 xfailed, 91,809 subtests, 0 failed** (35:27). 1,952 nodes recorded, 0 hook errors.
  The log is `scratchpad/k3_reviewer5/runs/RA_v.log.gz`. It matches the handover's numbers.
- **Nothing moved, value by value, against part T's reviewed run R1** (`r5_compare.py`). A test counts as unchanged
  when its function, its class's other code, its module's top level and the helper modules it imports are identical
  on both trees.
  - **1,116 unchanged nodes, all with values SAME.** RESULT PASS.
  - 812 changed nodes have values SAME as well.
  - Two changed nodes differ, each explained:
    - `test_sampling_uniform::TestTheIndex::test_the_index_has_one_row_per_mode_on_both_layouts`: 6 to 9 engine
      calls, from the EXPECT conversion into two rows (E1, then E3).
    - `test_dispatch::test_jit_plain_kind_two_holes`: one of its 36 `engine-in` records is a concrete index on T
      and a traced one on A. The ragged tuple in the batch is now pytree leaves under `jit`, so the plugin records
      `traced` and has no value to hash. Every `engine-out` value is the same.
  - 15 nodes are on T only: the 13 deleted `TestCheckers` tests and the 2 renamed into `TestTheModule`.
  - 22 nodes are on A only: the 20 new tests and the 2 renamed ones.
- **The tally by node and subtest label** (`r2_tally.py`, against `r2_R1_partT_suite_v.log.gz`):
  - SAME 1,928, OUTCOME 0, FEWER 0, MORE 0, RELABELLED 0.
  - GONE 15 and NEW 22, as above. `TestTheModule::test_every_public_function_has_a_doctest` has 14 subtests (16
    before: the two deleted checkers).
  - CASES-DIFFER 2: the two `test_contractions_interpreter` nodes, whose labels carry `sampling_steps.py:<line>` and
    shifted by one line from the new import (100 to 101, 116 to 117, 131 to 132).
- **The gate without its suite** (`run_gate.sh -n 2 doctest-modules doctest-quickstart doctest-pages examples
  sphinx`):
  - module doctests: 336 passed;
  - the quickstart: PASS;
  - 47 pages: 0 failed;
  - 14 examples: 0 failed;
  - **Sphinx `-W`: 0 warning lines.**
  - On the HTML, `r4_docs.py` gives PASS: all 18 faces have a `See Also` that links to their twin's existing page.
    The one K3-area unresolved name, `numpy.nonzero()` on `pack_index`'s page, is in the base's text too (no
    intersphinx). The index signatures render as prose §3's blocks.
  - The HTML has been deleted.
- **Mutants** (the scratch copies are deleted after each):
  - **`r5_mutants.py`, 14 hand mutants: 14 killed by `test_ragged_sequences.py`.** Among them: `_sample_shape` back
    to `()`; `take` without the reader; decision 107's words (blocks worded per mode, a site worded per bond); A7, A8
    and D1 in the reference; `w_one_hot_step` with numpy's `stack`; `_require_per_mode` off; `dense_entries`' count;
    E4; R1u read off `np.asarray`; C1's form before shape; the engine's count in `_require_ragged_sample`.
  - **r4's 24 pattern mutants, run by my runner: 24 killed.** 23 are killed by the new file (DROP, IGNORE and LATE at
    every reader site, TWIN, LAYOUT, REF-MEMBERS, R1U-BOOL, ENGINE-FORM). `LATE@packing:pack_index` survives the new
    file and is killed by `test_packing::TestPackIndex::test_refusals`, whose words it pins. `TAKE-PACKED` is
    NOT-FOUND by r4's pattern; `mutants6.py`'s take mutant and my H2 cover it.
  - **A defect in the inherited tool, not the build:** `r4_mutants.py`'s own runner counts a kill only by `^FAILED`
    lines. A unittest test whose subtests fail prints `SUBFAILED(...)`, so that runner reported 20 of 24 SURVIVED,
    `TWIN@t3_apply` among them. `r5_mutants.py --from-r4` runs r4's mutants with a runner that reads both line kinds.
  - **`mutants6.py`, rerun: 14 of 14 killed.**
- **The slow tier, serially and alone** (`run_gate.sh slow`, `T3TOOLBOX_SLOW_TESTS=1`): **52 passed, 13,076 subtests**
  (23:17).
- **The floor (`tttt`, numpy 1.22.4, jax 0.4.30), serially**, on the new test file and the page:
  - `tests/test_ragged_sequences.py`: 19 passed, 1 failed, `TestTheRefusals::test_the_table`. The first failing
    row reads `sampling_variables: index[0] must be an integer array` where R3's words are expected; this is the
    uneven-list class of point 1. The handover ran the rows one by one: 21 rows, all of that class.
  - `docs/entries_apply_probe.md`: 1 failure, the line of point 2 (`(2,)` for `(3, 2, 5, 6)`).
  - I did not rerun the handover's other floor files (747 passed, the same single failure). CI's floor leg (numpy
    1.26) is the check after the commit.

**The static checks and the light tools** (on the build, numpy and jax):
- `r4_scope.py`:
  - 106 changed units the design names, and 4 MAYBE units, read.
  - 10 changed units nothing names, each explained:
    - `_require_per_mode`: the builders' declared choice;
    - `_check_form`, `_per`, `_check_held`: decision 107;
    - `_sample_shape`: decision 110 (b);
    - `LeastSquaresOracle` (its docstring), `query`, `_require_ragged_sample`: decision 111;
    - the reference's `f`: its comment;
    - `packing`'s module-level `_UNPACK`.
  - No new line over 120 columns, no tab, no trailing whitespace.
  - Its four alignment flags are blank-line groups of one long type each (the house rule) or already in the base
    (`_check_stacks`' second type column).
- `r3_texts.py`: every "after" block of prose revision 6 is in the tree. The 13 blocks ABSENT and 3 PARTIAL are each
  attributed (`r5_attribute.py`): "before" blocks, correctly gone; the sentence and example that §8 inserts; §7's "(a
  bool included)"; revision 6's docstring line; or code that follows a block. No slip.
- `r4_inline.py`: 24 DONE, 3 BEFORE-GONE. Its 8 NEITHER pairs are all present once the comment markers of a wrapped
  comment are joined.
- `r4_partA.py`: **219 checks ok (numpy) and 229 (`--jax`), 0 failed.**
- `r5_partA_extra.py`: **125 checks ok, 0 failed.**
  - decision 107: 101 held-variable rows across every slot, kind and point/frame, the count checked against the
    engine's own value; no `KeyError`.
  - decision 110 (b): the six "d arrays" rows.
  - decision 111: 16 rows of one rule for `'f'`, `'y_block_sumsq'` and `'f_resolution'`, and 2 sums against
    `sum(y**2)`.
  - The ragged `[True, 0]` member is printed as accepted; this is decision 112, recorded.
- `r4_unchanged.py` (the probe and apply kinds at every public name, bitwise): **0 of 268 numpy rows and 0 of 244 jax
  rows differ from base.**
- `k3_values_witness.py --form new`: 0 of 134 differ from `569baaa6`.
- `k3_dense_index.py --api new --jax`: PASS.
- `r2_released.py`: the 17 rows of §3.12, as on the prototype.
- `r2_surface.py --diff`: exactly the expected annotations, `check_sample` and `check_data` removed, and
  `dense_entries`' first docstring line (finding 5).
- **The new test file, read as tests.** Its oracles are numpy's own indexing, an index loop written in the test, and
  adjoint identities against dense tensors built from replaced cores:
  - the first derivative is the sum over cores replaced one at a time;
  - the Hessian is the sum over ordered pairs `k != l`, which is the second derivative of a multilinear map;
  - the one-hot vectors are `np.eye`.
  No function is its own oracle. The refusal rows assert the exact type and the exact words before the first `;`;
  there is no bare `assertRaises` among them. The released-call-form class is relative (finding 7). Of what
  `mutants6.py` does not mutate, my 14 and r4's 24 cover the rest, and all are killed.
- **The conversions part A made of part T's leftovers.**
  - `r4_testscan.py`: the EXPECT rows keep the original's bare `assertRaises` with the type changed (the words are
    pinned in the new table); this is part T's standard. The CIRCULAR flags are pairs already in the base.
  - The `test_fitting` hunks read: container changes only, with the same random draws in the same order.
  - The values above are SAME on every converted node, except the two explained.
- **The entries examples** (the page passage, the docstring, the quickstart's sentence) are all present and true, and
  their outputs come from a run (the gate's pages and module doctests). They cover every main way the maintainer named
  (decision 109): one entry, many entries, a grid of several axes, `np.ix_` with the broadcast fix,
  `np.unravel_index`, random samples, `np.nonzero`, list members, the old array refused and converted with `tuple`,
  the comparison with `to_dense()`, and a stacked tensor. They come in a teaching order: the basic forms, then
  numpy's makers, then the caveats. Only points 2 and 4 remain.

**Left running: nothing.** The scratch copies are deleted, and so is the Sphinx output.

**Signed off.** The two points for the orchestrator (1, 2) and the five minors (3 to 7) can each be taken into the
commit or into P19, as ruled. None changes what the library computes.
