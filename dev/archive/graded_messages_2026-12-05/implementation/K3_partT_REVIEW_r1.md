SIGN OFF

# K3 part T: review, round 1

Reviewer 2 of K3 (Claude), 2026-12-01/02. The part under review: the uncommitted diff of `tests/` in the working tree
on `k3-wip` (`HEAD` `0868559c`; 29 files, 159 lines added, 155 removed; `git diff HEAD --stat -- t3toolbox docs examples`
empty). Snapshot for every run: `scratchpad/k3_reviewer2/partT/` = the library of `HEAD` (= `569baaa6`'s) plus the
working tree's `tests/` at the start of the review (`git diff HEAD -- tests` md5 `b1d72ae0...`, kept as
`rec/partT.diff`); `base/` = `git archive HEAD` (its `tests/` identical to `HEAD`'s, checked). My plan:
`k3/REVIEWER2_PLAN.md` §3.

**Verdict: SIGN OFF.** The tests are right as they are, and part T can be committed on `k3-wip` with part A built on it:
- every node keeps its outcome and its labelled subtests;
- every value handed to the library at the entries chokepoints is bitwise the same;
- no mutant of the entries path lost a kill;
- no unit lost an assertion, a case or an exception type.

Finding 1 is a should-fix in **the left list**, a record, not in the tests: three nodes are missing that part A must
convert. Add them before part A is built; it needs no new round of this review. Findings 2 to 5 are minor.

## 1. Static readings (made while the runs ran)

**The AST, unit by unit** (`r2_astdiff.py base partT`, `rec/astdiff_partT.txt`): 2,511 units, **2,406 EQUAL, 78
MECHANICAL, 27 OTHER, no GONE, no NEW; no `assertRaises` type or regex changed; no count of assertions, `subTest`s
or literal cases fell.** The 27 OTHER units, each read:
- 21 are one change: a list comprehension inside `np.stack([...])` / `np.array([...])` become a generator inside
  `tuple(...)` (my normalizer does not identify the two). The draws are the same calls in the same order (`tuple` of a
  generator evaluates eagerly, once per mode), so the members are the rows of the old array. Units: the fixtures
  `_deriv_sample`, `_plain_fit` (`backend/test_curvature`), `_batch` (`backend/test_optimizer_display`), `_kind_setup`
  (`backend/test_uniform_curvature`), `sample_of` (`test_engine_data_space`, `test_sampling_functions`), `_setup`
  (`test_fitting.TestResidualWeighting`), `_derivative_fit_problem` (`test_optimizers_frontend`), `Problem.__init__`
  (`test_sampling_definitions`), `Fixture.sample` (`test_sampling_typed`, `test_transposes_typed`), and ten tests.
- 3 are the strings of `test_jax_absent` (read below).
- `test_sampling_entries.TestTheIndex.test_w_is_the_one_hot_vectors`: `bad = np.array(problem.index)` for
  `.copy()`, then `tuple(bad)`: the same out-of-range sample.
- The two typed tables' restack (`if kind == 'entries' and name.startswith(('u', 'U')): s = np.stack(s)`).

The first reviewer's line audit (`k3_conversion_audit.py`, the second static reading): **0 flags**; 97 lines
MECHANICAL, 58 OTHER (it cannot tokenize a continuation line: all 58 fall in the units above).

**`test_jax_absent`'s scripts, read by hand:** `_DEFINITIONS_SCRIPT` makes its `index` with `tuple(...)` (it feeds the
reference and the engine only); `_JETS_SCRIPT` keeps its array for the batch's check (class B) and passes
`tuple(index)` to `index_to_one_hot`; `_ENGINE_SCRIPT`'s literal `np.array([[0, 3], [1, 1], [2, 2]])` is wrapped in
`tuple(...)`. Each the same entries.

**Every dense indexing line of the diff, read by hand** (`T[...]`, `dense_entries(...)`): the converted test oracles
index with a tuple (`T[tuple(sample)]` with `sample = np.unravel_index(...)`, a tuple of a tuple is itself); none
indexes a dense array with a list. `onehots(index, shape)` of `o1_uniform` is the sweep's own function, given the array.

## 2. The runs

All at `-n 2`, detached, one at a time, with my plugin (`r2_witness.py`, `K3W_VALUES=1`):
- **R0, the base** (`HEAD`'s library and tests): `1939 passed, 5 skipped, 1 xfailed, 1 warning, 91159 subtests passed
  in 2299.94s`. All 1,945 nodes recorded, no hook error. The plugin breaks no test (the first witness broke two).
- **R1, part T's tree**: `1939 passed, 5 skipped, 1 xfailed, 1 warning, 91159 subtests passed in 2006.48s`. All 1,945
  nodes recorded, no hook error. The working tree's diff was checked unchanged after the run (the same md5).

**The tally by node and label** (`r2_tally.py R0_v.log R1_v.log`): **1,945 SAME**, so every node has the same outcome
and the same multiset of subtest labels with their outcomes. No RELABELLED, CASES-DIFFER, FEWER, OUTCOME, GONE or NEW.
(Against `k2/k2_suite_v.log.gz` instead of R0, one node differs on the BASE as well:
`test_packing.py::TestCheckData::test_each_wrong_y_raises` has a label that K2's tree changed after that log was
taken. That log is therefore not exactly `569baaa6`'s; for part T the right reference is R0.)

**The values, node by node** (`r2_witness.py compare R0 R1`): **1,945 nodes, 0 differ.** That covers 352,008 hashed
values at the chokepoints, identical as multisets per node and site:
- the engine's input and output (126,029 calls);
- the reference's index (71,496);
- `take`'s output (17,325);
- `index_to_one_hot` (4,326);
- `dense_entries` (1,224);
- the entries ambient transpose (210).

The hashes are taken by value: an index is read as one int64 `(d,)+W` array, whatever its container. Every
computation a converted test hands the library is the same as before, bit for bit, at every site where an index
enters. A traced value cannot be read: 261 engine inputs, the same on both sides. The `test_jax_absent` subprocesses
are out of the plugin's reach; they were read by hand in §1.

## 3. The forms: what still hands the ragged layer an array, against the left list

`r2_witness.py summarize R1 --part-a k3/partT_LEFT_FOR_PART_A.txt`. Each record carries the test line that made the
call and the module that called the chokepoint. That separates an array made by the test from one made by the
library: the frontend's `_as_index`, `w_one_hot_step`, and the uniform frontend's `_check_sample`, which passes its
array to `jets.check_sample`.

- **Class A, checked by caller:** in each of the 12 nodes every array record comes from a library module.
  `index_to_one_hot` is called from `sampling_steps.py`; the ambient transpose from `tucker_tensor_train.py`; the
  engine from `entries.py` (the frontend's `_as_index` array); `check_sample` from the two frontends. No test line
  hands an array there, so no test change can remove them.
- **The two uniform tuples (SEAM):** R0 has 2 and R1 has the same 2: the tests' own lists, given to the uniform
  frontend on purpose (`test_entries_takes_no_order_and_converts_a_nested_list`, and
  `test_uniform_tucker_tensor_train::test_entries`). **No fixture converted where it is made reaches the uniform
  layer.** The two errors the closer fixed were of this class, and none is left, in the fast suite.
- **Listed nodes with no array index in R1:** 3, each explained: two ENGINE-Y rows (a probe `y`, which my plugin does
  not record) and `test_jax_absent` (a subprocess).
- **Array uses that are not on the list.** 35 nodes reported as UNLISTED, read one by one:
  - 27 are the library's own arrays, as in class A: the ragged frontend's `_as_index` feeding the engine, and the
    uniform `_check_sample` feeding `jets.check_sample`.
  - 3 are `test_jets.TestCheckers` nodes that hand `jets.check_sample` / `check_data` an array directly (finding 3).
  - 5 build an entries batch from an array that neither a check nor the ragged engine reads (finding 1).

**Tests of the array form itself.** They exist, they are untouched, and the handover says what part A does with each:
- the refusal rows, class D (5);
- the old checkers' tests, class E (4, and 3 more, finding 3);
- the translation's tests, class H (3: the released call form, kept);
- `TestDenseFunctions`' own array fixture (passed as a tuple at every call);
- K2's `test_packing` rows that give an array on purpose (`TestCheckIndex::test_each_wrong_index_raises`,
  `unpack_index`). These stay true after part A.

## 4. The two choices put to me

**Probe and apply samples changed from a list to a tuple where one call wraps every kind.** 21 nodes no longer hand a
probe or apply sample as a list (the two-hole tests of `test_curvature` and `test_uniform_curvature`,
`test_frontend_sampling`, `test_sampling_functions`, `test_sampling_stacks`, and one K2 row). None of them is a test
of the container: their labels and values are unchanged. The list form stays well covered on R1: the frontend's
check is given a list in 155 probe nodes and 122 apply nodes; the engine on a ragged frame in 256 probe nodes and 173
apply nodes. Every face reaches the engine, the one reader, and it reads `isinstance(_, (tuple, list))`. **No test
stops testing anything; I agree with keeping it.**

**Changed lines longer than 120 characters.** 19 added lines exceed 120 characters (measured on the diff, line by
line against the line each replaces). 8 replace lines that were already over 120: five in `o1_uniform.py` (190 to 229
characters), `test_sampling_definitions.py:2143` (125 to 139) and `test_uniform_probing.py:504`, `:508` (142 to 149,
138 to 145). The 11 the conversion pushed over 120 (by 1 to 6 characters) are:
- `backend/test_curvature.py:668`, `:1934`, `:1935`;
- `test_block_sums.py:222`;
- `test_dispatch.py:1535`;
- `test_frontend_sampling.py:210`;
- `test_sampling_definitions.py:1962`, `:2070`;
- `test_uniform_probing.py:244`, `:311`, `:709`.

`tests/` already holds 372 such lines, and neither `CLAUDE.md` nor the contributor notes fix a width for tests (the
120 columns of `signature_style.md` are the library's signatures). **My judgement: leave them.** Wrapping a statement
that changed only by its container adds churn, and a reader comparing the line with its old self would see more than
the change. If a width is wanted for tests, it is a sweep of its own, not part T's.

## 5. The bite: mutants of the library on both trees

`r2_mutants.py`, with the same library and only the tests differing between the two runs. Each mutant reverses the
order of the samples at one place on the entries path. It survives a test whose index has `W = ()` or symmetric
content, so it is the kind of mutant that a conversion shrinking `W`, dropping a case or rebuilding the index
otherwise would stop killing. Each mutant ran on the nodes that reach its site in R0 (`test_dispatch` excluded: `jit`;
its values are covered in §2):

| mutant | site | nodes run | killed by, base's tests | killed by, part T's tests | lost |
|---|---|---|---|---|---|
| T1 | the engine reads the index (ragged and uniform) | 135 | 39 | 39 | 0 |
| T5 | `index_to_one_hot` | 50 | 16 | 16 | 0 |
| T2 | `dense_entries` | 43 | 17 | 17 | 0 |
| T3 | the dense reference's one-hots | 39 | 10 | 10 | 0 |
| T4 | the entries ambient transpose | 6 | 5 | 5 | 0 |
| M4 | the batch's gather (`take`) | 9 | 3 | 3 | 0 |

The kill sets are identical node by node (`compare`: 0 lost, 0 gained), and every clean run was green. With §2 (the
same values computed) and §1 (the same assertion code, containers aside), I find no test that part T weakened.

## 6. Findings

1. **Should fix, in the left list (a record; part T's tests need no change). Three nodes build an entries batch from an
   array and are not on the list. After part A they would stay green while testing something else, because part A
   reads an array index as the packed form.**
   - `test_oracle_data_space.py::TestTake::test_y_and_the_weight_against_index_loops`: `take` of an entries batch
     made from the test's array (`:282-283`). After part A that is the packed `take`, not the ragged one.
   - `test_block_sums.py::TestSharedData::test_shared_by_the_stack_and_by_the_samples`: the oracle's own sums on a
     ragged frame (`:268-276`). After part A the frame is ragged and the index packed (finding 2).
   - `test_oracle_data_space.py::TestPacking::test_pack_batch_packs_the_weight_by_the_rule_of_y`: `pack_batch` of an
     entries batch (`:363`). After part A its index is kept as packed, not packed.

   Two more build entries batches from arrays and are right as they are: `test_least_squares_oracle.py::
   TestTheBatchConstructor::test_the_kind_and_the_order` (the constructor only) and `backend/test_optimizers.py::
   TestOracleSeam::test_point_data_reads_garbage_padding_as_nothing` (uniform only). The handover's reason for not
   searching (§2, class B: such a node "was green on the prototype, so it is not part A's to convert") is the gap.
   Green after part A does not show the test kept its meaning when the library reads the same object in the other
   form. **Resolve:** add the three to the list, in a class of their own ("read as packed after part A: convert to the
   tuple, and keep a packed row where the packed reading is the point").
2. **Minor, for part A's design.** On the prototype, the oracle's sums-only path on a ragged frame accepts an array
   (packed) entries index, while the engine refuses it. With the same batch, `query(frame, batch, ('y_block_sumsq',))`
   is accepted and `('f',)` raises the engine's `TypeError` (my run on `proto/`). The numbers are right, since only
   `W` is read, but it is the no-mixing rule broken on one path. The same path refuses a mode-leading probe `y` (row
   K1). Part A should refuse it there too, or say why not; finding 1's `TestSharedData` is the test that would show it.
3. **Minor, the list.** Three `test_jets.TestCheckers` nodes hand `jets.check_sample` / `check_data` an array directly
   and are not in class E: `test_check_data_passes_every_good_y`, `test_check_sample_passes_every_good_sample`,
   `test_check_sample_raises_on_each_wrong_form_of_the_index`. Part A deletes the whole class with its subject, so
   nothing is lost. Class E is 7 nodes, not 4.
4. **Minor, the list's reasons.**
   - **Class C:** the reason given is "the batch check / take refuse a tuple today", but that is not what holds these
     nodes. `backend/test_uniform_fitting.py::TestUniformProblem::test_plain_kinds_match_ragged` passes on the
     unchanged library with its index made a tuple (I measured it). What holds class C is that `pack_batch` would
     hand the uniform layer that tuple until part A packs it. That reason is right, and it is idiom 1's.
   - **Class B:** four nodes of `test_least_squares_oracle.py` (`TestQuery`, two; `TestTheEngineAdditions`, two)
     pass on the unchanged library with the shared `jet_sample` made a tuple. Only the four `check` / `take` nodes
     fail (I measured it). They are held by the fixture they share, which is a fair reason to leave them but not the
     one written.
5. **Minor, the handover's tally reference.** `k2/k2_suite_v.log.gz` is not exactly `569baaa6`'s tests: one subtest
   label of `test_packing.py::TestCheckData::test_each_wrong_y_raises` differs from the base. A tally by counts cannot
   see that, and it is harmless here. My tally against R0 (§2) is by label.

Nothing to change in the tests. The two choices of §4: keep both.

## 7. Not run, and why

- **The slow tier.** In the two changed files that hold slow tests, the slow tests either run no entries index (the
  restart and slack-start tests of `test_uniform_curvature`) or run the same converted lines as the fast subset
  (`sweep_models.make_sample`, whose only change is `(tuple(index), pp)` for the derivative kinds, read only through
  `index_to_one_hot`). Part A's gate runs the slow tier.
- **The floor, by me.** I rely on the handover's runs (§3.5: every converted module and the five importers, on
  `tttt`). The conversion uses nothing that numpy 1.22 reads differently: a tuple of equal-shape integer arrays.
