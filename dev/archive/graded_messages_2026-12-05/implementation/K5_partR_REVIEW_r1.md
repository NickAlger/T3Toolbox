SIGN OFF

# K5 part R: review, round 1

Reviewer 4 of K5 (Claude), 2026-12-04. Under review: the uncommitted diff of `t3toolbox/`, `tests/` and `docs/` on
`k5-wip` (`HEAD` `eca9d6d4`, whose library and tests are part S's commit `8f420e40`): 13 library files, 14 test
files, 3 pages, no example. Plan: `k5/REVIEWER4_PLAN.md`. Handover: `K5_partR_HANDOVER.md`. Scratch:
`scratchpad/k5_reviewer4/` (`R2/` the remake, `Sx/` part S, `Spkg/` part S's library frozen as `t3toolbox_T`,
`runs/` the long runs, `out/` the records).

**Reproduction, checked first.** `BASE=8f420e40 TREE=R2 remake.sh R1 R2 R3 R4 R5_tests R6 R7 R8_item5 R9` gives the
working tree's `t3toolbox/`, `tests/`, `docs/` and `examples/` exactly (`diff -rq`; the untracked `docs/_build` and
`docs/_static` aside). Every run below is on that tree, so it is the final one (R9 and decision 156 included).

**Verdict: SIGN OFF.** Part R can be squashed with T and S and pushed as it stands. The checks show:
- no value moved: every engine and unscale call of the suite that runs on part S and on part R is bitwise the same,
  and every node's values on the real modes are the same, but nodes whose subject part R changes;
- every refusal is the table's, whole message, its named fix run, the same under `jax.jit`;
- nothing the design keeps is refused: the frontend end to end, a backend user's whole walk, the ragged layer;
- the deletions are complete, the public surface and the imports exactly as designed.

There is no blocking and no should-fix finding. Seven minors (§9), none a defect of behaviour; two are texts for K7 or
P19, the rest small enough for the squash or a later slice, at the orchestrator's choice.

## 1. The suite and the tally

| run | tree | result | time |
|---|---|---|---|
| R2 (K5 reviewer 3) | part S | 2,006 passed, 7 skipped, 1 xfailed, 95,078 subtests | 39:23 |
| **R3** | part R, final (`R2/`), `-v -n 2 -p r2_witness -p k5_ragged_witness` | **2,034 passed, 7 skipped, 1 xfailed, 95,202 subtests**, 0 failed; one warning, part S's (adam on a manifold) | 33:28 |

This is the first whole run on the final tree: the builders' run (2,033, 95,183) predates R9, which adds one node
(`test_each_twin_refuses_each_of_its_per_mode_arguments`, 18 subtests) and one subtest (`ut3_full_sum` in
`TestTheTwinsWithJunk`): 2,033 + 1 and 95,183 + 19.

**The tally by node and label** (`k3/reviewer_tools/r2_tally.py`, R2's log against R3's): 2,004 SAME, 30 NEW, 2
GONE, 5 FEWER, 3 CASES-DIFFER; no OUTCOME, MORE or RELABELLED. Each is part R's:
- **NEW (30):** the 21 nodes of `TestTheUniformBackend` (the builders' 20 and R9's one), the 3 of
  `TestPackBatchPacksARaggedBatchOnce`, the import-graph test, the two item-5 tests, the walk, the absence test of
  the re-exports, the renamed `test_a_ragged_sample_is_refused_naming_the_packer`. (The handover's 31 counts the two
  `test_packing` tests that the nested-class slip had moved; R9 moved them back, so against part S they are SAME.)
- **GONE (2):** `test_the_re_exports_are_the_same_functions` (its subject deleted; replaced by
  `test_the_packers_are_not_re_exported`) and `test_a_ragged_sample_is_packed_by_the_engine` (replaced by the renamed
  refusal test, its fix run).
- **FEWER (5):** `TestTheUniformEdgeOfOne` (3 nodes) and `TestTheUniformTwins` (2). **No assertion was lost in the
  move:** I diffed both classes. The removed rows are the ragged `y` / full weight on a uniform frame (mixed edges,
  per-mode size-1 patterns: a packed array cannot hold them; the list form is now E3/E4, asserted in
  `TestTheUniformEdgeOfOne` itself by type and words) and the twins' ragged-sample rows (now E1/E2 per twin, words
  and fix, in the refusal class). Every packed row stays; `TestTheUniformTwins` gains a packed-index row for entries,
  which part S never ran (it gave entries only the tuple).
- **CASES-DIFFER (3):** the frontend's U6 row (deleted, D9) relabelled "U6 (the backend S3)" in two files; the
  oracle's "a ragged y mode wider than its N_i, within N" case replaced by "a ragged y on a uniform frame" (O1: a
  ragged `y` on a uniform frame is now refused whatever its widths).

**The 21 nodes part T left:** all present and converted, or replaced as above (the first read's list, rechecked by
the tally).

## 2. The values: nothing moved

**On the real modes, node by node** (`r2_witness.py compare R2 R3`): 2,012 nodes common, 2,004 SAME, 0
PADDING-ONLY, 8 DIFFER, each a node whose calls part R changes: the 5 FEWER nodes (fewer calls; `TestTheUniformTwins`
also its new packed-index rows), `TestPackSampleAndData::test_the_forms` (its `pack_sample` rows gone), the two U6
nodes (one more `ut3_unscale_coordinates` call, the S3 row). RAISED sets changed on 20 common nodes, every change a
row of the table: D5's rule words (both layouts), E6, E11, E12, E14, S3, B1, O1.

**D3, the dual-engine witness** (`r3_dual.py`, part R replayed on part S frozen from `8f420e40`, reviewer 3's 40
files, `-n 2`: 1,274 passed, 65,627 subtests):
- 358,090 calls replayed (1,820 traced or jax, not replayed): **BIT 357,169**; RAISE-SAME 325; RAISE-DIFF 276;
  S-RAISE-ONLY 45; DIFF 275; no SZ, RND, ZEROED or T-RAISE-ONLY.
- **DIFF 275:** exactly the 275 calls of part S's own D2 in the same 12 keys: the negative controls of
  `TestTransposeOutputHygiene` and `TestKpAtTTSlack`, which patch the engine's masking in the tree under review only.
  Not a value of part R.
- **S-RAISE-ONLY 45** (ran on part S, refused on part R): all in `TestTheUniformBackend`, each a table row (E1, E2,
  E3/E4, E6/E7, E8 to E10, S2, S4, S5).
- **RAISE-DIFF 276:** the table's changed words, on the uniform layout and, by D5, on the ragged one (`y`, the full
  weight and the block weight now in `packing`'s rule core's words).
- **Every ragged call that runs is BIT.**

Also: `k5_values.py`, 550 arrays bitwise part S's; the junk matrix (1,857 rows) every block clean, the cast's four
`'w'` rows apart, as on part S. These settle the battery the handover cites (my own arrays, not the builders').

## 3. Every refusal is the table's

- **`r4_table.py`** (mine, from prose §0, not from the builders' tests): 150 rows on the final tree, **150 hold**:
  the whole message (the words, `<given>`, the fix with its `N`), the fix the message names run with the `N` read back
  out of it and compared with the ragged layer's answer (E1 to E5, S2, O1), and each engine and twin refusal run again
  inside `jax.jit` with the refused argument traced: same type, same words (none reads a traced value). The rows
  include T1 for all 19 twins and E1/E2/E5 through every twin argument (21), S4 and S5 (the closer's), F1, W1, B1, B2,
  O2. On part S: 19 of 150, the ACCEPT rows.
- **`k5_refusals.py`** (K5r1's 65 rows): 65 of 65.
- **The builders' class** read row by row: words before `;` exact, the fix asserted, and run where it names a packer
  (E1, E2, E3/E4, E5 via the transpose, S2, O1) or a conversion (E8, E9: the uniform objects' `.data[:2]`).
- **The closer's additions**: S4 and S5's words and their order (before any selection) are as the prose marks them;
  `_with_K`'s `typ.Optional[RaggedOrPacked]` is right (it returns the full weight in the form given); the cast
  sentence is true (decision 147); the count of 19 twins is right (`__all__` of both modules).

## 4. Nothing the design keeps is refused

- **The frontend**, end to end in R3: green; `test_packed_frontend`, `test_frontend_sampling` among it.
- **A backend user's walk** (`r4_walk.py`, only `t3toolbox.backend` named, `N = 13` above every mode): the checkers,
  the packers, `frame_shape`, `frame_stack_shape`, `frame_padded_width`, `pack_batch`; per kind the oracle on the
  point (`f`, `g`, `y_block_sumsq`, `f_resolution`) and on the frame (`Jp_norm_sq` with variations converted by
  `ufv_conversions`), one `newton_cg` and one `mc_sgd` run: against ragged, queries to 2e-16, losses to 8e-14. CLEAN.
  No fiddly step left but minor 3.
- **What still hands the uniform backend a ragged object** (`k5_ragged_witness`, R3): only the refusal tests
  (`test_ragged_sequences`, the oracle's O1, `TestTheUniformEdgeOfOne`'s E3/E4 rows, the renamed E1 test).
- **The ragged layer:** every ragged engine call BIT (D3); its messages change only by D5, as prose §0 now says (R9).

## 5. The store given as a sequence (decisions 154 to 156), traced independently

My own instrumented run (`out/r4_trace.py`: `_core_shapes` wrapped to count every call with `uniform=True` and a
sequence; the three kinds, a frame and a point, `z`, `f`+`g`, `JtJp` with variations; each store in turn as a tuple
of padded slices and as a list of ragged cores; plus the oracle and `ut3_probe` with `G` a tuple): **the spy counted
0 calls.** No uniform path reaches the dropped branch. The outcomes: padded slices run bitwise (33 cases); ragged
cores raise numpy's `ValueError` (33); a sequence in the first store makes `frame_form` read the frame as ragged, so
the ragged layer's refusals answer (30). This is the closer's trace, reproduced. **Decision 156's test** (`ValueError`
or `IndexError`) is right for what it pins: the error is numpy's, its type varies by numpy generation, and K7 makes it
the library's (minor 4 suggests one more assertion).

## 6. The gate, the slow tier, the floor

- **The gate without its suite** (`run_gate.sh`, working tree): module doctests 342 passed; quickstart 0 failed;
  pages 47 files, 0 failed; examples 14, 0 failed, every `.log` the same as part S's gate's but timing lines; **Sphinx
  `-W` 0 warning lines** (779 s).
- **The built pages read:** the vector I/O section ("one form per layer"; the backend user packs with
  `frame_padded_width`), "What the padding may hold", the naming page's fitting line, the glossary's link (resolves to
  `#the-vector-i-o-boundary-one-form-per-layer`). No built page names a deleted name. One unresolved role in the
  rendered API (`t3_unscale_coordinates` in `t3toolbox.fitting`'s page) predates part R (`fitting.py` unchanged).
- **The slow tier**, serially, the three files: 81 passed, 28,795 subtests (7 + 45 + 29; 12,790 + 286 + 15,719: part
  S's counts and the handover's).
- **The floor** (`tttt`: Python 3.9, numpy 1.22, jax 0.4.30): the 14 changed test files and the program-size and
  gradient classes of `test_dispatch`: 337 passed, 3 skipped, 0 failed (the store test included).

## 7. The deletions, the surface, the imports, the annotations

- **Deleted names** (`k5_scan.py` A, and grep of `docs/`, `examples/`, `README.md`): none but the absence tests'
  strings and a test's name.
- **The released rows** (`k5_released.py`, part S against part R): B1, B3, B4, R1 to R7, R10, R22, R24 change, each to
  the table's `TypeError` or `AttributeError`; the released silent case (R24/B3/B4, a ragged sample of the wrong
  widths) is refused. **R25** (a 2026.5.0 transpose call, `c` first) goes from `pack_vectors`' `TypeError` to
  `frame_form`'s `ValueError`, as R20 already does: for P19's note.
- **The open silent case is stated** (a packed array built for other mode sizes at the same `N`): the engine's module
  docstring, `ut3_sampling`'s, `utv_sampling`'s, and `ut3_unscale_coordinates`' "its widths cannot be checked once
  packed".
- **Surface** (`r4_static.py`): `sampling_variables.frame_padded_width` added; `ut3_operations.is_packed`,
  `pack_if_ragged`, `pack_vectors`, `unpack_vectors` and `uniform_fitting.pack_sample` removed; nothing else.
- **Imports:** `-> ut3_operations` removed from 7 modules, `-> packing` added to `data_preparation` and
  `optimizers`, `ut3_operations -> packing` removed; no cycle among the backend's top-level imports.
- **`typ.Any`:** 27 removed, 7 added, each a refuser's argument (`_require_uniform_engine_arguments` x6,
  `_packed_refusal_end`), honest: the function exists to take any object and refuse a wrong one. The 9 left in the
  touched signatures (the handover's table) are these 7 and two older ones.
- **R6's annotations, function by function, against what passes:** `RaggedOrPacked` where the form passed is the form
  returned (`r_step`, `w_tilde_step`, `_with_K`), the written union where only read: right, but for numbers (minor 1).
  The comment columns of every touched signature are aligned, wrapped below a long type as the style note says; one
  re-flow slip outside the signatures (minor 2).

## 8. Mutants

Each on a copy of the final tree (`Rm/`), restored after each (checked by `diff -r`). KILLED = a test failed.

| set | result |
|---|---|
| the builders' `k5/mutants_R.py` (M10 to M16) | **54 of 54 killed** (M16 by R9's `test_each_twin_refuses_each_of_its_per_mode_arguments`) |
| mine, `r4_mutants.py` (56) | **52 killed**; H SURVIVED as it must (its control Hc KILLED: the junk test's ragged reference is what kills); **3 survive**: C8, D7, F2 (below) |
| of those, family B (each twin converting one ragged per-mode argument itself) | **21 of 21 killed** (my preparation's survivor, the probe Hessian's `c`, now killed by R9's test) |
| K5r3's `r3_mutants.py` (part S's) | 16 run, 13 killed; X12, X16, Q17 survive, **the three part S's review already found surviving and carried to K7** (decision 153); X14 and Q18 have no subject (part R deleted `_data_space_arrays` and the sequence branch) |
| the builder's `k5/mutants_S.py` (part S's) | 13 of 13 run killed (M12c by hand: R3 rewrote its anchor; killed, 14 failed); none lost |

**No kill lost on a path part R keeps.** My three survivors are test gaps, not defects (the code is right in each;
`r4_table.py` catches C8's and D7's change):
- **C8** (the sample's refusal skipped when `y` is given): no test refuses a ragged sample on a call that also has `y`
  (every E1 row asks `z`). A ragged sample whose members all have the padded width could then run unrefused (the released R24 case).
- **D7** (`ut3_apply`'s T1 naming `apply.t3_apply_corewise_tangent`): `test_T1_...` asserts the twin's name with
  `assertIn`, and the right name is a prefix of the wrong one; the fixes of the other rows are asserted the same way.
- **F2** (`ut3_unscale_coordinates` not checking `d` of the scales): no row gives scales of another `d`; with
  `(1, N)` the loosened check would broadcast mode 0's scales over every mode, silently (measured on the mutant).

## 9. Findings

There is no blocking and no should-fix finding.

1. **Minor: the new annotations of `y` and the full weight leave out numbers.** The engine's and `computed_names`'
   `y` and `full_weight` (`typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]]`) and the steps' `full_weight` /
   `r` / `y` unions do not admit a Python number, but a number is accepted and runs where `z`'s shape is `()`:
   `sampling_variables('entries', frame, index, ('f',), y=0.5, full_weight=2.0, block_weight=1.0)` with `W = ()` runs
   on both layouts (measured), because the rule core reads a number as a 0-d array (`_check_against_z`'s and
   `_check_data_space`' own annotation is `typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]`). **Fix (one
   step, texts only):** write `numbers.Number` into those unions as the rule core does, or leave it to the `typ.Any`
   audit with this example. No value is involved.
2. **Minor: two comments moved out of their column** (`t3toolbox/optimizers.py:282` and `:308`): R3's repointing
   (`ut3_operations.unpack_vectors` → `packing.unpack_vectors`, 7 characters shorter) left their `# an old packed
   dataset, to its modes` at column 60, where their neighbours' (`:285`, `:311`) and their own before part R are at
   67. **Fix:** 7 spaces each. (The deletion is P17's, which may make this moot.)
3. **Minor, for K7 or P19: E8's and E9's fixes name the converters without the widths.** On a point padded wider than
   its default ranks (`t3_to_ut3(x, N=7, n=4, r=4)`), the named fix `ut3_conversions.t3_to_ut3` of the ragged
   direction (default `n`, `r`) meets E12 next (measured); E12 names the sizes, so a user gets there in two steps.
   The fix could say "with the point's `N`, `n`, `r`" (likewise E8, the frame's widths).
4. **Minor: decision 156's test could pin "not yet refused" itself.** It accepts `ValueError` or `IndexError`, rightly
   (§5), but would also pass if the library raised a `ValueError` of its own there. One more assertion, that the
   message does not start with `sampling_variables:`, makes the docstring's claim the test's; K7 then changes it
   with its refusal.
5. **Minor, carried: E7's second ending** tells a probe kind's held `f`, `r_block_sumsq` or `Jp_norm_sq` about "an
   apply or entries c": the signed-off wording, left to K7 or P19 (decision 156).
6. **Minor: three test gaps found by my mutants (§8), the code right in each.** (a) S3 has no row of another `d`:
   add scales of shape `(1, N)` and `(d - 1, N)` (the loosened check would broadcast silently). (b) T1's twin name,
   and the fixes, are asserted by `assertIn`: assert the message's end exactly (`message.endswith(twin)`, or the whole
   message as `r4_table.py` does). (c) No E1 row has `y` given: one row with `('f',)` and a packed `y`.
7. **Minor: the records.** The handover's §10 list is right as far as I checked it (the 20/21 count of new
   refusal-class nodes; "three names" for five; the two records that still say `ut3_full_sum` masks by a product);
   also `partR_records/any_table.txt`'s header says "K1" (the tool's label). None changes the code or the tests.

## 10. Can K5 be squashed and pushed as it stands

Yes. Nothing here needs a change before the squash. Minors 1, 2, 4 and 6 are one short step if the orchestrator
wants them in K5 (annotation texts, two comment columns, a few test rows and assertions; checked by rerunning
`tests/test_ragged_sequences.py`, `tests/test_data_preparation.py`, the module doctests of `sampling_variables` and
`sampling_steps`, and my mutants C8, D7, F2, which must then be killed); otherwise 1 goes to the `typ.Any` audit and 6
to K7 with the guards' coverage. 3 and 5 belong to K7 or P19, 7 to the records.

Nothing of mine is running. Every working copy is under `scratchpad/k5_reviewer4/`; the working tree is as I found
it, but for this file and my plan, tools and carry-over section.
