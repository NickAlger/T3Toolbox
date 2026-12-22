# K7 part D: handover

2026-12-05, written by the part D implementer on `k7-wip` (part D built from `f832a93a`; `HEAD` moved to
`7cdc7c85` meanwhile, dev files only: `git diff --stat f832a93a 7cdc7c85 -- t3toolbox tests docs examples` is
empty). Part D is in the working tree, uncommitted: **12 files, `t3toolbox/` (6), `tests/` (6), +813 −88; nothing
under `docs/` or `examples/`, no new file under `t3toolbox/` or `tests/`.** Built from `K7_DESIGN_NOTE.md` revision 2
(§2 D, §5, §6), `k7/prose_edits.md` (§0, §1), decisions 176, 179, 180, 181 and **182** (step D11, ruled after the
scratch-copy proof). Records: `k7/partD_progress.md`, `k7/partD_records/`, the suite log
`k7/partD_records/suite_v.log.gz`.

**The claim.** Part D does what the note's §2 D says, plus decision 182:
- the frontend `LocalModel`'s same-frame guard on a uniform frame now masks both frames before the numerical compare,
  and refuses other rank masks or other mode sizes structurally (safe mode, unsafe mode, `jit`);
- a frame's stores are read by their container on both layouts;
- a member of a sample that is not an array is refused on the six rescalings and in the ragged engine's reader, a
  number too in that reader (D11);
- K6's three `.array` endings, E7's second ending, and E8/E9's fixes (now with the frame's widths) have new words;
- G-3's two precondition sentences and the two `corewise_equal` docstrings;
- the tests that pin all of it.

**It changes no value:** 5,657 cases are bitwise against the base. Every other change is a refusal or a word.

**How part D is made.** Eleven scripts in `k7/steps/`, each taking a tree's root and asserting every replacement once:

    cd dev/graded_messages/implementation/k7/steps && BASE=f832a93a TREE=<dir> ./remake.sh D1_fitting \
        D2_sampling_variables D3_jets_data_preparation D4_texts D5_tests_ragged_sequences D6_tests_jets \
        D7_tests_data_preparation D8_tests_fitting D9_tests_sampling_uniform D10_tests_packed_frontend \
        D11_shapes_first_and_a_number D12_guard_texts

`diff -r` of such a tree against the working tree shows only the other sessions' files, `docs/_build`, `docs/_static`
and `docs/make.bat`'s line endings (a `git archive` export attribute).

## 1. What was built, step by step (against the note and the prose)

| step | file(s) | what | against |
|---|---|---|---|
| D1 | `fitting.py` | G-1: `_require_at_frame` on a uniform frame: mode sizes and rank masks compared structurally, then the four supercores masked (`ufv_masking.ufv_apply_frame_masks`) before `frames_equal_or_skip`; the `ufv_masking` import. F5: `_sample_widths` calls `jets._require_sample_members` in place of its own loop; the two rescalings' `Raises` | `proto_lib.py` parts G1, F5 verbatim; prose §1.4, §1.6 |
| D2 | `backend/sampling_variables.py` | F1-F4: `frame_form` reads each other store's container (code verbatim) and its docstring paragraph; E7's second ending; E8/E9's fixes with the widths (`N`, `nD`, `nU`, `rL`, `rR` read off the frame) and the docstring; F6: `_require_ragged_engine_sample` reads the input jets' members by `packing._is_member`; its docstring; the engine's `Raises` | parts F14, F6; prose §1.1-1.3, §1.7 |
| D3 | `backend/jets.py`, `backend/data_preparation.py` | `jets._require_sample_members` (new, private); the four backend rescalings call it after `_require_ragged`; their `Raises`; S4's three ends (C3, C4c, C8); G-3's sentence in `affine_jet` | parts F5, S4, G3; prose §1.5, §1.6, §1.8 |
| D4 | `backend/fitting.py`, `uniform_tucker_tensor_train.py` | G-3's sentence in `LeastSquaresBatch.data_metric`; the two `corewise_equal` docstrings | part G3; prose §1.5, §1.9 |
| D5 | `tests/test_ragged_sequences.py` | F1-F4 (replacing K5's `test_a_store_given_as_a_sequence_of_cores`, knowingly); a jax array and a tracer as a store; E7's rows and the fix of a probe `f`; E8/E9's words, and a new test that runs each fix as named on a frame padded `N=7, nD=4, nU=5, rL=3, rR=5` and a point padded `7/4/4`; `TestASampleMemberThatIsNotAnArray` (F6); the converter imports and a `_leaves` helper | note §5 |
| D6 | `tests/test_jets.py` | C3, C4c, C8 rows; `test_the_named_fixes_on_hostile_PackedVectors` (S4) | prose §0 S4 |
| D7 | `tests/test_data_preparation.py` | F5, F5b, F5c: 34 rows | prose §0 F5 |
| D8 | `tests/test_fitting.py` | `TestTheUniformSameFrameGuard` (G-1, m2): both halves of the bug in three modes | note §2 D, §5 |
| D9 | `tests/test_sampling_uniform.py` | `TestTheCarriedCases`: unequal padded bond widths; the one-hot `'w'` dtype; 0/1 float masks; an entries index at `W = (0,)` | rev 0 §3.4 (b), (d), (e), (f) |
| D10 | `tests/test_packed_frontend.py` | `test_pickle` rewritten (m3) | note §5 |
| D11 | `fitting.py`, `backend/sampling_variables.py`, `backend/fitting.py`, two test files | decision 182: (1) the guard compares mode sizes and masks only once the supercores' shapes agree (a frame padded wider keeps "different core shapes", which D1 had turned into "other rank masks"); (2) the reader refuses a member with no axis (a number, a 0-d array) with the engine's own `ValueError` and words, taking `order` for them (the engine passes its own, the oracle the batch's), so that the oracle's own sums refuse it too | decision 182 |
| D12 | `fitting.py` | texts only (the review's minor, after part D's sign-off): the module docstring and `LocalModel`'s class docstring called the same-frame guard numerical and skipped under `unsafe()`/a trace. Before (module): "a step at a different frame raises the numerical same-frame guard (skipped under ``safety.unsafe()`` / a jax trace), like :py:class:`~t3toolbox.manifold.T3Tangent`." After: "a step at a different frame is refused by the same-frame guard, like :py:class:`~t3toolbox.manifold.T3Tangent`'s: other core shapes, mode sizes or rank masks always (a structural check, in safe mode, under ``safety.unsafe()`` and under a jax trace), other values on the real slots by a numerical check (made in safe mode, skipped under ``safety.unsafe()`` and a jax trace)." Before (class): "must be a tangent at :py:attr:`frame` (the same-frame guard, numerical, skipped under ``safety.unsafe()`` and a jax trace)." After: "must be a tangent at :py:attr:`frame`. The same-frame guard refuses other core shapes, mode sizes or rank masks always (a structural check, in safe mode, under ``safety.unsafe()`` and under a jax trace), other values on the real slots by a numerical check (made in safe mode, skipped under ``safety.unsafe()`` and a jax trace)." Proof: applies once after D1-D11 on a copy from `f832a93a`; `fitting.py` parses to the same syntax tree but for these two docstrings; its doctests pass (6); `diff -r` of the copy against the working tree empty. No suite run (texts only). | the review's minor |

The library after D1-D4 equals a `proto_lib.py`-applied tree but for the texts that are prose only
(`partD_records/lib_vs_proto.diff`): E7, E8/E9 (prose §1.2-1.3, code the prototype does not carry), the docstring
paragraph of `frame_form`, the `Raises` items, the reader's docstring, the `corewise_equal` docstrings, and G-3's
`affine_jet` sentence (a paragraph of its own, not joined to a line's end).

## 2. The tests, and what each establishes (every reference independent of the code under test)

- **`test_fitting.py::TestTheUniformSameFrameGuard`** (7 tests). The model is on a point padded `N=7, n=4, r=4`, so
  every supercore has padding. The real slots of each supercore are read off the frame's masks and mode sizes; the
  test asserts the junk landed in the padding only.
  - Junk in the padding: accepted in safe and unsafe mode, `gn_hessian` and `evaluate` bitwise those of the same
    variations at the model's own frame; under `jax.jit` bitwise the jitted call at the model's frame.
  - A real slot moved: refused in safe mode with the numerical words; runs under `unsafe()`.
  - Other rank masks (mode 1's down rank one less, the tangent built under `unsafe()`): refused with "its frame has
    other rank masks, a different tangent space" by `gn_hessian`, `evaluate` and `retract`, in safe and unsafe mode
    and under `jit`.
  - Other mode sizes: "other mode sizes ((4, 5, 4) vs (4, 5, 3))", in safe and unsafe mode.
  - A frame padded wider (D11): the words of different core shapes, in all three modes.
  - On the base library the first six tests gave 9 failing reports (the padding-only frame refused in safe mode;
    other masks accepted under `unsafe()` and `jit`; other mode sizes with the numerical words); the padding-only
    `jit` test passes there too (the trace skipped the check).
- **`test_ragged_sequences.py`**:
  - `test_F1_to_F4_a_store_in_the_other_layout_s_form`: 11 rows (U, R, L as lists or tuples of padded slices or of
    ragged cores; a `PackedVectors` as U; G of a point; U, R, L or G as one padded supercore; L or G as one array of
    equal cores, on a tight point with TT ranks 1). Each row goes through the engine, the twin of its module, the
    oracle and `frame_stack_shape`, with the whole message. Each fix runs to its end: `np.stack` and `tuple(...)`
    bitwise the call in form; a whole conversion compared with the other layer's `z`, real slots per mode.
  - `test_F1_a_jax_array_or_a_tracer_as_a_store_is_one_array`: `frame_form` and `frame_stack_shape` on jax stores;
    the engine under `jit` with the four stores traced, close to numpy.
  - `test_E6_E7_...`: E7's words for a probe `f` and an apply `Jp`; the fix (one array) runs.
  - `test_E8_E9_E10_...`: the words with the default widths, which the test reads off the ragged frame and point.
  - `test_E8_E9_the_fix_names_the_frame_s_widths`: E8 on the unequal frame, and E9 on that frame and on the wider
    point. The whole message, the conversion as named run against the ragged call per element, and the conversion
    at the default widths refused (E12).
  - `TestASampleMemberThatIsNotAnArray` (5 tests): `None`, a string, a list, a tuple and a dict, through the engine
    (probe, apply), `t3_probe`, `t3_apply`, `tv_probe`, the oracle's `f` and its sums alone. Each gives one
    `TypeError` with the whole message; the fix (`np.asarray`) is bitwise the call on arrays. A number in mode 1 or
    mode 0, or a 0-d array, gives the engine's whole `ValueError` on every reader, the sums-only query included, and
    at a jet shape `(1,)` too (D11). Members of one axis at `W = ()` still run. An entries index member may still be
    a list. A traced sample runs under `jit`.
- **`test_jets.py::TestTheCarriedRefusals`**:
  - C3, C8 name `.unpack()`, and their fix is `.unpack()` (the two rows whose fix was `.array` now run
    `.unpack()`). C4c has its new words, its fix `.array` on a zero-padded weight.
  - `test_the_named_fixes_on_hostile_PackedVectors`: `.unpack()` of `PackedVectors` with `inf`, `-inf` and `nan`
    in the padding gives the ragged call (C3, C8 both places). C4c's `.array` with finite junk in the weight's
    padding: the real slots equal the ragged call's and the padding is zero. With `inf`/`nan` there: the real slots
    are equal and the padding is not finite (what the words warn of). The test slices the real slots and the
    padding by the mode sizes.
- **`test_data_preparation.py::TestTheRaggedOnlyHelpers`**: F5 (2 frontend faces × 5 member kinds), F5b (4 backend
  faces × 5), F5c (4 backend faces, a number). Each row has the whole message; the fix runs for a list and a tuple
  (`np.asarray`, against the backend function on the arrays) and for a number (an array of the mode's shape).
- **`test_sampling_uniform.py::TestTheCarriedCases`** (4 tests):
  - A frame padded `N=7, nD=4, nU=5, rL=3, rR=5` against the ragged engine for every kind: `z`, `r`, `f`,
    `r_block_sumsq`, `g`, `Jp`, `Jp_norm_sq`, `JtJp`. Each ragged array is the leading block of its uniform entry
    and the rest is exactly zero; the blocks are read off the ragged shapes.
  - The one-hot `'w'` dtype, against the ragged engine's and the literal dtype.
  - 0/1 float masks bitwise the boolean masks, with `inf`, `-inf` and `nan` in both supercores' padding and every
    output finite.
  - `W = (0,)` on both layouts and both frontends.
  - These pin today's behaviour: they pass on the base too and are killed by their mutants (W1, W2).
- **`test_packed_frontend.py::TestPackedVectors::test_pickle`**: with `inf`, `-inf` and `nan` in the padding, the round
  trip keeps the mode sizes, the bytes and the real slots. `corewise_equal` of that object with itself and with its
  round trip is `False` (the docstring's `nan` rule). With finite junk, the round trip is corewise-equal.

**Mutants** (`k7/mutants_D.py`, every edit asserted to apply once; record `partD_records/mutants_D.txt`): **24 of
24 killed**, and the unmutated tree passes. One mutant per change:
- D11a, D11b (the shapes-first compare; the reader's number check);
- G1a to G1c (no masking; no mask compare; no mode-size compare);
- F14u, F14r (each layout's store check);
- F5 (the frontend), F5b ×4 (each backend rescaling), F5c (the number check);
- F6a (no member check), F6b (the check moved into `_check_stacks`, killed by the sums-only rows);
- E7, E8, E9 (the old words), E8b (`rL`/`rR` read the other way);
- S4 ×3 (the old ends);
- W1 (the reader's TT widths swapped), W2 (`_masked` without `dtype=bool`).

The texts with no behaviour have no mutant (no test reads a docstring).

## 3. The evidence (commands and numbers)

All the runs use the `t3toolbox` env (`/home/nick/miniconda3/envs/t3toolbox/bin/python`, `python -B`), one at a time.

- **The scratch-copy proof** (`partD_progress.md`; scratch `.../scratchpad/k7_partD/`; records `partD_records/`):
  - the steps apply from `f832a93a`;
  - `lib_vs_proto.diff`;
  - the four evidence scripts on the built library reproduce `g1_check_r2_tD.txt`, `store_refusals_lib.txt`,
    `members_r2_tD.txt` and `s4_fixes_lib.txt` exactly (`partD_records/evidence/`). After D11, three of them are
    unchanged, and `members_today.py` gains two member kinds (`partD_records/d11/members_{base,d11}.txt`);
  - module doctests of the six changed modules: 65 passed;
  - each changed test file alone: green (`files_alone/`, before D11; `d11/test_{fitting,ragged_sequences}.txt`
    after);
  - the new rows red on the base library (D5: 93 failing reports; D6: 5; D7: 34; D8: 9).
- **No value moves.** `k7/battery_D.py` runs K6's battery's kind-first calls (the six rescalings, the block norms,
  `affine_jet`, the data metrics and converters; numpy, jax eager, `jit`) plus the engine on both layouts and every
  kind with directions, the oracle's sums, and the frontend `LocalModel` (manifold and corewise, ragged and
  uniform, plus the uniform model on a tangent at a copy of its frame). It ran in `save` mode on the base and
  `compare` on part D: **5,657 cases, 0 differ, 0 raised**, after D1-D10 and again after D11
  (`battery_D_base_vs_built.txt`, `d11/battery_D_base_vs_d11.txt`).
- **Mutants:** 24 of 24 killed (§2).
- **The working tree**: D1-D11 applied; `diff -r` against the scratch tree is empty (see the top).
- **The suite**, `pytest tests/ -v -n 2 -p no:cacheprovider` on the working tree: **2066 passed, 7 skipped, 1
  xfailed, 1 warning, 96,054 subtests passed, 0 failed** (35:41; `partD_records/suite_v.log.gz`). Against K6 part R's
  log (2047 passed, 95,856 subtests), by node (`k1/tally.py`, `tally_k6R_vs_partD.txt`) and by subtest label
  (`label_tally.py`, `label_tally_k6R_vs_partD.txt`), 23 nodes differ:
  - 20 new nodes (§2);
  - 1 removed: K5's `test_a_store_given_as_a_sequence_of_cores`, replaced knowingly;
  - 2 changed: `test_data_preparation.py::TestTheRaggedOnlyHelpers::test_every_refusal_with_its_words_and_its_fix`
    gains the 34 labels F5/F5b/F5c (129 to 163); `test_jets.py::TestTheCarriedRefusals::test_every_refusal_with_its_
    words_and_its_fix` loses "C3 probe_data_metric r a PackedVectors, the ragged fix", the duplicate C3 row (35 to
    34), its one C3 row now running `.unpack()`.
  - No other label moved: the `file:line` labels of the interpreter's literal-site tests are not in the diff.
- **The gate without its suite**, on the working tree (`run_gate.sh ... doctest-modules doctest-quickstart
  examples`, `partD_records/gate/results_tree.tsv`):
  - doctest-modules PASS, 349 passed;
  - doctest-quickstart PASS;
  - examples PASS, 14 examples, 0 failed.
- **The docs steps on a copy** (`remake.sh` with `BASE=7cdc7c85`, the commit, and D1-D11, CHANGELOG.md included;
  `run_gate.sh` copied into it; `gate/results_copy.tsv`):
  - doctest-pages PASS, 47 files, 0 failures;
  - sphinx `-W` PASS, 0 warning/error lines (`gate/sphinx_copy.log.gz`); its html and doctrees deleted.
- **The floor** (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30), the six changed test files serially
  (`partD_records/floor/`): `test_ragged_sequences` 48 passed; `test_jets` 30; `test_data_preparation` 32;
  `test_fitting` 50; `test_sampling_uniform` 31 passed, 2 skipped; `test_packed_frontend` 44 passed, 1 skipped (line
  242, an older jax's words: not part D's). `test_dispatch.py` is not touched by part D.
- **The slow tier**, serially on its three files (`run_gate.sh slow`: `T3TOOLBOX_SLOW_TESTS=1`,
  `test_oracle_sweep.py`, `backend/test_uniform_curvature.py`, `test_sampling_uniform.py`): **PASS, 85 passed, 28,831
  subtests** (27:54; `gate/results_slow.tsv`, `gate/slow.log.gz`). K6 part R's was 81 passed, 28,795 subtests; the
  difference, +4 tests and +36 subtests, is `TestTheCarriedCases` (4 tests, 36 subtests).
- **The surface and the import graph** (`k6/partR_records/tools/surface.py`, `surface_base_vs_worktree.txt`): no
  `__all__` changes. One new import edge: `t3toolbox/fitting.py` imports `t3toolbox.backend.ufv_masking` (prose
  §1.4; `uniform_manifold`, which `fitting` already imports, imports it too). `tests/test_import_graph.py` passes in
  the suite.

## 4. Readings, departures and choices (each with its reason)

1. **The engine's `Raises`, F6's clause** is written "or a member of a ragged sample is not an array" (the prose has
   the noun phrase "a member of a ragged sample that is not an array"), so that it reads with the item's "If ...".
2. **`_require_ragged_engine_sample`'s docstring** names `packing._require_index_members` with its module (the prose
   writes `_require_index_members`; it lives in `packing`).
3. **`PackedVectors.corewise_equal`'s return-line comment** says "equal stored arrays (padding included)", as its
   new docstring does. It said "bitwise-equal arrays", which is untrue of two arrays with the same `nan` bits.
4. **G-3's `affine_jet` sentence** is a paragraph of its own; the prototype joined it to the end of the line before.
   The words are the prose's.
5. **The `Raises` items the prose names without exact words** (§1.6: "a member of the sample that is not an array (a
   `TypeError`), or a number (a `ValueError`)") are written into each function's existing items:
   - the four backend rescalings name both;
   - the two frontend ones name the `TypeError` only (their `ValueError` item already names "a member of `sample`
     has no axis").
6. **E8/E9's widths on a point**: on a point `nU` is read off `B`, `rR` off `G` (as the prose's code does). Only `N`,
   `nD` and `rL` enter E9's words; E8 can only arise on a frame.
7. **K5's pinned test is replaced** by two tests (`test_F1_to_F4_...` and the jax one), as the note says. Its
   docstring sentence "not yet refused" goes with it.
8. **Decision 182 (D11), as ruled:**
   - (1) A trial tangent at the model's frame padded wider is refused, in every mode, with the shape compare's words
     ("different core shapes (...)"), as before K7; step D1 alone had given it "other rank masks". So the new words
     arise only where the supercores' shapes agree:
     - "other mode sizes" where the mode sizes differ (until K7 that case was the numerical refusal in safe mode,
       and accepted under `unsafe()`/`jit`);
     - "other rank masks" where only the masks differ.
   - (2) A number member: the reader now needs the jet shape for the engine's words, so its signature gains `order`
     (private; its two callers pass it). It refuses a 0-d array as it does a number (the layer reads a number as a
     0-d array). Members of one axis at `W = ()` still run (tested). Before K7 the sums-only query ran on both a
     number and a 0-d array; the engine refused both (`partD_records/d11/members_{base,d11}.txt`,
     `members_today.py` extended).
9. **A finding of this build, now closed by D11**: until D11 a number member ran through the oracle's own sums.
10. **Not a finding, recorded:** `members_today.py`'s backend `probe_rescale_direction` row reports a 0-d member as
    running. The script itself turns a member with a `.shape` into `w[None].repeat(2, 0)`, a one-axis array. That is
    an artifact of the script, not of the library.

## 5. What a user of 2026.5.0 meets (for P19's list), and every changed message

**Fixed (a CHANGELOG "Fixed" line; released in this form since 2026.2.0).** The frontend `LocalModel`'s same-frame
guard on a uniform frame had two faults:
- in safe mode it refused, wrongly, a trial tangent whose frame differs from the model's only in its padding (the
  supercores were compared unmasked); such a tangent is now accepted, with the values of the model's own frame;
- in unsafe mode and under `jit` it accepted, silently, a tangent at a frame of other rank masks (another tangent
  space). That is now a structural refusal in every mode: "trial tangent must live at the model's frame: its frame
  has other rank masks, a different tangent space", or "... other mode sizes ((...) vs (...)), ..." when the mode
  sizes differ and the supercores' shapes agree.

A frame padded to other widths keeps the words "different core shapes (...)".

**New refusals (each a `TypeError` unless said; the condition by its rule):**
- **A frame's or a point's stores, by their container** (F1 to F4), on every reader of a frame (the engine; every
  sampling function of both layers; `frame_shape`, `frame_stack_shape`, `frame_padded_width`; the oracle's `query`;
  the uniform geometries' `base_point` and `point_tangent`; the frontend `LocalModel.frame`):
  - on the uniform layout every store after the first must be one array (numpy or jax; a tracer is one), so
    anything else is refused;
  - on the ragged layout every store after the first must be a tuple or a list, so anything else is refused.
  - What ran before and is now refused: a list of padded slices on the uniform layout (every reader but the
    frontend's); a ragged store given as one array, or any non-container, where the reader did not read that store.
    For example, a generator as a store ran in four readers (`frame_shape`, `frame_stack_shape`,
    `frame_padded_width`, and the ragged engine's `z`): `partD_records/d11/generator_store.txt`.
  - Words: `sampling_variables: a uniform frame's stores are supercores, one array each (its layout is read off the
    first, D); got <S> as <given>; stack padded slices with np.stack(<S>), and convert a ragged frame whole with
    ufv_conversions.t3frame_to_ut3frame`. On a point: "a uniform point's cores ... (B) ...
    ut3_conversions.t3_to_ut3". On the ragged layout: "a ragged frame's stores are tuples or lists of d cores (its
    layout is read off the first, D); got <S> as <given>; for d cores of one shape pass tuple(<S>), and convert a
    uniform frame whole with ufv_conversions.ut3frame_to_t3frame" (on a point: "... ut3_conversions.ut3_to_t3").
- **A member of a ragged probe or apply sample that is not an array** (F6), on the engine, every ragged sampling
  function and the oracle, whatever is asked of it:
  - words `sampling_variables: every input is one array (numpy or jax); w[<i>] is a <type>`;
  - before K7: a list or a tuple crashed with `AttributeError` in `contractions.jet_contract`; `None`, a string or a
    dict met the shape's `ValueError`; the oracle's own sums ran on all of them.
- **A number (or a 0-d array) as such a member** (D11): the oracle's own sums (`y_block_sumsq`, `f_resolution`) now
  refuse it with the engine's `ValueError` and words, as `f` already did (before: they ran).
- **A member of a sample that is not an array on the six rescalings** (F5, F5b; the frontend `probe_` and
  `apply_rescale_coordinates`, the backend `probe_`/`apply_rescale_direction` and `probe_`/`apply_rescale_coordinates`):
  - words `<f>: sample (mode <i>) is one array (numpy or jax) of shape F_in_i+W+(N_i,); got a <type>`;
  - before: a list or a tuple ran (the arithmetic made it an array); `None` returned `nan` of the scales' shape on
    the backend coordinate functions; other kinds got numpy's errors.
  - A number on the four backend faces (F5c) is a `ValueError`, "<f>: sample (mode <i>) has shape (); an input jet
    has at least one axis, its mode edge last" (before: it ran and returned an array of the scales' shape).

**Changed words (the exception type unchanged):**

| row | where | was | now |
|---|---|---|---|
| E7 | the engine, a `PackedVectors` held where one array with no mode axis is due | `... got a PackedVectors (an apply or entries c has no mode axis: its .array is not one either)` | `... got a PackedVectors (the held <name> has no mode axis; a PackedVectors holds a per-mode object)` |
| E8 | the engine, ragged variations on a uniform frame | `...; a UT3Variations' .data[:2] is (V, H), and ufv_conversions.t3variations_to_ut3variations converts ragged variations` | `...; a UT3Variations' .data[:2] is (V, H), and ufv_conversions.t3variations_to_ut3variations(variations, N=<N>, nD=<nD>, nU=<nU>, rL=<rL>, rR=<rR>) converts ragged variations at this frame's widths` |
| E9 | the engine, ragged core directions on a uniform frame or point | `...; a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3 converts a ragged one` | `...; a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3(direction, N=<N>, n=<nD>, r=<rL>) converts a ragged one at this frame's widths` |
| C3 | `probe_data_metric`, `r` a `PackedVectors` | `... (its .unpack() is the ragged form, its .array the packed one)` | `... (its .unpack() is the ragged form)` |
| C4c | `probe_data_metric`, packed `r`, the full weight a `PackedVectors` | `... (its .array is the packed array)` | `... (its .array is the packed array, whose padding must be finite: this function holds no masks)` |
| C8 | `affine_jet`, `ww` or a direction a `PackedVectors` | `... (its .unpack() is the ragged form, its .array the packed one)` | `... (its .unpack() is the ragged form)` |
| G-1 | the frontend `LocalModel` (uniform), see "Fixed" | `... (it is at a different frame); run inside safety.unsafe() ...` for frames of other masks in safe mode | `...: its frame has other rank masks, a different tangent space` (all modes) |

**Docstrings, no behaviour:**
- `affine_jet` and the backend batch's `data_metric` state "It holds no masks: ...";
- `PackedVectors.corewise_equal` and `UniformTuckerTensorTrain.corewise_equal` say that the stored arrays are compared,
  the padding included, by numpy's rule for `nan`.

## 6. The `typ.Any`s in the signatures part D wrote or changed

- `jets._require_sample_members(sample: typ.Sequence[typ.Any], ...)` (new): its members are what it checks, so any
  object may arrive there (prose §4).
- `_require_ragged_engine_sample` gained `order: typ.Tuple[int, ...]` (no `typ.Any`).
- No other signature changed.

## 7. Left to part A+B+C and to P19, by name

- **Part A+B+C:**
  - the registry's four trial-tangent rows (G-1) should pass on this library (they failed on the base);
  - `test_sampling_uniform.py` now ends with `TestTheCarriedCases` and `ragged_shape_match`, and imports `t3`,
    `t3m`, `ut3`, `ufv_conversions` and `ut3_conversions`; part B's `UniformCase` and `TestKpAtTTSlack` edits do not
    meet them.
- **P19:** the CHANGELOG "Fixed" line for G-1 (both halves, §5) and the upgrade notes' new refusals and changed words
  (§5). The note's G-2 (the corewise retraction and projection pass the start's padding through) stays known, for the
  audit of the uniform retractions.
- **Outside the slice (seen, not changed):**
  - the frontend `fitting.LeastSquaresBatch(...)` constructor accepts any member kind (`members_today.py`'s row "RUNS");
    it is checked later by `check` / the model's build;
  - (closed by D12) `fitting.py`'s module and class docstrings called the guard numerical.
  - D12's scan of `t3toolbox/` and `docs/` for other sentences calling the local model's guard purely numerical:
    in the library, `_require_at_frame`'s own docstring opens with "else a NUMERICAL frame compare" but goes on to
    state the structural checks (left as it is); the other hits are the tangents' own guards (`manifold.py`,
    `uniform_manifold.py`: same-frame numerical for `T3Tangent`/`UT3Tangent`, true of them). Pages (P19's, not
    changed): `docs/numerical_contracts.md` §`fitting.LocalModel`, "**FRAMES** — `p` must live at the model's
    frame (checked numerically, identity fast path)"; the contributor catalog
    `docs/contributor/numerical_contract_catalog.md` §`LocalModel (fitting)` ("today `_require_at_frame` identity →
    `same_frame`") and its "blurs" item 1 ("The same-frame guard is labelled "structural" but is numerical
    (`fitting._require_at_frame` ...)"), both decision records of 2026.2.0.

## 8. How to reproduce

- The tree: the `remake.sh` line at the top, from `f832a93a` (or `7cdc7c85`: the same library, tests, docs and examples).
- The evidence scripts: `PYTHONPATH=<tree> python -B k7/{g1_check,store_refusals,members_today,s4_fixes}.py`.
- The battery: `PYTHONPATH=<base tree> python -B k7/battery_D.py save F`, then
  `PYTHONPATH=<part D tree> python -B k7/battery_D.py compare F`.
- The mutants: `python3 -B k7/mutants_D.py <copy of a part D tree> <python>` (it edits the copy in place and
  restores it).
- The suite and the tallies: `python3 k1/tally.py BEFORE AFTER`, `python3 k6/partT_records/tools/label_tally.py BEFORE
  AFTER` against `k6/partR_suite_v.log.gz`.
- The docs steps: on a remade copy with `run_gate.sh` and `timed.py` copied into its
  `dev/graded_messages/implementation/`.

## 9. What I did not check

- `tests/test_dispatch.py` was run only inside the suite; part D adds no op to it.
- The guard's cost was not measured; the reviewer of round 2 measured the masking as noise.
- The plugin's and the registry's drafts (part A+B+C's) were not run on this tree.
- The floor ran without the subtest plugin's counts.

## 10. Left running

Nothing. The scratch trees under `.../scratchpad/k7_partD/` are deleted; the logs worth keeping are in
`k7/partD_records/` (the suite log gzipped).
