# K2: handover (the builder)

Built on `graded-messages` at `d49e6e73` (library = `6229d101`; dev records only above it), in one part, by the signed-off
and approved design: `K2_DESIGN_NOTE.md` revision 2, `k2/prose_edits.md` revision 2, `k2/packing_draft.py`; reviews
`K2_DESIGN_REVIEW_r1.md` to `_r3.md` (SIGN OFF), responses `_r1`, `_r2`; the orchestrator's rulings
(`K2_BUILD_NOTES.md` §7; the nit on `np.bool_`). Nothing committed. Scratch: `scratchpad/k2_builder/` (deleted at the
end). Build scripts kept in `k2/records/` (`step1_packing.py`, `step3_edits.py`: each refuses a built file; do not rerun).

## 1. What changed

**Library** (`git diff 6229d101 -- t3toolbox`, plus the new file):
- `backend/packing.py` (new, 879 lines): the draft as signed off, the moved core's docstring prose §2.4's text (jets'
  with its first paragraph and last sentences replaced), pasted by `k2/records/step1_packing.py`.
- `backend/ut3_operations.py`: the definitions of `pack_vectors` and `unpack_vectors` replaced by one import line
  among the module's imports (B9), `from t3toolbox.backend.packing import pack_vectors, unpack_vectors  # re-exported
  (__all__)`; the module docstring (§2.6); `pack_if_ragged`'s relative role repointed (F1). **Built first and alone,
  then the targeted run** (§3).
- `backend/common.py`: `RaggedOrPacked` with its docstring literal, in `__all__`; `xcat`'s header, docstring and
  sequence branch; `xappend`'s and `xprepend`'s headers (§2.1).
- `backend/jets.py`: imports `packing`; `_check_against_z` deleted, `_check_of_type_of_z`'s call `packing.
  _check_against_z` (two lines); the six texts and two doctest imports (§2.2 (a)); `affine_jet` (header, sentence, `m = 0`
  return, numpydoc type lines B8, mixed forms and modes (e), (f), `Raises`); `probe_data_metric`'s header (c).
- `backend/fitting.py`: imports `packing`; `_stack_of_frame` deleted, its call `sampling_variables.frame_stack_shape`;
  `_check_data_space`'s call and docstring, `_y_metric_y_terms`' role and header comment (§2.3).
- `backend/sampling_variables.py`: `frame_stack_shape` after `frame_shape`, in `__all__` (§2.5).
- `backend/uniform_fitting.py`: two roles (§2.7).

All of §2's edits by `k2/records/step3_edits.py`: the fenced texts read from `k2/prose_edits.md`, each replacement asserted
once. **One layout departure:** prose §2.7's role in `uniform_fitting.py:7` made the line 147 columns; split at the
change ("... packs" / "the loop-invariant sample and data"), the next lines unchanged.

**The public surface** (`k2/surface.py`, a copy of reviewer 10's tool with `packing` and `common`;
`k2/records/surface_6229d101_vs_k2.txt`): exactly `packing`'s thirteen names, `frame_stack_shape`, `RaggedOrPacked`;
`ut3_operations.pack_vectors` / `unpack_vectors` re-homed to `packing` with their parameters renamed (`vectors`;
`packed`, `mode_sizes`) and their new first docstring lines; the annotations of `affine_jet` (also through
`t3toolbox` and `t3toolbox.fitting`), `probe_data_metric`, `xcat`, `xappend`, `xprepend`; `xcat`'s first docstring line.

## 2. The tests

- `tests/test_packing.py` (new): `TestFormOf`; `TestNeitherForm` (B1: an object of neither form to all 13 places that
  take a per-mode object, the message the function's own); `TestPackVectors` / `TestUnpackVectors` / `TestPackIndex`
  against index loops and `np.stack` (padding `+0`, a new array, views on numpy, jax and `jit`, every refusal row);
  `TestCheckVectors` and `TestCheckIndex` (the old `TestCheckers` tables, words `vectors[i]`, the two rows that become
  `TypeError`s, `index.tolist()` now passing, no mode); `TestCheckData` (the old `check_data` tables, R2-1's library
  `z` at `W = ()`, F2's bad samples, the stated limit against the engine's held `c`); `TestCheckFullWeight` (the deleted
  `check_weight`'s 19 rows re-ruled, the good weights); `TestTheRuleAgreesWithTheEngine` (the rule written out as an
  11-row table of named changes with the verdict for `y` and for the full weight, run over reviewer 10's six settings x
  `C`; 172 cases, the count pinned, each against the checkers and the engine on a ragged frame); `TestFrameStackShape`
  (the four forms, `C` of `()`, `(2,)`, `(2, 3)`, against the tensor's `stack_shape`); `TestRaggedOrPacked`;
  `TestTheModule` (examples, `__module__`, the re-exports identical, the imports, no backend module naming a checker).
- The three planned edits: `test_import_graph` (`jets`' pin gains `packing`, a pin of `packing`'s two imports, the
  docstring's bullet); `test_sampling_definitions::TestInputJets` `:2175` (a tuple whose members are `ww`'s, each
  `assertIs`) and `:2201` (a `TypeError`, plus the other side's row).
- `test_jets.py::TestCheckers::test_no_backend_module_calls_a_checker`: the eight names; `packing.py` among the defining
  modules. `test_dispatch.py::TestDispatch::test_packing_runs_under_jit` (new). `test_jax_absent.py`: the jets script
  imports `packing` and runs the packers, the unpackers, `form_of` and four checkers on numpy.

## 3. The evidence

Logs and records in `k2/` and `k2/records/`. Environment: Python 3.11, numpy 2.4.6, jax 0.10.2 (`t3toolbox`); the floor
`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30.

| check | command | result |
|---|---|---|
| **the re-export alone, then the targeted run** (29 test files: the 12 of `k2/sites_6229d101.md` §A and the files through the engine's uniform packing, the oracle, the batch, the optimizers; the tree then had `packing.py` and the re-export only) | `pytest -n 2` on the 29 files | **895 passed, 3 skipped, 17,775 subtests, nothing red** (`k2/records/targeted_after_reexport.log.gz`) |
| targeted run after the whole build (the touched and new test files) | `pytest -n 2` on 10 files and the new dispatch test | 160 passed, 2,382 subtests |
| **the suite**, `-v` at `-n 2`, detached | `pytest tests/ -v -n 2 -p no:cacheprovider` | **1,939 passed, 5 skipped, 1 xfailed, 91,159 subtests, 0 failed** (34:02; `k2/k2_suite_v.log.gz`) |
| the tally against K1's last suite | `python3 k1/tally.py <part5 log> <k2 log> --part=k2` | `k2/tally_part5_vs_k2.txt`: 1,904 nodes → 1,945; **43 differ: the 40 nodes of `test_packing.py` and `test_dispatch::test_packing_runs_under_jit` (new), and `test_import_graph::test_no_backend_module_imports_safety` and `test_jets::TestCheckers::test_no_backend_module_calls_a_checker`, one subtest more each (one more backend module, `packing.py`)**. The three planned edits pass with their counts unchanged. `k1-wip`'s code is identical to `6229d101` (`git diff` empty) |
| the gate's other steps | `run_gate.sh -n 2 doctest-modules doctest-quickstart doctest-pages examples sphinx` | modules 337 passed; quickstart PASS; 47 pages one by one, 0 failed; 14 examples, 0 failed; **Sphinx `-W`: 0 warning/error lines** (`k2/records/gate_results.tsv`; lowest MemAvailable 9.2 GB) |
| the roles naming a moved function, relative ones included | `grep -rnoE ':py:[a-z]+:\`[~!]?[A-Za-z0-9_.]*(un)?pack_vectors\`'` + a plain grep (`k2/records/grep_roles.txt`) | 12 roles: 7 absolute, each `~t3toolbox.backend.packing.<name>`; 5 relative, all inside `packing.py`; none names `ut3_operations`. **In the built HTML every one links to `packing`'s page** (13 renderings: `jets`' module page and three function pages, `packing`'s module page x4 and `unpack_vectors`, `uniform_fitting`'s module page and `pack_batch`, `ut3_operations.pack_if_ragged`). `RaggedOrPacked` renders under "Attributes" with its docstring (no "Type :"); `affine_jet`'s signature shows `ww: RaggedOrPacked` |
| the moved core, "verbatim" | `python3 k2/core_compare.py` | body identical (36 lines); the header differs exactly in `value`'s annotation |
| **the message witness** (mine, written without reading the second reviewer's) | `k2/message_witness.py record` on `6229d101` and on the build, then `compare` | **761 records (527 refusals, 234 accepted), 0 differ**: `jets.check_data`, the batch's `check`, the oracle's sums on a ragged and a uniform frame, over reviewer 10's cases (`k2/records/message_witness_6229d101_vs_k2.txt`) |
| the three rule tables | `r10_rule_table.py`; `k2/rule_table_packing.py`; `k2/reviewer_tools/k2_rule_table.py --full-checker 'check_{kind}_full_weight'` | 1,308 / 172 / 376, all PASS |
| my attack script | `k2/builder_attack.py` | 211 of 211 as expected |
| the public surface | `k2/surface.py` on `6229d101` and the build, `--diff` | exactly the new names and the re-homing (§1; `k2/records/surface_6229d101_vs_k2.txt`) |
| the import graph | `k2/reviewer_tools/k2_import_graph.py` | `packing` imports `{common, contractions}`, takes only `_read_order`; importers `fitting`, `jets`, `ut3_operations`; acyclic; 30 edges from non-uniform to uniform modules, the reviewer's baseline count (`k2/records/import_graph_k2.txt`) |
| the floor | `tttt`: `pytest` on `test_packing`, `test_import_graph`, `test_jets`, `TestInputJets`, `test_jax_absent`, the new dispatch test; doctests of `common`, `packing`, `jets` | 96 passed; 32 doctests passed (`k2/records/floor_tttt.txt`) |
| **the mutations** (§6.3, plus the member test dropped and numbers refused) | `python3 k2/mutations.py SCRATCH` | **32 of 32 caught**, each by a named test class (`k2/records/mutations.txt`). One survived the first pass, "`_check_data` reads the count off `y`": the core's own count check refused it too, with its own words, which the row's regex also matched; the row now matches `_check_data`'s words ("(the sample's); got 2"), and it is caught. That edit of `test_packing.py` came after the suite run; the file was rerun on both environments (40 passed) |
| the kept-text check | `python3 k1/kept_text_check.py 6229d101` | every changed statement is one of §1's (`k2/records/kept_text_6229d101_vs_k2.txt`); the rest unchanged byte for byte |
| the `typ.Any`s | `python3 k1/any_table.py --base 6229d101` and an `ast` listing of `packing.py` | §5 (`k2/records/any_table_k2.txt`) |
| module doctests of the seven modules | `pytest --doctest-modules` | 45 passed |

## 4. Departures, and the choices left to me

- **`uniform_fitting.py:7`** split at the change (§1): prose §2.7's role made the line 147 columns.
- **B9:** the re-export's import line among `ut3_operations`' imports, not at the old definitions' place.
- **`TestTheRuleAgreesWithTheEngine`** is "written out" as an 11-row table of named changes of `z`'s shape, each with
  its verdict for `y` and for the full weight and when it applies (always, with `C`, with jets, probe), run over
  reviewer 10's six settings x `C` (172 cases, the count pinned): the verdicts are written in the test, the shapes are
  derived, and no dev tool is imported.
- **`k1/tally.py`** gains a `'k2': {}` entry (K2 renames no test), so that `--part=k2` reads as what it is.
- **The kept-text check** (`k1/kept_text_check.py`) keys every bare string statement as `<docstring>`; in `common.py`
  that row is `RaggedOrPacked`'s docstring literal, not the module docstring (unchanged: `git diff`).
- **The nit on `np.bool_`** (the orchestrator's ruling): `_is_member` admits `np.bool_` beside Python's `bool` (a
  `numbers.Number`); the annotation `typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]` states the intended
  types and does not name it.

## 5. The `typ.Any`s (for the maintainer's audit)

**Removed by K2 (4):** `probe_data_metric`'s three (`r`, `full_weight`, the return: `RaggedOrPacked`); the moved core's
`value` (its exact type, the maintainer's ruling). `jets.py` goes from 22 to 18 occurrences of `typ.Any`; the headers
K2 changed in the tracked modules carry none (`k1/any_table.py --base 6229d101`: 0; `k2/records/any_table_k2.txt`).

**Left, all in `backend/packing.py`'s private helpers (8), each because it reads any object and is what refuses a wrong
one:** `_form.value`, `_given.value`, `_is_member.value`, `_read_int.n`, `_require_index_members.index` (its members),
`_require_input_jets.vectors`, `_require_ragged_sample.sample`, `_check_data.sample`.

**Not touched (the slices that next rewrite them):** the batch's fields (K3, K4), the engine's and the steps' signatures
(K5); the union written out there, per the maintainer's ruling.

## 6. What K2 leaves to the later slices, by name

- **K3:** `jets.check_sample`, `check_data`, `_check_of_type_of_z` and `jets._require_input_jets` deleted (the
  frontend's ~30 calls and the batch's `check` onto `packing`'s checkers, D1's exception rule carried there); the moved
  core's acceptance of a mode-leading probe array ends (the batch's `check` and the oracle still reach it); whether
  `vectors[i]` in a message suits a user who called `x.probe(ww)` (the orchestrator's note); `pack_batch`'s
  `pack_index` branch.
- **K4:** `PackedVectors.pack` / `unpack` call `pack_vectors` / `unpack_vectors`; the uniform frontend's `entries` takes
  `pack_index`.
- **K5:** the re-exports of `pack_vectors` / `unpack_vectors` leave `ut3_operations` with `is_packed` and
  `pack_if_ragged`; their callers repointed (`ut3_sampling.py:79`, `:190`; `utv_sampling.py:53`; the translation
  `t3toolbox/optimizers.py:222`, `:243` unless P17 is first; the test files' calls); the engine's `_check_y` /
  `_check_full_weight` replaced by the core; the block weight's two statements (`jets._read_block_weight`, the engine's
  `_check_block_weight`) made one; the engine's own reading of `C` (`sampling_variables.py:1075`) by
  `frame_stack_shape`; `ut3_sampling.Vectors` deleted; the engine's and the steps' signatures take their exact types.
- **No new code or text names the old path** `ut3_operations.pack_vectors` / `unpack_vectors` from K2 on.
- Recorded by the orchestrator, not K2's: a backend user holding a uniform frame has no function for its padded `N`.

## 7. For P19's upgrade note (the changed public names of 2026.5.0)

`ut3_operations.pack_vectors` and `ut3_operations.unpack_vectors` were public in 2026.5.0. Through the re-export they
are now `packing`'s functions: parameters renamed (`unpacked_vectors` → `vectors`; `packed_vectors` → `packed`,
`unpacking_shape` → `mode_sizes`; no keyword caller in the tree, `T3Polynomial` or the research repo, per the
reviewer); stricter refusals (an empty sequence, a member that is neither an array nor a number, `N` below a width or
not an integer, a size list of another length, a size outside `[0, N]`, no mode); K5 deletes the two names from
`ut3_operations`. `common.xcat` was in 2026.5.0 too, and its own signature there said it returns a tuple; with an
empty side it returned the other side as given (a list for a list), so returning a tuple now is a fix, not a change of
documented behaviour (the build review's finding 2); its annotations are `RaggedOrPacked`. `affine_jet` and
`probe_data_metric` are not in 2026.5.0 (`jets` is new on this branch), so need no line.

## 8. For the orchestrator

Nothing stopped the build: the re-export alone left every test file that reaches the packers green (§3). Nothing is
left running; scratch trees deleted.

## 9. After the review (`K2_REVIEW_r1.md`: SIGN OFF; the orchestrator's two edits)

**Finding 1** (the maintainer's ruling: a signature states the exact type). The four public checkers that accept a
number annotate it: `typ.Union[NDArray, numbers.Number]` for `check_apply_data`'s and `check_entries_data`'s `y` and
`check_apply_full_weight`'s and `check_entries_full_weight`'s `full_weight`. The longer type is its own blank-line group
in each header (`docs/contributor/signature_style.md`); the comments shortened to fit ("or a number"). The checkers
have no numpydoc `Parameters` section, so there is no type line beyond the header. **The probe checkers have no such
gap:** a number passes the member test there but always fails by shape (a mode of `y` or of a full weight, and an
input-jet member, have an edge), so every valid probe `y`, full weight and sample is a sequence of arrays, which their
annotations say; nothing was widened. (The entries index keeps `typ.Sequence[NDArray]` with its shape comment on ints
and lists, as signed off.)

**Finding 3.** `_check_data`'s `sample` comment now says what is true: "the input jets, or the index, as given: read as
its own checker reads it". The `except` branch's reuse of the parameter name `what` is **left as it is**: a local name
would change two lines (the assignment and the format), not one, as the ruling required; no message depends on it.

The diff (the same five edits made in `k2/packing_draft.py`, `k2/prose_edits.md` §1 and `k2/signatures_draft.txt`, which
again match the module's headers):

```diff
-        sample:       typ.Any,              # a good ragged sample: the input jets, or the index
+        sample:       typ.Any,              # the input jets, or the index, as given: read as its own checker reads it
-        y:            NDArray,                    # Y*: shape=F+W+C; each C axis C's size or 1
+        y:            typ.Union[NDArray, numbers.Number],   # Y*: shape=F+W+C or a number; each C axis C's size or 1
+
-        y:            NDArray,                    # Y*: shape=W+C; each C axis C's size or 1
+        y:            typ.Union[NDArray, numbers.Number],   # Y*: shape=W+C or a number; each C axis C's size or 1
+
-        full_weight:  NDArray,                    # shape=F+W+C; each W and C axis its size or 1
+        full_weight:  typ.Union[NDArray, numbers.Number],   # shape=F+W+C or a number; each W and C axis its size or 1
+
-        full_weight:  NDArray,                    # shape=W+C; each W and C axis its size or 1
+        full_weight:  typ.Union[NDArray, numbers.Number],   # shape=W+C or a number; each W and C axis its size or 1
+
```

**Runs after it:** `tests/test_packing.py` 40 passed (533 subtests) on the current environment and 40 on `tttt`;
`packing`'s doctests 14 passed on both; `k2/core_compare.py` unchanged (body identical, the header's one difference);
the message witness 761 records, 0 differ; the surface differs from the build's only in the four annotations
(`k2/records/surface_6229d101_vs_k2_after_review.txt`); Sphinx `-W` alone: PASS, 0 warning lines (14 min; the four signatures render `y: typ.Union[NDArray, numbers.Number]` and `full_weight: ...` as written). No suite run (annotations and
a comment, as ruled).
