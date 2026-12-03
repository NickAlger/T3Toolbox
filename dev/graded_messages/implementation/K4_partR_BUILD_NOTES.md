# K4 part R: build notes (the part R implementer, 2026-12-03)

Read on `k4-wip` at `HEAD` `59bb7b11` (the library and tests are part A's `b5be7453`), with part T's 15 steps applied on
a scratch copy (`scratchpad/k4_partR_build/tree`, = `remake.sh T_*`). Line numbers below are on that copy.

## 1. Can part R be built as written? Yes, with these readings

1. **§4.1's module PAIR** (`prose_edits.md:906`) does not match: part A gave the module docstring §2's sentence
   (`uniform_tucker_tensor_train.py:14-15`), not the PAIR's "before". Part R's PAIR takes part A's two lines as its
   "before" (from the tree) and §4.1's NEW paragraph as its "after".
2. **§3's two final texts** (the class paragraph "Every frontend entry ...", `prose_edits.md:683-686`, and
   `prepare_batch`'s docstring, `:817-827`) replace part A's interim texts (`fitting.py:183-188`, `:966-976`), whose
   "before" is taken from the tree (prose §3, "Part A's interim texts", `:179-204`).
3. **U7 has no helper in prose §1.** It is a private one-liner reader, `_require_no_edge(value, name, who)` beside
   `_require_packed` (one `TypeError`, §0's words), called for `c` in the six methods U7 lists. A private name.
4. **The four short references that render unlinked** (part A handover §8, minor 6): written with their full path and
   `~` in part R's texts (`:py:func:\`~t3toolbox.fitting.local_model\``, ...), and the two in `PackedVectors`' docstring
   by one PAIR. The rendered words do not change.
5. **O5 (the ragged refusal naming `.unpack()`) is not built**: it is in no part's list (note §7.1), its words live in
   the backend (`packing._given`), which K4 does not touch. Left as the note's open point.
6. **`_old_sample_ragged`'s docstring** is `proto_edit_r1.py`'s (prose §4.4 says so), its signature in house style;
   T2 (`proto_edit_r4.py`) is in its body.
7. **The pins of §5.1 item 9** take their 2026.5.0 numbers from `k4/released_fits_records_r1.txt`; the P-2 row (packed
   `ww`, ragged `pp`) is not in that record: I measure it on `git archive v2026.5.0` with `released_fits.py`'s setup.
8. `_require_packed` stays as part A built it (its integer-`order` fix is in, A5); part R makes every non-`PackedVectors`
   reach it, so `ux.probe(ragged, 2)` and a list order get rows.

Nothing else found that the texts do not give. Every `PAIR` of §4.3, §4.4, §4.8 and §6 occurs once on the copy; every
`DOC` target of §4.1, §4.2 exists; §4.3's import PAIR, §4.5, §4.6, §4.7 are part A's (applied).

## 2. The steps, in order (each leaves the tree importable; `k4/steps/stepR*.py`, applied after part T's)

| step | what | the 10 left nodes it turns red (to be confirmed by a run) |
|---|---|---|
| `R1` translation | `optimizers.py`: imports the frontend batch; `_old_sample_ragged` (T1, T2); `_old_fit(..., N)` builds the frontend batch; `_translate` packs at `x0.N` (the batch, the validation batch); `_old_draw(..., N)` packs each drawn batch; §4.4's `_old_fit` PAIR | none (on part A's `prepare_batch` a packed frontend batch is the final path) |
| `R2` entries | `fitting.py`: `prepare_batch` final (E1, E2; the ragged-on-uniform and backend paths and `_is_packed` removed; §3's docstring); the class paragraph; `LocalModel.batch`, `residual`, `jacobian`; §4.3's PAIRs; `optimizers.py`: `_setup`, `_frontend_draw`, `mc_sgd`, `newton_cg` texts (§4.4), adam's warning and docstring (§6); `backend/optimizers.py`'s adam sentence | `test_the_batch_is_checked_unless_packed_for_a_uniform_point`, `test_a_user_batch_without_a_draw`, `test_a_dtype_that_is_not_an_integer_one_is_refused` (its frontend subtest) |
| `R3` uniform methods | `uniform_tucker_tensor_train.py`, `uniform_manifold.py`: every `_accept_packed` + `_check_sample` call replaced by `_require_packed`, every `_as_index` + `_check_sample` by `_require_index_array`, U7 by `_require_no_edge`; probe-type results always wrapped; signatures (§1), docstrings (§4.1, §4.2), the module PAIR; `_accept_packed`, `_check_sample` deleted; `tucker_tensor_train._as_index` deleted | `test_a_malformed_sample_raises`, `test_entries_takes_no_order_and_converts_a_nested_list`, `test_the_methods_raise_on_scales_of_the_wrong_form`, the three `TestUniformSamplingMirror` tests, `test_the_frontend_takes_either_form` |
| `R4` pages | §5's passage in `docs/entries_apply_probe.md`; §4.8's two PAIRs; §6's three page PAIRs | none |
| `R_tests` | the 10 nodes and the adam test (below); `test_packed_frontend.py` gains §5.1 items 3, 5, 6, 8, 9 | turns them green |

How each left node is then converted or replaced (`R_tests`):

- `test_frontend_sampling::test_a_malformed_sample_raises`: the uniform rows become U1/U2/I1 rows (`TypeError`, §0's
  words) for the ragged and bare forms, plus the malformation given in the uniform layer's own form reaching the
  engine (`assertRaisesRegex(ValueError, 'sampling_variables')`, the M3 rule); the ragged rows stay.
- `::test_entries_takes_no_order_and_converts_a_nested_list`: the uniform pairs become I1 rows for the list; the ragged
  pairs stay (the name stays: it still tests that a nested list is converted, on the ragged layer).
- `test_data_preparation::test_the_methods_raise_on_scales_of_the_wrong_form`: the uniform rows become U1 (ragged
  scales), U2, U4, U5, U6; the ragged rows stay.
- `backend/test_uniform_fitting::TestUniformSamplingMirror`'s three: rewritten to the new law (a `PackedVectors` in, a
  `PackedVectors` of the tensor's sizes out, agreeing unpacked with the ragged layer); the old forms are U1/U2 rows.
  The derivative test's packed half through `_derivative_data` passes one bare array on: it becomes a U2 row.
- `test_ragged_sequences::test_the_frontend_takes_either_form`: the tuple and list rows become I1 rows; the array row
  stays; `()` and a 0-d array: their words measured (I3 or the engine's) and asserted.
- `::test_a_dtype_that_is_not_an_integer_one_is_refused`: the frontend subtest becomes a packed frontend batch refused
  at entry in `unpack_index`'s words (label changed); the backend subtests stay.
- `test_optimizers_frontend::test_the_batch_is_checked_unless_packed_for_a_uniform_point`: **replaced** by the new
  contract (a ragged batch on a ragged point and a packed one on a uniform point checked before any work; `check=False`
  skips; the backend batch E1, a ragged batch on a uniform point E2); renamed `test_the_batch_is_checked_where_it_enters`.
- `::test_a_user_batch_without_a_draw`: `_NoDrawBatch` a type of its own (a frozen dataclass with `kind`, `order`,
  `sample`, `y`, no `take`), not a subclass of either batch.
- adam: `assertWarnsRegex(RuntimeWarning, 'ill-advised and unsupported')` (prose §6) and its comment.

## 3. Decisions of mine (and what the build changed against the texts)

- R-D1: `_require_no_edge` (item 3). R-D2: the full-path references (item 4). R-D3: O5 left (item 5).
- R-D4: `test_the_batch_is_checked_unless_packed_for_a_uniform_point` is replaced (its subject is the paths part R
  removes), not converted.
- R-D5: the page passage's four lines over 120 columns re-wrapped by decision 126's rule (a paragraph line wrapped,
  two exception lines cut to `...` after the form they name, the bool example continued on a `...` line); the index's
  signature comment and `probe_corewise_tangent`'s return comment wrapped. `prepare_batch`'s return line kept as part
  A built it (prose §1's would pass 120 columns).
- R-D6: `_frontend_draw` and `newton_cg`'s validation batch read the batch's type and form before its kind and order
  (note §3.7, D9: "the type first, then the kind"; part A's tree read the kind first). Found by a new row.
- R-D7: `LocalModel.residual`/`jacobian` wrap the engine's output only (note §3.8); a selection of the padding I first
  added was dead code (the engine's output has zero padding; the mutant survived) and is gone.
- R-D8: note §5.1 item 9's rows are a class of their own in `test_packed_frontend.py`
  (`TestTheReleasedFormOnAUniformStart`), not rows of `test_optimizers_frontend.TestTheTranslation` (one file, D11).
- R-D9: the replaced or renamed nodes: `TestUniformSamplingMirror`'s three -> `TestUniformSamplingTakesPackedVectors`'s
  three; `test_the_frontend_takes_either_form` -> `test_the_frontend_takes_one_array`;
  `test_the_batch_is_checked_unless_packed_for_a_uniform_point` -> `test_the_batch_is_checked_where_it_enters`.
- A behaviour that changes beside the design's rows: `ux.entries(np.array(3))` (a 0-d index) was the ragged checker's
  `TypeError`, now the engine's `ValueError` (a wrong shape, decision 85(c)); not a released call that worked.
- The `typ.Any` part R writes: `_old_sample_ragged`'s `sample` and return (the old call form's sample, any released
  form; the translation goes in P17).

## 4. The closer's reading (part R's closer, 2026-12-03)

Read as part R's first reader: `diff -ru` of part T's tree (`remake.sh T_*` from `b5be7453`) against the full chain,
with prose §0 beside it. Scratch `scratchpad/k4_partR_close/` (`T`, `tree`; `partR.diff`, `partR_lib.diff`;
`scan_after.py TREE`: every `DOC`/`PAIR` NEW text of the prose against a built tree, whitespace-normalized).

**The chain re-proven on part T's final scripts.** `T_*` from `b5be7453` gives `t3toolbox/` and `tests/` identical to
the working tree (`diff -r`; the only extra on the working tree is an ignored `t3toolbox/backend/.claude/`); the chain
through `R_new_tests` is identical to the builder's `tree2` (`stepT_frontend_sampling.py`'s revision of 04:39 is the one
`stepR_tests.py` converts: confirmed by the steps' assertions and the identity).

**Against the table (prose §0).** Every U row at every parameter it lists (12 `ww`, 3 probe `c`, `scales`), U7 at its
six `c`, I1 to I3 at the six index methods, E1 to E5 in `prepare_batch` (E1, then a user's type, then E5, E2, E3, E4,
then `check`), T1 and T2 in the translation: words and exceptions as the table's. Removals complete: no
`_accept_packed`, `_check_sample`, `_as_index`, `_is_packed` left in `t3toolbox/`, `tests/`, `docs/`, `examples/` (grep);
no import left unused by them. Every NEW text of §4 and §6 is in the tree (`scan_after.py`: 49 blocks, every DOC equal,
every PAIR's new text present); §3's `prepare_batch` docstring verbatim; §3's class paragraph with R-D2's full paths.
§3.12's released rows: `k4/released_fits.py` on the chain equals the base's record but the `N + 2` row (now T1's words).

**Slips, fixed in the scripts:**
- C1. `stepR3.py` left one blank line between `_require_no_edge` and `class UT3Masks` (two elsewhere): two now.
- C2. The prose did not say where the build re-wrapped its texts (R-D5): §1 and §5 now say so; §0's U3 says that the
  built words carry `, order=<order>` as U1 does (part A's code since A5; the table's row omitted it).

**More than a slip (for the orchestrator):**
- C3. **Part R's translation crashed on a `PackedVectors` in the old call form** (found building O5): on a uniform
  start `_old_sample_ragged` read any non-sequence as a packed array, so a `PackedVectors` sample met `IndexError: tuple
  index out of range` (`np.shape` of it is `()`); on a ragged start T2 said "got one array (packed)" of a
  `PackedVectors` or a dict; the old probe data given as a `PackedVectors` met `unpack_vectors`' words, a function the
  user never called. Fixed in `stepR5.py` (rows T2's ending, T3, T4 of prose §0): refused, not accepted (D15: the old
  form is kept, not widened).
- C4. **O5 touches the engine**, beyond the note's "`packing._given`": the ragged `c` of a corewise transpose or
  Hessian (F9) is read only by the engine (held `Jp`, `r`), where `_read_setting` subscripted it before any check. The
  container of a held per-mode variable is now read on entry on a ragged frame, beside `y` and the full weight (the
  engine's own rule, "the ragged layout takes sequences only, refused on entry"), with the words `_check_form` gave a
  bare array, unchanged for it; `_check_form`'s per-mode branch, now unreachable, removed. A dict there is now that
  `TypeError` (before `KeyError: 0` or a `ValueError`).
- C5. **Not built, beside O5 (no edge, no `.unpack()`):** the ragged apply and entries `c` given a `PackedVectors`:
  `x.apply_corewise_transpose(ww, pv)` is the engine's `ValueError: the held Jp has shape (); expected (7,)` (W = (7,)),
  `apply_ambient_transpose(ww, pv)` numpy's `cannot reshape array of size 1 ...` (the ragged twin of U7); the old call
  form's entries index as a `PackedVectors`: `'PackedVectors' object is not iterable`; the backend batch's `_W` and
  `jets`' two probe-data refusals given a `PackedVectors` (raw-backend paths; their words do not name `.unpack()`).
  Recommend K5 or K6 (the backend's refusals), or one more row now if the orchestrator prefers.

**O5, built (R-D10, the closer):** `stepR5.py`; prose §0 "The ragged layer given a PackedVectors (O5)" (rows O5a to
O5d, the order of the checks) and the translation's T2 to T4; the words B11's for the same case ("got a PackedVectors
(its .unpack() is the ragged form)"), in place of the note's draft "...: its .unpack() is the ragged form" (one phrase
for one case). The backend names the class by its type's name (`packing._ragged_refusal_end`), never importing the
frontend. Every bare-array, dict, generator and `None` refusal keeps its words: K3's exact-word tests pass unchanged.
Tests: `test_packed_frontend.py::TestARaggedMethodGivenAPackedVectors` (3 tests, 40 subtests: every row with a
`PackedVectors`, with one bare array and a dict, the old call form); mutants: 5 rows added to `k4/mutants_R.py`.

## 5. Job 2 (the closer): R6 and R7

- **R6** (`k4/steps/stepR6.py`, `new_tests/partR_review5.py.txt`): the fifth reviewer's Q1 to Q5, before the final
  suite (Q1: the old form's batch checked before it is packed; Q2: the Hessians read `c` before the directions; Q3:
  two signature columns; Q4: the contract page's vector I/O opening; rows for Q1, Q2, Q5). Prose §0 records the orders.
- **R7** (`k4/steps/stepR7.py`): reading the gate's Sphinx build, three references K4 wrote render unlinked (no
  warning: no `nitpicky`): `:py:class:`PackedVectors`` on the uniform methods' pages (17 places; written
  `:py:class:`~.PackedVectors``, a suffix search: one class has the name), `LeastSquaresBatch.unpack`'s
  `:py:meth:`pack`` (shown on the class's page) and `LocalModel.batch`'s `:py:class:`LeastSquaresBatch`` (shown on
  `LocalModel`'s page), with their full paths. The rendered words do not change (R-D2's rule); four paragraphs
  re-filled where a line passed 120 columns, one Raises line wrapped by hand. Docstrings only. The references on these
  pages that render unlinked and that K4 did not write (about 80 names, e.g. `LeastSquaresOracle` and the re-exported
  helpers on `fitting`'s module page, `T3Frame.*` on `T3Tangent`'s) are left, for P19 or a docs pass.
