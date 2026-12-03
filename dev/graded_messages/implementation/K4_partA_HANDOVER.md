# K4 part A: handover (the closer; the steps by the part A builder before)

2026-12-03, on `k4-wip` (`HEAD` `40dfb5df`; the library and tests there are K3's `13439805`, checked: `git diff
13439805 HEAD --stat -- t3toolbox tests` is empty). Part A is in the working tree, uncommitted: **9 files changed under
`t3toolbox/` and `tests/` (918 lines added, 59 removed), and one new file, `tests/test_packed_frontend.py`.** Built by the signed-off texts:
`K4_DESIGN_NOTE.md` revision 4 (§7.1's part A), `k4/prose_edits.md` (revision 4, with the closer's changes below),
`K4_partA_BUILD_NOTES.md`; rulings `K_ARC_DECISIONS.md` 117 to 126. Scratch: `scratchpad/k4_partA_close/`.

**How part A is made, and how to make it again.** Every change is a script in `k4/steps/`, each taking a tree's root
and asserting each replacement exactly once, the texts read from `k4/prose_edits.md`; a script writes nothing unless
every assertion passed and every new line is within 120 columns. From `HEAD`:

    cd dev/graded_messages/implementation/k4/steps
    ./remake.sh A1 A2 A3 A3_tests A4 A5       # git archive HEAD -> scratchpad/k4_partA_build/tree (TREE=DIR overrides)

On the working tree they were run in that order with the repository's root (`python3 -B stepN.py ROOT`).
`TREE=<dir> ./remake.sh A1 A2 A3 A3_tests A4 A5` (A5 since the review, §8) then gives `t3toolbox/` and `tests/` identical to the working tree
(`diff -r`, untracked output aside).

## 1. What was built, step by step (against the note and the prose)

- **A1, the backend batch** (`backend/fitting.py`): `_read_kind_and_order(kind, order, who)`, the constructor's checks
  of the kind and the order moved into one private reader shared with the frontend batch (note D7), the words with the
  class name a parameter (the backend's words unchanged); a structural `__repr__`
  (`t3toolbox.backend.fitting.LeastSquaresBatch(kind='apply', order=(), ragged)`; D8, prose §3); §4.5's sentence of
  the class docstring.
- **A2, `PackedVectors`** (`uniform_tucker_tensor_train.py`): the class whole (prose §1, §2, §4.7: `validate`, `d`,
  `N`, `__repr__`, `pack`, `unpack`, `allclose` a 0-d boolean, traceable, `corewise_equal` a Python `bool`), its pytree
  (mode sizes static aux), `__all__`, the module sentence; the private `_given_where_packed`, `_real_slots`,
  `_require_packed` (the final refuser, U1 to U5), and the **interim `_accept_packed`** (a `PackedVectors` checked by
  `_require_packed` and unwrapped; anything else returned as given, for today's `_check_sample`). The 9 sampling
  methods of `UniformTuckerTensorTrain` that take `ww`/`c` and `unscale_coordinates` (U6), and `UT3Tangent`'s `probe`,
  `apply`, `probe_transpose`, `apply_transpose`, accept a `PackedVectors` beside today's forms; `probe` and
  `probe_corewise_tangent` (and the tangent's `probe`) return a `PackedVectors` exactly when `ww` was one. Each gains
  one interim sentence, by kind of method (prose §4's preamble). The entries methods are untouched. `t3toolbox`
  exports `PackedVectors`.
- **A3, the frontend batch** (`fitting.py`): `t3toolbox.fitting.LeastSquaresBatch` (prose §1, §3; rows B0 to B13),
  `pack`, `unpack`, `take`, `data_metric`, `check`, `data`, `n_measurements`, `__repr__`, its pytree; the import line
  of §4.3 (the module now defines its own batch) and §4.6's top-level PAIR. `prepare_batch(batch, x, who, what='the
  batch', check=True)` takes the frontend batch (E3, E4 on a uniform point, then the whole check; E5 on a ragged point;
  a ragged frontend batch handed over as `.data`, and packed for a uniform point) beside the backend batch, as today
  (build notes §1.5). The optimizers pass `who` (`_setup`, `_frontend_draw`, `newton_cg`'s validation batch);
  `_frontend_draw` calls `prepare_batch` on both layers. Interim texts: the class docstring's paragraph on the entries
  and `prepare_batch`'s docstring (prose §3, "Part A's interim texts").
- **A3_tests**: the 6 nodes A3 turned red (7 edit sites, one in a helper; §8), converted (their subjects kept; `stepA3_tests.py`'s docstring names each).
- **A4**: `tests/test_packed_frontend.py`, 24 tests (note §5.1 items 1, 2, 4, 7; §2 below; the 24th is the closer's, §6).
- **A5**: the fixes after the build review (§8).
- **The closer, first in the scripts and the records, then on the tree** (decision 126 and the reviewer's N-1 to N-3):
  - **Finding 1 of the builder (decision 126): the prose's blocks are what is built.** The build had re-wrapped
    lines that passed 120 columns once indented, and cut two doctest exception lines to `...`; now the prose says so
    and the scripts paste its blocks as written (`fit_long` and `rewrap_for` no longer called). Changed in
    `k4/prose_edits.md`: §2's class docstring (its exception line cut, under `IGNORE_EXCEPTION_DETAIL`); §2's
    `allclose` / `corewise_equal` fence, a stale revision-3 text the build never used, replaced by a pointer to §4.7
    (so `stepA2.py` reads the registration as §2's fence 4); §3's class docstring (two paragraphs re-wrapped, the
    exception line cut), `pack` (re-wrapped), `unpack` (one doctest comment moved left), `prepare_batch` (part R's
    text, re-wrapped); §4.7's two DOC blocks (re-wrapped for their indent). The words are unchanged (the edit script
    is `scratchpad/k4_partA_close/prose_to_built.py`; the tree made by the scripts before and after it is identical,
    `diff -r`). Every part-A block of the prose is found verbatim in the tree, but the two that are part R's (§3's
    final paragraph on the entries and §3's `prepare_batch` docstring), whose interim texts are found in their place.
  - **Finding 2 (decision 126):** the note's §2.2 row and §5.2's EXPECT line on `test_a_user_batch_without_a_draw`
    corrected (the test makes "a user's own type" by subclassing the batch's *name*; with the frontend name the stub
    is a frontend batch, handed over as `.data`, and never reaches the backend's "has no take"). Part A's stub
    subclasses the backend class, as before; part R must make it a type of its own (§5).
  - **Finding 3 (decision 126), accepted as it is:** `prepare_batch` and the private `_setup` take a required `who`
    in part A already, the final signatures. `prepare_batch` did not exist in 2026.5.0 (nor is it public), so no
    released signature changes; three test calls pass it (`stepA3_tests.py`). The surface diff (§3) shows no public
    signature but the new names.
  - **The reviewer's N-1:** the frontend batch's class docstring said every entry "refuses the backend's" batch, false
    of part A's tree. Prose §3 gains "Part A's interim texts": the class docstring's paragraph on the entries as part
    A's tree behaves (a ragged point a ragged batch; a uniform point a packed batch of its mode sizes and `N`; a packed
    batch on a ragged point refused; a ragged batch on a uniform point packed there; a backend batch taken as before),
    and the interim `prepare_batch` docstring, moved from the script into the prose. `stepA3.py` reads them as §3's
    fences 7 and 8 and puts the paragraph in place of the final one; part R puts the final texts back.
  - **N-2:** `K4_partA_BUILD_NOTES.md` brought to revision 4 (§1.8: `allclose` returns a 0-d boolean, traceable).
  - **N-3:** `_require_packed`'s and `_accept_packed`'s `value`, whose long type put its comment at column 76, is its
    own blank-line group (`docs/contributor/signature_style.md`), in prose §1 and in `stepA2.py`.
  - **The floor finding and its fix** (`_rebuilt`, both unflattens; one new test): §6.
  - **Mine:** the `allclose` test checks junk in both operands' padding (a mutant survived without it; §3). The private `_unwrapped` had no annotation (`def _unwrapped(value):`); it is now annotated with its exact
    types and shape comments (`stepA3.py`). `remake.sh` takes `TREE=DIR`.

## 2. The tests
**New: `tests/test_packed_frontend.py`** (the builder's 23 tests and the closer's one, §6; 225 subtests, about 4 s). Every oracle is
independent of what it tests: hand-padded arrays (`np.zeros` and slice assignment), the ragged layer on the unpacked
operands, `np.einsum` on a dense tensor, the norm test and the metric written out. Packed operands carry finite junk
(`1e3`) in their padding (K5 adds `inf`/`nan`).
- `TestPackedVectors` (10, with §6's): `pack` against hand padding at `N` 6 and 9, jets of sizes differing by mode (the zero
  coefficient written out), the sizes normalized to `int` and kept by `dc.replace`, `==`/`hash` refused and `repr`,
  the refusal table P1 to P9 and K1 to K5 (17 rows, type and words), every `pack_vectors` refusal in the method's
  words, `allclose` against the written-out norm test with junk in one operand's padding (0-d), `corewise_equal`,
  pickle, and under jax: one compilation key for the same sizes and another for other sizes, `allclose` under `jit`,
  `eval_shape` of `ux.probe`, the whole-object `vmap` and the per-leaf `in_axes` refused.
- `TestEveryUniformMethod` (4): the 9 methods of `UniformTuckerTensorTrain` given junk-padded `PackedVectors`
  against the ragged layer, orders `()` and `(1,)` (jets of differing sizes), `W` of 0, 1, 2 axes, `C` `()` and
  `(2,)`, `N` the largest mode and 8 (144 subtests; probe also against `np.einsum` on the dense tensor; probe-type
  outputs with zero padding and the tensor's mode sizes); `unscale_coordinates` at `N` 6 and 8; `UT3Tangent`'s four
  against `T3Tangent` on dense tangents; the rows U4, U5, U4 on a tangent, U5 on a frame, U6.
- `TestTheFrontendBatch` (9): `pack` against hand packing at `N=None` and 9 and `unpack` round trips (junk in the
  padding comes back as zeros after a second `pack`); jets of differing sizes; a probe batch of `y` only and of a full
  weight only (S1); the entries index; `take`, `n_measurements`, `data_metric` written out with junk (its padding
  exactly zero) and equal to the ragged batch's; `check` one verdict for a batch and its packed form (three cases) and
  B12; the refusal table B0 to B13 but B12 (16 rows); E3, E4, E5 through `local_model`, and a packed fit's objective
  equal to the ragged one's; `repr` and `.data`; the pytree (one compilation key, `unpack` under `jit`, `eval_shape`
  of a uniform `local_model`).
- `TestTheCustomLossWalk` (1): the walk of the plan's §4.3 on a uniform tensor, against the ragged transpose.

**Converted: 6 nodes** (`stepA3_tests.py`; the builder's notes say 7, but the edits fall in six test functions and
one helper, each a single node in the log; every one keeps its outcome and its subtest count, by the tally):
`test_least_squares_oracle::TestTheOracle::test_reachable_from_the_frontend` (EXPECT: each tier has its class, the
frontend's `.data` is the backend's); `test_optimizers_frontend::TestFrontendHeadsAndKeywords`'s
`test_x0_minimal_on_manifold_only` and `test_gradient_matches_frontend_local_model` (`_setup` given `who`); `TestReview4aChecks::test_the_batch_is_checked_unless_packed_for_a_uniform_point`
(EXPECT, by flow: its hand-built batches are backend batches, what the name was; `pack_batch` takes `.data`; `who`
passed at two `prepare_batch` calls); `TestFrontendOnlyAndUserOracles::test_a_user_batch_without_a_draw` (the stub's
base the backend class); `test_aligned_padded_frame_frontend::...::test_newton_cg_padded_from` (the backend calls take
`batch.data`).

## 3. The evidence
Environment: Python 3.11, numpy 2.4, jax 0.10.2 (`t3toolbox`); floor `tttt`: Python 3.9, numpy 1.22.4, jax 0.4.30.
Records in `k4/partA/records/`; tools in `k4/partA/`; logs in `scratchpad/k4_partA_close/`.

| check | command | result |
|---|---|---|
| the base | `git diff 13439805 HEAD --stat -- t3toolbox tests` | empty: `HEAD`'s library and tests are K3's, so K3's last suite log (`k3/partA_after_review_suite_v.log.gz`) is this branch's base |
| the touched modules import, their doctests | `pytest --doctest-modules` on the six touched modules | 38 passed |
| **the first suite run** (the scripts before N-1 to N-3 and `_unwrapped`) | `pytest tests/ -v -n 2 -p no:cacheprovider` | 1,969 passed, 5 skipped, 1 xfailed, 92,028 subtests, 0 failed (32:10) |
| the second run (after N-1 to N-3, `_unwrapped`) | the same | 1,969 passed, 92,028 subtests, 0 failed (32:35); against the first run, 0 nodes differ |
| **the suite after the last library change** (§6's fix and test) | the same | **1,970 passed, 5 skipped, 1 xfailed, 92,034 subtests, 0 failed** (32:08; `k4/partA/partA_final_suite_v.log.gz`); against the second run, the one new node (6 subtests) |
| the tally against the base | `python3 k1/tally.py <base log> <part A log>` (`k4/partA/records/tally_base_vs_partA.txt`) | 1,952 nodes -> 1,976. **The only nodes that differ are the 24 new ones** (225 subtests: 91,809 + 225 = 92,034). Every node of the base is present, green, with its subtest count, the 6 converted nodes included. No red node, so nothing outside §7.1 |
| the gate's other steps | `run_gate.sh --detach -n 2 -l <dir> doctest-modules doctest-quickstart doctest-pages examples sphinx` | modules 342 passed; quickstart PASS; 47 pages one by one, 0 failed; 14 examples, 0 failed; **Sphinx `-W`: 0 warning/error lines**; lowest MemAvailable 10.3 GB. **After §6's fix** (a library file changed; no rendered text did, `_rebuilt` is private and the registration comment is not rendered, so no Sphinx): modules 342, quickstart, 47 pages, 14 examples, all PASS |
| the built HTML (then deleted) | a script over `sphinx_html/autoapi` | the two `LeastSquaresBatch` classes cross-reference without ambiguity: the frontend page links `../backend/fitting/LeastSquaresBatch.html#t3toolbox.backend.fitting.LeastSquaresBatch`, the backend page `../../fitting/LeastSquaresBatch.html#t3toolbox.fitting.LeastSquaresBatch`; `PackedVectors`, `pack_batch`, `pack_vectors`, `unpack_vectors`, `unpack_index`, `comparison_rtol` resolve. **Four short references render unlinked** (no warning: `docs/conf.py` has no `nitpicky`): on the frontend batch's page `local_model()` and `pack()`, on `PackedVectors`' page `UniformTuckerTensorTrain` and `UniformTuckerTensorTrain.unscale_coordinates()`. Not fixed (signed-off texts; the fix is the full path with `~`): for part R's texts or the orchestrator |
| the two uniform examples against the base | `fit_hilbert_uniform_newton_cg`, `fit_hilbert_uniform_probe_derivatives_newton_cg` on `git archive HEAD`, diffed with the gate's logs, times masked | every line the same (18 and 15 lines), in both gate runs |
| `jax.jit` on part A's new forms | `k4/partA/jit_check.py` (`records/jit_check_partA.txt`) | the 13 accepting methods given `PackedVectors`, and the batch's `take`, `data_metric`, `unpack`, `data`, under `jit` against the eager call: 17 of 17 agree (float32 tolerance), a probe-type result a `PackedVectors` of the same sizes. **`tests/test_dispatch.py` does not cover the new forms** (it is unchanged); in the suite they are covered under jax by `test_packed_frontend`'s `test_jax` (jit, `allclose` under jit, `eval_shape` of `ux.probe`, vmap) and `test_pytree` (jit `data_metric`, `unpack`, `eval_shape` of a uniform `local_model`), and by this script |
| the mutation pass | `python3 k4/partA/mutants_A.py ROOT SCRATCH PYTHON` (`records/mutants_partA.txt`; a kill is any `FAILED` or `SUBFAILED` line) | **30 of 30 killed**, each by its named test of `test_packed_frontend`; the copy unmutated first: 16 passed, 218 subtests. §5.3's rows on part A's code: U4, U5, a probe output wrapped with `None` or the wrong sizes (point and tangent), `pack` reading the widths from the packed array, `validate`'s range check, B5, E3, `take` rewrapping with no sizes, B10, `check` skipping the unpacked check, the aux carrying `id(v)` (both classes), the mode sizes a child; §6's `_rebuilt` always skipping the constructor. Part A's own branches: `_accept_packed` unchecked, `allclose` reading the padding (each operand), U6, the metric's padding, `pack`'s default `N`, B6, E4, E5, B11, B12, B0's `who`, `pack`'s sizes, `unpack`'s index. **A survivor on the first pass**, `allclose` reading `self`'s padding: the test put junk in `other` only. The test now also checks `junked(p).allclose(q)` (one assertion inside the same subtest; the subtest count is unchanged); both padding mutants are killed. §5.3's rows of part R (E1, E2, `_require_index_array`, `LocalModel.residual`, the translation's `N`) are part R's |
| the public surface | `k4/partA/surface.py` (K2's, with the two uniform modules) on `git archive HEAD` and the tree, `--diff` (`records/surface_base_vs_partA.txt`) | exactly the new names: `PackedVectors` (in `t3toolbox` and `t3toolbox.uniform_tucker_tensor_train`); `t3toolbox.LeastSquaresBatch` and `t3toolbox.fitting.LeastSquaresBatch` now the frontend class (home `t3toolbox.fitting`; members `data`, `pack`, `unpack` added; `data_metric`'s annotations `typ.Union[...]` where they were `Any`); nothing else changes, no uniform method's signature or first docstring line. `prepare_batch` (private, not listed) goes from `(batch, x, check=True)` to `(batch, x, who, what='the batch', check=True)`; the private `_setup(geometry, batch, x0)` gains `who`, `_frontend_draw` likewise (finding 3) |
| the import graph | `k4/partA/import_graph.py` (`records/import_graph_base_vs_partA.txt`) | 365 -> 367 edges; added `fitting -> backend.packing` (the batch's `unpack` reads `unpack_index`) and `uniform_tucker_tensor_train -> backend.contractions` (`_read_order`); both downward, none removed; no ragged module imports a uniform one |
| the kept-text check | `python3 k1/kept_text_check.py HEAD` (`records/kept_text_base_vs_partA.txt`) | every changed statement is part A's: the backend batch (docstring, constructor, `__repr__`, the reader); the 9 + 4 accepting methods, the module docstrings and `__all__`s, the two pytree registrations; `fitting`'s `_is_packed` (the backend class named), `prepare_batch`, `local_model` (`who`), the import line; `optimizers`' `_setup`, `_frontend_draw` and the four optimizers' `who`. No line of an untouched function changed |
| the `typ.Any`s | `python3 k1/any_table.py ROOT --base HEAD` (`records/any_table_partA.txt`) | part A writes two (`_rebuilt` none: its open parameters are `object`), both private refusal readers whose parameter is whatever the user passed: `fitting._member_form`'s `value` and `uniform_tucker_tensor_train._given_where_packed`'s `value` (`object` would say the same; for the audit). Left in what part A touches: `prepare_batch`'s `typ.Union[LeastSquaresBatch, object]` (a batch of a user's own type; F12, note §7.3), and the unchanged `LocalModel` / `local_model` ones the note lists |
| the released-fits rows | `k4/released_fits.py` on `git archive HEAD` and on the tree (`records/released_fits_base_vs_partA.txt`) | 14 rows, **identical** (every old call form on a uniform start, ragged and packed samples, the `N + 2` refusal in the engine's words): nothing of part R is in A |
| the floor (`tttt`), serially | the four new and changed test files; the six modules' doctests | first: 120 passed, **1 failed** (`TestPackedVectors::test_jax`: §6's finding); after §6's fix: **122 passed** (3:04; the floor's pytest counts no subtests); the six modules' doctests 38 passed both times |
| the reproduction | `TREE=<dir> ./remake.sh A1 A2 A3 A3_tests A4` on `git archive HEAD`, `diff -r` with the working tree's `t3toolbox/` and `tests/` | identical |

## 4. Readings, departures and choices
From the builder (`K4_partA_BUILD_NOTES.md` §1, with the carry-over's entry), unchanged:
- Which texts are part A's (prose §4's section numbers read by content); the uniform module docstring gets §2's one
  sentence, not §4.1's PAIR (whose index sentence is false in part A's tree; part R's script needs a PAIR from part
  A's text).
- The interim sentences by kind of method; `UT3Tangent.apply` says "this tangent's".
- "Accepting beside" is one interim private helper, `_accept_packed`, per per-mode parameter: a `PackedVectors` is
  checked by the final `_require_packed` (U4, U5) and unwrapped, anything else goes to today's `_check_sample`.
- `prepare_batch` keeps every path that runs today (build notes §1.5); `_frontend_draw` calls it on both layers.
- `LeastSquaresBatch.pack(N=None)` computes the largest ragged width itself before `pack_batch` (S1).
- `PackedVectors.allclose` is one array operation over the real slots, cut to the smaller width.
- The finding of `test_a_user_batch_without_a_draw` (decision 126; above).

Mine:
- Finding 1 carried out by changing the prose, not the build: the scripts now transform nothing.
- §2's stale `allclose` fence removed rather than updated: one copy of each text (§4.7's).
- The interim `prepare_batch` docstring moved into the prose (with N-1's paragraph), so the prose holds every
  docstring part A's tree has.
- `_unwrapped` annotated.
- The two `typ.Any`s part A writes are left (§3, the `typ.Any` row): each is the parameter of a refusal's reader,
  whose domain is whatever the user passed. `object` would say the same; the audit after K7 decides.

**Against the build notes, one correction:** §3 says `fitting.py` "gains no edge"; it gains
`t3toolbox.fitting -> t3toolbox.backend.packing` (for `unpack_index` in the batch's `unpack`), a downward edge.

## 5. What part A leaves to parts T and R
**Part T** (the tests, on this library, which accepts both forms): every test, doctest, page and example whose
call form changes, converted to the new form and compared node by node on the real modes (note §7.1, §5.2: CALL-U,
CALL-B, PACK; the MASKED rule and F14's one masked node, `test_frontend_sampling::TestTheChecks::
test_an_integer_order_raises_a_type_error`).

**Part R** (the refusals and removals), by name:
- `_accept_packed` replaced by `_require_packed` at each of its calls (13 methods), then deleted; `_check_sample`
  and `_as_index` deleted; the uniform methods' signatures and shape comments as prose §1 says, their docstrings by
  §4.1 and §4.2 (the interim sentences go); the module docstring by §4.1's PAIR, written from part A's text.
- The entries methods' rows (I1 to I3; `_require_index_array`) and U7 (`c` with no edge given as a `PackedVectors`).
- `prepare_batch`: E1 (a backend batch refused, subclasses included) and E2 (a ragged batch on a uniform point
  refused); the ragged and backend paths and `_is_packed` removed; §3's final docstring in place of the interim one;
  the frontend batch's final paragraph on the entries in place of the interim one (prose §3).
- **`test_optimizers_frontend::_NoDrawBatch`**: after E1 it must be a type of its own (not a subclass of either batch),
  or the test meets E1 instead of its subject (finding 2).
- The frontend `LocalModel` (residual and jacobian wrapping), the translation of the 2026.5.0 call form (T1, T2;
  packing at `x0.N`), `_frontend_draw`'s hand-over; adam's texts (decision 125, prose §6); §4.3, §4.4, §4.8 and §5's
  texts; the remaining new tests (§5.1 items 3, 5, 6, 8, 9) and the mutants of §5.3 on that code (E1, E2, the
  residual wrapping, the translation's `N`, `_require_index_array` accepting a tuple).

## 6. The floor finding and its fix (the orchestrator's ruling, 2026-12-03)

**Found** on the floor environment (`tttt`: jax 0.4.30, CI's floor jax): `test_packed_frontend::TestPackedVectors::
test_jax` failed, and more broadly any `jax.vmap` taking a `PackedVectors` failed there, whatever its `in_axes`:
`TypeError: PackedVectors: array is one array ...; got a object`. jax 0.4.30's `api_util.flatten_axes` rebuilds the
argument tree with `object()` placeholder leaves on every `vmap` (`tree_unflatten(treedef, [object()] * n)`), to read
its structure; jax 0.10 does so only on its error path, so the main environment was green. Our unflatten called the
constructor, which validates (F6, decision 118 (e): checked when jax rebuilds it), and refused the placeholder. The
frontend batch's unflatten had the same weakness. The class docstring's "``in_axes=1`` for the whole object maps the same
axis" was false on the floor, and CI's floor leg would have gone red.

**Fixed as ruled:** one private helper, `uniform_tucker_tensor_train._rebuilt(cls, leaves, fields)` (prose §2, its text
in full), which both unflattens call: when every leaf is a real value (anything with `shape`, `ndim` and `dtype`:
arrays, tracers, `jax.ShapeDtypeStruct`; a number; `None`) it calls the constructor, which checks; otherwise it sets the
fields unchecked. Its docstring says why it exists, naming no jax version. The F6 rule holds for every real rebuild (a
`tree_map` to an array of the wrong shape is still refused); jax's placeholders pass. No public text changes; the
docstring's `in_axes=1` sentence is now true on both jax generations.

**Tested:** `TestPackedVectors::test_vmap_reads_the_structure_and_a_real_rebuild_is_checked` (new node, 6 subtests),
over each class: a `vmap` holding the object (`in_axes=(None, 0)`), and one mapping it on `W` (`in_axes=1`, out
`out_axes=1`), whose result is a checked object of the same type with real array leaves equal to the input's; a real
rebuild of the wrong shape (`tree_map(lambda a: a[..., :2], ...)`) refused with P7's `ValueError`; the per-leaf
`in_axes` form refused by the constructor the user calls. (A `vmap` with default axes over the object itself maps its
mode axis, which the class docstring says is unsupported; the row holds it with `None` instead, which is the
realistic use and goes through the same placeholder rebuild.) The test fails on `tttt` without the fix (2 failed:
it and `test_jax`) and passes on both environments with it. Mutant `rebuilt-never-checks` (the helper always skipping
the constructor) is killed by the wrong-shape row.

## 7. Outside the slice (for the maintainer)

- **The library's other pytree classes have the same weakness on older jax, and it predates this arc** (measured by
  the orchestrator on `tttt`, jax 0.4.30): `jax.vmap(lambda y: y.norm())(x)` over a stacked `TuckerTensorTrain` fails
  with `AttributeError: 'object' object has no attribute 'shape'`, since `TuckerTensorTrain(*children)` and the other
  classes that validate in `__post_init__` are rebuilt from jax's placeholder leaves. K4 does not touch them. A later
  repair could share `_rebuilt` (moved to `backend/common.py` beside `ValueHashedFields`, say).
- Four short Sphinx references render unlinked (§3's HTML row); harmless, for part R's texts.
- `tests/test_dispatch.py` does not cover `PackedVectors` or the frontend batch under `jit`; `test_packed_frontend`
  and `k4/partA/jit_check.py` do (§3). Whether the dispatch file should list them is part T's or R's call.

## 8. After the review (the fix implementer, 2026-12-03; `k4/steps/stepA5.py`)

The build review (`K4_partA_REVIEW_r1.md`, NOT YET: findings 1 and 2, minors 3 to 6 and 8) and the orchestrator's
rulings on it are carried out as one more step script, **`stepA5.py`**, in the form of the others (spans found by
content, each replacement asserted exactly once, new lines within 120 columns), applied to the working tree with its
root after A4. **Part A is now `./remake.sh A1 A2 A3 A3_tests A4 A5`** (`remake.sh`'s comment gives the order); a fresh
remake from `git archive HEAD` is identical to the working tree (`diff -r`: `t3toolbox/`, `tests/`, `examples/`,
`docs/` but `make.bat`'s CRLF line ends and the untracked `docs/_static`). The texts A5 pastes are in
`k4/prose_edits.md` §2, "After part A's build review" (three fences, read by the script); the fences A2 reads above them
are left as A2 builds them.

**What changed, by finding:**
- **Finding 1, the rebuild rule: narrow** (decisions 127 to 129). An object is built unchecked only when it has
  leaves and every one is one of jax's placeholders: `type(leaf) is object` (jax 0.4.30, on every `vmap`), or jax's
  own `PytreeLeaf` (current jax, on the error path of an `in_axes` that does not match), recognised by
  `type(leaf).__name__ == 'PytreeLeaf'` and a module starting with `jax`, never imported. Every other rebuild goes
  through the validating constructor: a `tree_map` to shapes, lists, strings or `None` is refused in the class's own
  words (P1). Nested: the frontend batch's members are rebuilt first, unchecked from the placeholders, and the batch
  reads `tree_leaves(children)`, which are those same placeholders, so it too is built unchecked: the `vmap` rows pass
  on both jax generations. The one hole left is a `tree_map` that returns `object()` itself (no one writes it).
- **Minor 3, the helper's home:** `_rebuilt` moved to `t3toolbox/backend/common.py`, after `ExplicitEquality`, private
  (not in `__all__`), its docstring three sentences (why: jax rebuilds a pytree from placeholder leaves to read its
  structure; the rule; everything else through the constructor). Both unflattens call `common._rebuilt`;
  `fitting.py` gains `import t3toolbox.backend.common as common` (the edge `fitting -> backend.common` existed through
  its star import: the import graph is part A's, 365 -> 367, the same two added edges). `uniform_tucker_tensor_train.py`
  no longer defines it.
- **Finding 2, the check at entry:** a row `checked at entry` in `TestTheFrontendBatch::test_where_it_enters_packed`:
  a packed batch whose `y` has `W = 9` against a sample of 10, at `local_model` on a uniform point, refused by the
  batch's own `check` (`the data y of the probe kind (mode 0) has shape (9, 4); it is of the type of z ...`, the
  ragged words, since the check reads the members unpacked), not by the engine (`sampling_variables: y (mode 0) has
  shape (9, 6) ...`, what the mutant gives). Mutant `E-checked-at-entry` (the two lines of `prepare_batch` deleted):
  killed.
- **Minor 8, `_require_packed` and an integer order:** the fix names the order only when it is a tuple
  (`', order=%r' % (order,) if isinstance(order, tuple) and order else ''`); any other order is left to the engine's
  reader, which refuses it. Measured: `order=2` and `order=[1]` now give the intended `TypeError` ("... ww is a
  PackedVectors ...; pack it once with PackedVectors.pack(ww, N=6)"), `(1,)` names `order=(1,)` as before. **No test
  row in part A:** its public surface cannot reach the branch (`_accept_packed` calls `_require_packed` only for a
  `PackedVectors`, whose branches do not read `order`; `unscale_coordinates` and `data_metric` pass no order). Part R
  makes every non-`PackedVectors` reach it; its tests must include `ux.probe(ragged, 2)` (and a list order).
- **Minor 4, the signature columns:** `prepare_batch`'s signature in three blank-line groups by type length (`batch`
  with its continuation; `x`; `who`, `what`, `check`), each group's comments aligned, no word changed; prose §1's final
  signature laid out the same way (part R's). `_require_packed`'s and `_accept_packed`'s continuation `#` moved one
  column right, under the comment it continues (prose §1 likewise).
- **Minor 5, the count:** the converted nodes are **6** (six test functions; the build notes' 7 counted edit sites:
  `test_optimizers_frontend._batch_subclass` is a helper that `test_a_user_batch_without_a_draw` uses). §1's A3_tests
  line now says 6.
- **Minor 6, left for part R:** the four short Sphinx references that render unlinked: on `PackedVectors`' page
  `:py:class:\`UniformTuckerTensorTrain\`` and `:py:meth:\`UniformTuckerTensorTrain.unscale_coordinates\``; on the
  frontend batch's page `:py:func:\`local_model\`` and `:py:meth:\`pack\`` (the fix: the full path with `~`).

**The tests** (`tests/test_packed_frontend.py`, 24 -> 25 nodes, 225 -> 234 subtests):
- `TestPackedVectors::test_vmap_reads_the_structure_and_a_real_rebuild_is_checked`: per class, `tree_map` to
  `a.shape`, to a list, to `None`, each refused with P1's `TypeError` (6 subtests; `a.shape` is the row that tells the
  narrow rule from the broad). Its docstring says so.
- **New node** `TestPackedVectors::test_an_in_axes_that_does_not_match_meets_jax_s_own_error` (2 subtests): per class,
  `jax.vmap(..., in_axes=([0],))` raises jax's `ValueError` (`... specification must be a tree prefix of the
  corresponding value`). It first probes, with a throwaway pytree class, which placeholder this jax rebuilds from to word
  a bad `in_axes`, and skips (whole node, with its reason) unless it is `PytreeLeaf`. A node of its own, not rows of the
  `vmap` test: a `skipTest` inside a subtest marks the whole node skipped on pytest without the subtests plugin (the
  floor's), which would have hidden the `vmap` rows that matter most there.
- `TestTheFrontendBatch::test_where_it_enters_packed`: the `checked at entry` row (above).

**A finding on the floor, for the orchestrator (not fixed; decision 128's ground):** on jax 0.4.30 an `in_axes` that is
not a tree prefix, over a `PackedVectors` or a packed batch, surfaces as `AttributeError: 'object' object has no
attribute 'shape'` from `PackedVectors.__repr__` (via `N`): that jax rebuilds the argument from `object()` (let through,
by the rule) and its `tree_map` error formats the rebuilt object. It is the same under the broad rule as built (the
review measured the error path on jax 0.10 only), and the library's older classes behave the same there. A
placeholder-tolerant `__repr__` would make it jax's message; not done (outside the rulings; vmap on the floor's jax is
"nice-to-have"). Also seen, not acted on: jax 0.4.30's `pjit` explain-cache-misses path (a debugging option) rebuilds
from a class named `Leaf`, which the rule does not let through.

**The runs** (Python 3.11, numpy 2.4, jax 0.10.2 unless named):

| check | result |
|---|---|
| the remake: `TREE=<dir> ./remake.sh A1 A2 A3 A3_tests A4 A5` from `git archive HEAD`, `diff -r` with the working tree | identical (`docs/make.bat`'s line ends and the untracked `docs/_static` aside) |
| `tests/test_packed_frontend.py`, `test_optimizers_frontend.py`, `test_fitting.py` (`-n 2`) | 135 passed, 625 subtests |
| module doctests of the touched modules (`uniform_tucker_tensor_train`, `fitting`, `backend/common`) | 24 passed |
| `k4/partA/mutants_A.py` (`records/mutants_partA_after_review.txt`; a kill is a `FAILED` or `SUBFAILED` line) | **33 of 33 killed**, each by its named test; the unmutated copy first: 17 passed, 227 subtests. The rebuild mutants now target `backend/common.py`: `rebuilt-never-checks` (always unchecked), **`rebuilt-broad`** (the rule as first built: killed by the `a.shape` and list rows, 4 subtests), **`rebuilt-no-pytreeleaf`** (killed by the new `in_axes` node, on jax 0.10), **`E-checked-at-entry`** (finding 2). The three pytree-identity mutants re-pointed at `common._rebuilt` |
| `k4/partA/jit_check.py` (`records/jit_check_partA_after_review.txt`) | 17 of 17 agree |
| the import graph (`import_graph.py`, `git archive HEAD` vs the tree) | 365 -> 367, the same two added edges as part A's record |
| the floor (`tttt`: jax 0.4.30, numpy 1.22): `tests/test_packed_frontend.py` whole | 24 passed, 1 skipped (the `in_axes` node, by its probe: that jax words the error from `object()`) |
| **the full suite `-v -n 2`**, after the last change to any file (`k4/partA/partA_after_review_suite_v.log.gz`) | **1,971 passed, 5 skipped, 1 xfailed, 92,043 subtests, 0 failed** (31:46) |
| the tally against part A's final log (`k1/tally.py`; `records/tally_partA_vs_after_review.txt`) | 1,976 nodes -> 1,977; **3 nodes differ, all A5's rows**: the new `in_axes` node (2 subtests), the `vmap` test 6 -> 12 subtests, `test_where_it_enters_packed` 3 -> 4. Every other node the same outcome and subtest count (92,034 + 9 = 92,043) |
| part T's steps after A5: `remake.sh A1 ... A5` + the 15 `T_*` steps in `partT_progress.md`'s order on a scratch copy; then `partT_shim.py` on a copy of that | every step applied (its assertions passed: A5 touches no line part T converts; part T changes nothing under `t3toolbox/`); the shim applied |
