# K2 design, response to round 2

The K2 builder, 2026-12-01 (the design's author is out of context; I build from this revision). To
`K2_DESIGN_REVIEW_r2.md` (NOT YET on R2-1) and the orchestrator's rulings on my build notes (`K2_BUILD_NOTES.md` §7).
Revised: `k2/packing_draft.py`, `k2/prose_edits.md` (revision 2), `K2_DESIGN_NOTE.md` (revision 2, its banner lists the
changes), `k2/proto_edit.py` (R2-2's code), `k2/builder_attack.py` (rows for R2-1, R2-2, B1, B2, B3). The public
signatures are unchanged (`k2/signatures_draft.txt` checked identical to the draft's headers).

## The review's findings

- **R2-1 (should fix): accepted, as ruled.** One private member test, `_is_member(value)`: a numpy or jax array, or
  `numbers.Number` or `np.generic` (a number, read as a 0-d array). It stands in `pack_vectors`, `_require_input_jets`
  and `_check_data` (a probe mode; an apply or entries `y` or full weight), and now in `affine_jet`'s modes (R2-2). A
  number then passes or fails by its shape like any 0-d array:
  - the library's own `z` at `W = ()` passes its data checker: `x.entries(np.array([1, 2, 3]))` (a `numpy.float64`)
    through `check_entries_data`, `x.apply(ww)` with one sample through `check_apply_data`, `x.probe(ww)` with one
    sample through `check_probe_data`; a Python float as an entries full weight and an `np.float32` as an apply full
    weight at `W = C = ()` pass; a number where `W = (7,)` fails by shape (a `ValueError`);
  - a Python float as an input-jet member is a `ValueError` again ("vectors[0] has shape (): too few axes ..."), so the
    old table's row keeps its type; your `k2_old_vs_new.py` is back to 131 same, 8 form, 3 reversed, 3 n/a, PASS, and
    the note's §6.1 "but for two rows" is true as written (one sentence added saying so);
  - `pack_vectors` with a number member: a `ValueError`, "pack_vectors: vectors[0] has shape (): too few axes for 0 jet
    axes and the edge". Clear: a vector has its edge, a number has none. Your `k2_packers_dense.py` now 4,916, PASS;
  - an object whose `.shape` is not its array's stays a `TypeError` in every checker, in `pack_vectors` and in
    `affine_jet` (rows in the attack script).
  - **Narrowed afterwards by F4 (D15):** a number is exactly `numbers.Number`, `np.number` or `np.bool_`, not every
    `np.generic`, so a numpy string scalar is a `TypeError`. `numbers.Number` covers `np.float16/32`, `np.int64`,
    `np.uint8`, `np.complex128` on numpy 2.4.6 and 1.22.4 (measured); `np.bool_` is a `Number` on neither and is
    accepted beside Python's `bool`.
- **R2-2 (minor): fixed.** In `affine_jet`'s ragged branch a mode of `ww` or of a direction that is neither an array
  nor a number is a `TypeError` ("affine_jet: mode 0 of direction 0 is one array (numpy or jax) or a number; got a
  list"); the shape comparison reads `np.shape`, and a number mode is made a 0-d array before stacking (`numbers as 0-d
  members` gives modes of shape `(2,)`). Prose §2.2 (f), before and after; the `Raises` entry of (e) names it; note §1,
  §6.1 (`TestRaggedOrPacked`), §6.3 (a mutant). No existing test reached the old `AttributeError`: no new planned
  edit.
- **R2-3 (minor): fixed.** §5.4: "17 copies", and "the engine in K5 ... (the steps take `RaggedOrPacked`)".
- **R2-4 (nit): taken.** §4's table has the row: the engine's own reading of `C` (`sampling_variables.py:1075`) stays
  beside `frame_stack_shape` and ends with K5's shape reads.
- For K3 (the orchestrator's): `vectors[i]` in a message relayed for `x.probe(ww)`.

## The builder's points, as ruled (`K2_BUILD_NOTES.md` §7)

- **B1.** `_form(value)` (`'ragged'`, `'packed'`, `None`) is the one reading of the container; `_given(value)` ends a
  message with what was given (`one array (packed)`, `a tuple (ragged)`, `a generator`). All eight callers use them
  (`pack_vectors`, `unpack_vectors`, `pack_index`, `unpack_index`, `_require_input_jets`, `check_index`,
  `_require_ragged_sample`, `_check_data`); `form_of` keeps its own `TypeError`. Checked: 63 calls of every public
  function that takes a per-mode object with `None`, a generator, a number, a dict and a `range`: each a `TypeError`
  whose message does not mention `form_of`. Note §2.1 (a paragraph), §6.1 (`TestNeitherForm`), §6.3.
- **B2.** `_read_shape`: a checker's `shape` with no mode is a `ValueError` ("shape has no mode (an empty tuple): a
  tensor has d >= 1 modes").
- **B3.** "unpack_vectors: each entry of mode_sizes is an integer; got 4.0" (`_read_sizes(sizes, name, prefix)`).
- **B4.** `_require_ragged_sample(kind, sample)`: probe speaks of the widths `N_i`; apply says only `W` is read but the
  checkers take one form; entries says "pass tuple(index)", as its docstring promises.
- **B5.** The `Raises` sentences of `pack_vectors` (anything but a sequence; `len_P < 0`; a number has no edge),
  `unpack_vectors` (a size outside `[0, N]`), `pack_index`, `unpack_index`, `check_vectors`, `check_index`, the three
  data checkers (the sample's form, `stack_shape`, the empty sample), "a tuple or a list" where a list is accepted
  (and `_read_stack`'s message). The apply and entries checkers say a number is a 0-d array, the entries one with an
  example (`check_entries_data(np.float64(0.5), [1, 2, 3])`).
- **B7.** `_check_data.value: typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]` (numbers now belong in it)
  and `_index_member.member: typ.Union[NDArray, int, typ.Sequence]`. The private `typ.Any`s left, each because it
  reads any object and is what refuses a wrong one, are listed in note §7 step 7: eight, three of them the new readers
  of B1 and R2-1 (`_form`, `_given`, `_is_member`); the moved core's goes (the maintainer's ruling, below).
- **B8.** Prose §2.2 (b): `affine_jet`'s three numpydoc type lines say `RaggedOrPacked`.

## The second reviewer's preparation (F1 to F5, relayed by the orchestrator): all taken

- **F1.** `ut3_operations.py:207`'s relative `` :py:func:`pack_vectors` `` is repointed at `packing` (prose §2.6). The
  build's grep (note §7 step 6) is now written out: every `:py:` role whose target ends in `pack_vectors` or
  `unpack_vectors`, by any spelling (``grep -rnoE ':py:[a-z]+:`[~!]?[A-Za-z0-9_.]*(un)?pack_vectors`'``), plus a plain
  grep of the names for a role split across lines; on today's tree six roles (the five absolute ones and `:207`), on
  the built tree each must name `~t3toolbox.backend.packing.<name>` or sit inside `packing.py`.
- **F2.** The data checkers read their sample as its own checker does (D16): `_require_input_jets` gained a `name`
  and a `shape=None` mode (all but the count and the widths), `_require_index_members` for an index; a bad sample
  raises that checker's exception with its words, the message ending "the data are checked against a good sample:
  check it first, with check_vectors" (or the index, `check_index`). A sample of numbers is a `ValueError`, of
  objects with a false `.shape` a `TypeError`, no `IndexError` left. The data checkers' `Raises` say so.
- **F3.** `pack_index` (and `check_index`) of a nested list of uneven lengths: on numpy 2 its own `ValueError`
  ("pack_index: index[0] is neither an integer array nor an integer or a (nested) list of integers of one shape: numpy
  cannot read it as one array"); on numpy 1.22 numpy makes an object array (with its deprecation warning) and the
  dtype refusal names the member ("index[0] must be an integer array; got dtype object").
- **F4.** As above (D15).
- **F5.** `unpack_vectors` and `unpack_index` of a first axis of 0 are `ValueError`s (D17), as the packers refuse no
  mode. `xcat` given a `range` joins it as a sequence and is left so (D18): the annotation states the intended types,
  and the function refuses what it can tell is wrong (mixed forms), not every iterable.

## The maintainer's ruling on types (O6 closed: no alias; `K_ARC_DECISIONS.md` 92)

`RaggedOrPacked` is the one named type. On the signatures K2 writes: `form_of` keeps `typ.Union[typ.Sequence[NDArray],
NDArray]` written out; the moved core's `value` goes from `typ.Any` to its exact type, `typ.Union[typ.Sequence[NDArray],
NDArray, numbers.Number]` (a number reaches it from the data checkers, R2-1), the same as `_check_data.value`. That
annotation (and the blank line that groups it) is the one difference of the core's header from `jets`' copy; the body
stays byte for byte (note §4, "What verbatim means"; prose §2.4), and the comparison of headers expects exactly that.
The ragged index keeps its true type (`typ.Sequence[NDArray]` with the shape comment on the public signatures, a
per-member union in `_index_member`). The batch and the engine are not touched (K3/K4, K5). Note §5.4 is now the record
of the ruling, with the counts (17 would have taken an alias; 24 take `RaggedOrPacked`); §0's table, §7 and §9 say O6
is closed. The private `typ.Any`s K2 leaves: eight, each reading any object because it is what refuses a wrong one
(`_form`, `_given`, `_is_member`, `_read_int`, `_require_index_members`, `_require_input_jets`,
`_require_ragged_sample`, `_check_data.sample`).

## What I ran

Prototypes: `git archive HEAD` of `t3toolbox/`, `tests/` (library = `6229d101`) plus `k2/proto_edit.py`; deleted.

Three prototypes, one per stage of this revision: (1) R2-1, R2-2, B1 to B8; (2) plus F1 to F5; (3) plus the core's
`value` annotation (the maintainer's ruling; annotation only).

| run | on | result |
|---|---|---|
| draft doctests (`python -m doctest`) | (3), current env and `tttt` | pass |
| `k2/builder_attack.py` (211 cases: the edges, R2-1, R2-2, B1's 63 neither-form calls, B2, B3, F2 to F5) | (3), current env and `tttt` | 211 of 211 as expected |
| `k1/reviewer_tools/r10_rule_table.py` | (1), (2), (3) | 1,308 verdicts, PASS |
| `k2/rule_table_packing.py` | (1), (2), (3) | 172 cases, PASS |
| `k2/reviewer_tools/k2_rule_table.py --full-checker 'check_{kind}_full_weight'` | (1), (2), (3) | 376 verdicts, PASS |
| `k2/reviewer_tools/k2_old_vs_new.py` | (1), (2), (3) | 131 same, 8 form, 3 reversed, 3 n/a; PASS (round 2's two differing rows gone) |
| `k2/reviewer_tools/k2_packers_dense.py` | (1), (2), (3) | 4,916 checks, 0 failed (round 2's one differing row gone) |
| `k2/reviewer_tools/k2_under_jit.py` | (1), (2), (3) | PASS |
| `k2/core_compare.py k2/packing_draft.py` (new: the build's check of "verbatim") | the draft | body identical (36 lines); header differs exactly in `value`'s annotation |
| targeted tests, `-n 2`: `test_jets`, `test_import_graph`, `test_data_metric`, `test_least_squares_oracle`, `test_oracle_data_space`, `test_sampling_uniform`, `TestInputJets`, `test_frontend_sampling`, `backend/test_uniform_fitting`, `test_engine_data_space`, `test_sampling_functions`, `backend/test_curvature`, `backend/test_uniform_curvature`, `test_optimizers_frontend` (§A's 12 test files and the engine's uniform packing) | (1) and (2) | **3 failed, 365 passed, 2 skipped, 6,051 subtests**, each time; the three are exactly the planned edits (the `jets` import pin; `test_the_slots_of_affine_jet`, `:2175`; `test_affine_jet_promotes_and_checks_only_the_shapes`, `:2201`). R2-2 brings no new planned edit |
| `tests/test_dispatch.py`, `-n 2`, detached | (1) and (2) | **108 passed, 890 subtests**, each time (17 and 16 minutes) |
| module doctests of `packing`, `jets`, `common`, `fitting`, `ut3_operations`, `sampling_variables`, `uniform_fitting` | (2) | 44 passed |

Stage (3) differs from (2) by one annotation in the core's header; its imports and doctests ran on (3), and the test
runs were not repeated for it. Nothing is left running.
