# K2 build notes: the design and the draft read by the builder

The K2 builder (an Opus 5.5 implementer, after the designer), 2026-12-01, on `graded-messages` at `d49e6e73` (library
identical to `6229d101`). Read before round 2 of the design review signs off; nothing under `t3toolbox/`, `tests/`,
`docs/` or `examples/` changed, no test suite run. Prototype: `git archive HEAD` plus `k2/proto_edit.py`, in
`scratchpad/k2_builder/proto/` (deleted). My attack script: `k2/builder_attack.py` (112 cases, 110 as expected; the two
others are B2 below).

**Traced.** `TuckerTensorTrain.probe` (`tucker_tensor_train.py:3660`) → `jets.check_sample` → `probing.t3_probe` →
`sampling_variables` (`_closure_facts`, the uniform `pack_if_ragged` at `:1956`, `_read_setting`, `_check_stacks`,
`_check_y` / `_check_full_weight` / `_check_block_weight`, the packing of `y` and the full weight at `:1974`);
`TuckerTensorTrain.entries` (`:3458`, `_as_index`, `check_sample('entries', ...)`); `__add__` (`:1949`) and `t3svd`
(`:4218`) at the level of their calls; `UniformTuckerTensorTrain.probe` → `_check_sample` → `ut3_sampling.ut3_probe`
(the mirror) → the engine. Whole: `ut3_operations`' packing seam, `jets`' checkers, `_check_against_z`, `affine_jet`,
`probe_data_metric`; `backend/fitting.py` (the batch's `check`, `_stack_of_frame`, `_y_metric_y_terms`,
`_check_data_space`, `_selected`); `common` (`NDArray`, the joiners, `is_ndarray`); `contractions._read_order`;
`t3_orthogonalization`'s joiner calls; the five planned test sites; `docs/conf.py`'s autoapi options.

## 1. Can it be built as written

Yes. Every edit of the note and of `k2/prose_edits.md` lands on the tree as quoted; the prototype's code diff
(`k2/proto_code_diff.txt`) reproduces; the draft's doctests pass; on the prototype the three rule tables pass
(`r10_rule_table.py` 1,308, `rule_table_packing.py` 172, `k2_rule_table.py --full-checker ...` 376). What I checked
in the draft, function by function, at the edges the orchestrator named (`d = 1`, `W = ()`, a mode size of 0, all
widths 0, `W` of size 0, jet sizes by mode at `len_P` 1 and 2, `N` larger, `N` a numpy int, jax members, mixed
numpy/jax, float32 with float64, under `jit` with tracer members): every docstring claim holds, every padded slot is
`+0`, the values are bitwise the loops', and **no function returns its input or a view where it promises a new
array** (`pack_vectors` and `pack_index` always `stack`; writing into the result leaves the input as it was, `d = 1`
included). No container is ever passed to `np.shape` (only members and arrays), so nothing breaks under `jit`. The
exception rule holds everywhere but B1's path and B2.

**Findings on the draft** (B1 and B7 want a yes before the build; the rest I would fix in the build unless told no):

- **B1 (should fix: messages). `form_of`'s own message leaks out of eight callers.** The packers, the unpackers and
  the checkers test `form_of(x) != 'ragged'`; for anything that is neither form (a generator, `None`, a scalar, a
  `range`) `form_of` itself raises, so `check_vectors(None, (), shape)`, `check_probe_data(gen, ...)`,
  `pack_vectors(gen)` all say `form_of: a per-mode object is ...`: the right type, but the message names a function
  the caller never called (against D2 and the packers' own-prefix rule). Fix: a private reader `_form(value)` that
  returns `'ragged'`, `'packed'` or `None` (the one statement of "the container is the form"); `form_of` raises on
  `None`; each caller raises its own message, with "got a %s" for the type (their "got one array (it is packed
  already)" stays for an array). About eight messages gain one branch; no test of the note matches `form_of:` through
  a caller.
- **B2 (minor). `d = 0` gives an `IndexError`.** `check_vectors([], (), ())` and `check_index([], ())` reach
  `vectors[0]` / `shapes[0]`. Refuse an empty `shape` as a `ValueError` ("no mode"), as the packers and the data
  checkers already do (`jets._require_input_jets` has the same hole; it is deleted in K3).
- **B3 (minor: a message).** `_read_sizes(..., 'unpack_vectors: mode_sizes')` reads "each entry of unpack_vectors:
  mode_sizes is an integer; got 4.0". Pass the prefix and the name apart: "unpack_vectors: each entry of mode_sizes
  is an integer".
- **B4 (minor: a message).** `_require_ragged_sample` says "whose widths the data are checked against" for apply and
  entries too, where only `W` is read and an index has no widths; and `check_entries_data`'s docstring promises "(pass
  `tuple(index)`)", which its message does not say. One wording per kind.
- **B5 (minor: `Raises` lists).** `pack_vectors` omits `len_P < 0` (a `ValueError`); `check_apply_data` and
  `check_entries_data` omit the `stack_shape` `TypeError` and the empty-sample `ValueError`; "a `stack_shape` that is
  not a tuple of integers" where a list is accepted (say "a tuple or a list", as `shape`).
- **B6 (note, no change).** An index member that is a string, `None` or a dict is a `ValueError` ("dtype <U1",
  "object"): index members are exempt from the array rule (ruling 4) and fail the dtype rule. Consistent; the tests
  will pin it as such.
- **B7 (for a yes: `typ.Any`).** The draft has **eight** `typ.Any`s on its own private signatures (`_read_int.n`,
  `_index_member.member`, `_require_index_members.index`, `_require_input_jets.vectors`,
  `_require_ragged_sample.sample`, `_check_data.value` and `.sample`, `_check_against_z.value`); the note's §7
  step 7 names only the last. Decision 77's lesson (K1 had to tighten its own privates afterwards): tighten where a
  type exists now:
  `_check_data.value` → `typ.Union[typ.Sequence[NDArray], NDArray]` (as `form_of`); `_index_member.member` →
  `typ.Union[NDArray, int, typ.Sequence]`. The other six read any object by design (they are what refuses a wrong
  one), and are listed in the handover with that reason.
- **B8 (for a yes: a text).** `affine_jet`'s numpydoc `Parameters` and `Returns` type lines say
  `typ.Union[typ.Sequence[NDArray], NDArray]` and `typ.Union[typ.Tuple[NDArray, ...], NDArray]`; prose §2.2 (b)
  keeps them, so the rendered page would show `RaggedOrPacked` in the signature and the union under it. I would write
  `RaggedOrPacked` on those three lines (the words after them are unchanged).
- **B9 (my choice).** Prose §2.6 says the two definitions "are replaced by one import line". I put the line with
  `ut3_operations`' imports (as the prototype does), not at the definitions' old place mid-module.

## 2. The move of the rule core

"Verbatim" for the build: `_check_against_z`'s header (comments included) and body byte for byte from `jets.py`, its
docstring prose §2.4's text (the draft's placeholder replaced: the build's first check), the function deleted from
`jets`, the two callers (`jets._check_of_type_of_z`, `fitting._check_data_space`) changed only in the qualifier.
Checked today: draft and `jets` agree byte for byte on header and body (an `ast` segment comparison). **The evidence
that no message and no verdict changed:** (a) that comparison rerun on the built files, kept as a script in `k2/`;
(b) the three rule tables on the built tree (verdicts and exception types, five places plus `packing`); (c) one thing
they do not cover, messages: a witness that runs `r10_rule_table.cases(...)` through `jets.check_data`, the batch's
`check` and the oracle's sums on `6229d101` (a `git archive`) and on the build, records `type: message` per case and
diffs (empty expected); (d) `test_jets`' regexes.

## 3. `RaggedOrPacked` and the two list changes

Scanned myself. `xcat` callers: `t3_orthogonalization.py:394-395` (left side `left_tk[:ii]`, right side an
`xprepend` result: a tuple already) and `:420-421` (right side from `xprepend` or the orthogonalizers); only at
`ii = 0` does the empty-left branch run, and the result changes from "the right side as given" to a tuple of the same
arrays: values identical, the suite is the check. `xappend` / `xprepend` (the engine's `_with_end`) unchanged in
code. `affine_jet` with no direction: `test_sampling_definitions.py:2175` (the planned edit), `:2190`
(packed, `assertIs` holds), `test_engine_data_space.py:91` (only with directions, and wrapped in `list`); the
star-calls of `test_dispatch.py:1251` and `test_optimizers_frontend.py:1535` always pass directions. No library
caller. Agreed.

## 4. The order of the build

Each step leaves the tree importable; the suite red only where named.

1. `common.py` (`RaggedOrPacked` with its docstring literal and `__all__`; `xcat`'s branch; the three headers).
2. `backend/packing.py` from the draft, the agreed B-fixes made in it, the core's docstring pasted; `frame_stack_shape`
   (prose §2.5) after `frame_shape`, in `__all__`. Its doctests; my attack script (all 112 as expected).
3. **`ut3_operations` (the re-export) next, alone, with a targeted run of the 12 test files of
   `k2/sites_6229d101.md` §A and the uniform test files that reach the engine's packing** (`test_sampling_uniform`,
   `test_uniform_*`, `backend/test_uniform_*`): the re-export is the one step where existing callers (the engine's
   uniform packing, the oracle's, `pack_batch`, the mirrors, those tests) get the stricter function; the design's and
   the reviewer's targeted runs covered 7 of the 12.
4. `jets.py` (the import, the core removed, the call, `affine_jet`, the header of `probe_data_metric`, the six texts
   and two doctest imports): red now the `jets` import pin, `:2175`, `:2201`. Then `fitting.py`, `uniform_fitting.py`'s
   two texts, `ut3_operations`' module docstring. Module doctests of the seven modules.
5. Tests: `tests/test_packing.py` (note §6.1: the rule table written out by hand in the test, the old tables translated
   with the words `vectors[i]`), the edits of §6.2 (import pin plus the `packing` pin, the tier test's names and
   `packing.py` in the defining group, `:2175`, `:2201` plus its mirror row, `test_dispatch`, `test_jax_absent`), a
   targeted run of the touched files.
6. The scan, `any_table.py`, the grep, the mutations, then the gate.

## 5. The evidence (long runs first, detached, one at a time)

1. The suite `-v` at `-n 2` (`run_gate.sh --detach`), gzipped as `k2/k2_suite_v.log.gz`; tally with `k1/tally.py`
   (a `--part=k2` entry with no renames) against `k1/part5_suite_v.log.gz` (code identical to `6229d101`: `git diff
   k1-wip 6229d101 -- t3toolbox tests docs examples` is empty). Expected difference: the new nodes of `test_packing`,
   `test_dispatch`'s and `test_jax_absent`'s new ones, the three edited nodes passing. Anything else unexplained: a
   fresh `-v` run of `6229d101` as the baseline.
2. Then the doc steps (module doctests with every output pasted from a run, the quickstart, every page one by one),
   the examples, **Sphinx `-W`** (the first build with the real module and the re-export; I will read the rendered
   `common` page, `RaggedOrPacked`'s entry, and `affine_jet`'s and `xcat`'s signatures and parameter fields).
3. The surface (a copy of `r10_surface.py` with `packing`, `common`, `sampling_variables`): exactly `packing`'s 13,
   `frame_stack_shape`, `RaggedOrPacked`; the re-exports' home and renamed parameters; the five annotations.
4. The import graph (`k2_import_graph.py` and the pins): `packing` → `{common, contractions}` taking `_read_order`
   only; no ragged module importing a uniform one beyond today's 30 edges.
5. The floor (`tttt`): `tests/test_packing.py`, the five edited files (`test_dispatch` by `-k` on the new test), the
   doctests of `common`, `packing`, `jets`, serially.
6. The mutations of §6.3 (one runner, a copy of `k1/part5_mutations.py`), each with the class that must catch it, plus
   B1's and B2's refusals.
7. The kept-text check (`k1/kept_text_check.py 6229d101`): no line of an untouched function changed. The grep: no
   `:py:` role (and no new code or text) names `ut3_operations.pack_vectors` or `.unpack_vectors`. The `typ.Any`s
   removed (`probe_data_metric`'s three) and left (B7), with reasons. P19's upgrade-note list (decision 87).

The slow tier is not run (note §7: K2 does not touch the optimizers' path).

## 6. The risks I see

- **The re-export is a behaviour change for every existing caller,** not only an additive one: 37 code references
  now reach the stricter `pack_vectors` / `unpack_vectors` (an empty sequence, a non-array member, `N` below a width,
  a size list of another length now raise). The refusal types are unchanged where a test matches a message (the lead
  message is verbatim), and old behaviour in each new refusal was a crash or a silent wrong answer, so I expect
  nothing red; step 3 shows it before anything else moves.
- **The rule table as a written-out test** (§6.1 `TestTheRuleAgreesWithTheEngine`, 172 cases) is the largest piece
  of new test code; written by hand it must not import the dev tool, and the engine it compares with must be called
  on a ragged frame only (on a uniform frame it packs with the function under test).
- **Messages are the part a verdict table does not see** (B1, B3, B4; §2's witness for the core).
- The tally baseline is K1's pre-squash log; I checked the code is identical, not that the log was taken on the final
  part-5 tree after its review (whose findings were about the handover's wording only).

## 7. The orchestrator's rulings (2026-12-01, on these notes)

Applied at the start of the build, to `k2/prose_edits.md` and `k2/packing_draft.py` first, then to the code (not
before: the reviewer's round 2 is on the draft and the prose as they stand). The build review checks them.

- **B1: yes.** A private `_form(value)` returning `'ragged'`, `'packed'` or `None`; each of the eight callers raises its
  own message, naming its own argument and ending with what it got; `form_of` keeps its own `TypeError` for a caller
  who calls it. A user who called `check_vectors` never reads about `form_of`. Test rows: an object that is neither
  form, to every public function that takes a per-mode object.
- **B2: fix.** No mode is a `ValueError` saying so, in `check_vectors` and `check_index`, as in the packers.
- **B3 to B5: fix.** The message for a bad entry of `mode_sizes`; `_require_ragged_sample` not speaking of widths where
  only `W` is read, and `check_entries_data`'s message saying `tuple(index)` as its docstring promises; the `Raises`
  lists complete; "a tuple or a list" where a list is accepted.
- **B6:** no change.
- **B7: yes.** `_check_data.value` and `_index_member.member` tightened; the other six read any object by design and are
  listed in the handover with that reason.
- **B8: yes.** `affine_jet`'s numpydoc type lines say `RaggedOrPacked`, as its header does.
- **B9:** mine (the import line with `ut3_operations`' imports).
- **The message witness** (§2 (c)): yes; it is what "verbatim" means for the move. Its diff must be empty.
- **The build order** (§4: the re-export right after creating `packing`, alone, then the targeted run): yes. **If
  anything turns red there, stop and report to the orchestrator before going on:** a caller that relied on a silent
  behaviour of the old packers is a finding about the library, not something to work around.

The build starts on the orchestrator's message, after the reviewer's round 2 and the approval of the design.

**Applied in the design's revision 2** (`K2_DESIGN_RESPONSE_r2.md`), together with round 2's R2-1 to R2-4 and the second
reviewer's preparation (F1 to F5): the draft and the prose now carry them, so the build pastes them as they stand. The
maintainer's ruling on types (no union alias; the exact type written out, `K_ARC_DECISIONS.md` 92) is in too: the moved
core's header differs from `jets`' in its `value` annotation only (§2's comparison expects that, the body identical).
