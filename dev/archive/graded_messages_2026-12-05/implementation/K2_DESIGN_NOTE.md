# K2 design note: `backend/packing.py`

Implementer, 2026-12-01, on `graded-messages` at `6229d101` (K1 squashed; the tree clean).

**Revision 1** (after `K2_DESIGN_REVIEW_r1.md` and the orchestrator's rulings; answers in `K2_DESIGN_RESPONSE_r1.md`):
O1 to O5 ruled and folded in (§9); the first parameters are `vectors` (`pack_vectors`, `check_vectors`), `sample`
(the data checkers' second), `y` and `full_weight` (§2.3); the checkers and `pack_vectors` require array members (a
`TypeError` otherwise, finding 2); `check_probe_data` states that it is `y`'s checker and no checker is exact for `z`,
`r`, `c` (finding 3); D1 is the rule of the sampling layer (ruled) and `affine_jet`'s mixed forms become a `TypeError`
in K2 (ruled); the union alias's case is recounted (17 lasting users, the steps take `RaggedOrPacked`; finding 1) and
the design assumes no alias until the maintainer answers; §4's table gains the core's mode-leading acceptance (K3) and
keeps the block weight's two statements on K5's list; P19's upgrade-note list (§7); the minor findings (response).

**Revision 2** (after `K2_DESIGN_REVIEW_r2.md`; written by the builder, who builds from it; answers in
`K2_DESIGN_RESPONSE_r2.md`): **a number is a 0-d array wherever the member test stands** (R2-1: the library's own `z` of
apply and entries at `W = ()` is a numpy scalar, which revision 1 refused); `affine_jet` refuses a mode that is neither
an array nor a number with a `TypeError` (R2-2); §5.4's two phrases (R2-3); §4's row for the engine's reading of `C`
(R2-4); and the builder's points as the orchestrator ruled them (`K2_BUILD_NOTES.md` §7): one private form reader
`_form`, so that each caller raises its own message (B1); no mode a `ValueError` in the checkers (B2); the messages and
`Raises` lists (B3 to B5); two private `typ.Any`s tightened (B7); `affine_jet`'s numpydoc type lines (B8). Then the
second reviewer's preparation, F1 to F5 (a relative role to the moved packer; the data checkers read their sample as its
checker does, D16; `pack_index`'s own message for an uneven list; a number exactly numeric, D15; unpacking no mode
refused, D17; `xcat` and a `range`, D18), and the maintainer's ruling on types (O6 closed: no alias, the exact type
written out, §5.4; the moved core's `value` annotated, the one difference of its header, §4).

Plan phase: nothing under
`t3toolbox/`, `tests/`, `docs/` or `examples/` is changed. Sources: `PACKING_PLAN.md` §1, §2.2, §3.1, §3.3, §4.1, §7
(K2, K3), §8, §12-§14; `PACKING_PLAN_NOTES.md` §3, §4; `K_ARC_DECISIONS.md` (29, 43, 53, 64, 78, the maintainer's
instructions); `K1_part5_PLAN.md` §4-§5; `K_BRIEF.md`. Working files: `implementation/k2/`. Scratch:
`scratchpad/k2_implementer/` (a prototype tree, `proto/`, and the Sphinx trial; both deleted at the end of the phase).

**Library methods traced first** (the maintainer's instruction): `TuckerTensorTrain.probe`
(`tucker_tensor_train.py:3660`) → `jets.check_sample` (`backend/jets.py:1703`, through `_require_input_jets`) and
`probing.t3_probe` (`backend/probing.py:46`) → `sampling_variables.sampling_variables` (`:1752`: `_closure_facts`,
the uniform packing by `ut3_operations.pack_if_ragged` at `:1956`, `_read_setting`, `_check_stacks`, `_check_y` /
`_check_full_weight` / `_check_block_weight` at `:1962-1972`, the cast and the uniform masks, the rows);
`TuckerTensorTrain.entries` (`:3458`, through `_as_index` and `check_sample('entries', ...)` to `entries.t3_entries`);
`t3svd` (`:4218` → the safety check → `backend/t3_svd.t3svd`); `__add__` (`:1949` → `t3_linalg`); the uniform
frontend's `probe` (`uniform_tucker_tensor_train.py:450`, its `_check_sample` at `:53` branching on `is_packed`) →
`ut3_sampling.ut3_probe` (`backend/ut3_sampling.py`, the `Vectors` union at `:71`, the mirror at `:77-79`) → the
engine. Then whole: `ut3_operations.py` (`pack_vectors` `:128`, `unpack_vectors` `:179`, `is_packed` `:191`,
`pack_if_ragged` `:200`), `jets.py`'s checkers (`:1669-2000`) and its private readers (`_read_block_weight` `:335`,
`_read_full_weight` `:375`, `_probe_pairs` `:398`), `backend/fitting.py` (the batch, `check` `:191`, `_stack_of_frame`
`:346`, `_y_metric_y_terms` `:358`, `_check_data_space` `:429`), `uniform_fitting.py`, `common.py`
(`NDArray` `:75`, `CarryType` `:132`, `xcat`/`xappend`/`xprepend` `:362-430`), `contractions._read_order` (`:539`),
`tests/test_jets.py` `TestCheckers` (`:569-913`), `tests/test_import_graph.py`, and the K1 tools named below.

---

## 0. Summary

K2 adds `backend/packing.py`: the form reader `form_of`, the packers and unpackers (`pack_vectors`, `unpack_vectors`,
`pack_index`, `unpack_index`), and the checkers of the ragged form on plain arguments (`check_vectors`,
`check_index`, `check_probe_data`, `check_apply_data`, `check_entries_data`, and (ruled) three full-weight
checkers); `sampling_variables.frame_stack_shape` (the private `_stack_of_frame` of `backend/fitting.py`, made public
beside `frame_shape`); `common.RaggedOrPacked` on the plan's five functions. Additive in behaviour: no caller of the old
names changes, nothing in the library calls the new checkers, and the suite changes only by the new tests and three
recorded edits (§6.2). Every text is written (`k2/prose_edits.md`; the module itself, texts and code, is
`k2/packing_draft.py`, run on a prototype: its doctests pass, and the rule table agrees with the engine, §6.1).

**Where the plan does not fit today's tree** (each measured):

1. **One data checker cannot serve `y`, a residual and a full weight** (decision 29): `y` is exact on `W`, a full
   weight may be 1 there. The plan's `check_probe_data(value, ...)` is `y`'s checker; the full weight needs its own
   (§3, D1).
2. **The plan's parenthesis "`xcat`, `xappend`, `xprepend` (whose empty-sequence branches return tuples)" is true
   for `xappend` and `xprepend` only.** `xcat`'s empty branches return the other argument as given
   (`common.py:379-382`: `xcat([a], [])` is the list `[a]`, measured). And `affine_jet` with no direction returns `ww`
   as given (`jets.py`, `if m == 0: return ww`), a list for a list, documented ("it returns ``ww`` as it is") and
   pinned by `tests/test_sampling_definitions.py:2175` (`assertIs(self.ww, jets.affine_jet(self.ww))`, `self.ww` a
   list). Under `RaggedOrPacked` (a tuple or an array, and the plan's "the sequence branch returns a tuple") both
   return `tuple(...)` for a sequence: two one-line changes of behaviour, one test assertion changed (§2.4, D11).
3. **`pack_vectors` and `unpack_vectors` cannot simply be "moved" in an additive slice:** 37 code references and 33
   texts reach them through `ut3_operations` today (`k2/sites_6229d101.md` §A: 30 calls, 7 imports, 19 texts of
   `pack_vectors`; 8 calls, 14 texts of `unpack_vectors`). The move is the definitions; `ut3_operations` re-exports
   the two names until K5 deletes them with `is_packed` and `pack_if_ragged` (§4, decision 5).
4. **`unpack_vectors` is silently wrong on a size list of another length, or a size above `N`** (`ut3_operations.py:185-
   188`: it slices `len(unpacking_shape)` modes, and `[:n]` past `N` returns `N`); **`pack_vectors` of an empty
   sequence returns `np.array(())`**, of an array fails with numpy's "truth value of an array is ambiguous", and of an
   `N` below a width with numpy's "index can't contain negative values". The new functions refuse each, by name
   (D6, D7). Through the re-export the old names get the same refusals; no test relies on the old behaviour (the one
   message a test matches, "every vector must have the stack shape of the first", is kept verbatim, D3).
5. **"The extension is not in the local environment"** (§7, K2) no longer holds: `sphinx-autoapi` 3.8.0 is installed
   in the `t3toolbox` environment, so the trial ran locally (§5.3).
6. **The plan's one exception rule is new for the checkers.** The old checkers raise a `ValueError` for a wrong
   container (`check_sample`'s "ww must be a tuple or a list", `_check_against_z`'s "is one array"); the metrics, the
   engine's block weight and §4.1's frontend raise a `TypeError` (ruling 53 left the rule open for K3 or K7). The new
   module adopts the `TypeError` (D1); the old checkers keep theirs until K3 deletes them.

**The five decisions K1 handed to K2** (each in its section, with the reasoning):

| | recommendation |
|---|---|
| 1. the full weight's public checker | **ruled: accepted.** Three, `check_{probe,apply,entries}_full_weight`; no checker for an object with `K`; no public block-weight checker (§12.3 still holds) |
| 2. where the rule lives | **ruled: accepted.** Move the rule core `jets._check_against_z` into `packing` now (verbatim, no message changes): from K2 the checkers old and new and the oracle state it once; the engine's second statement goes in K5; the block weight's rule stays in `jets` |
| 3. `RaggedOrPacked` | as ruled, in `common.py` after `NDArray`, in `__all__`; on the five functions; Sphinx builds clean with it under `-W` (trial: 0 warnings, §5.3); a docstring literal, its first line without a colon |
| 4. the union alias (the maintainer's) | **ruled by him: none** (§5.4; the union written out). The case put: worth a name: about 17 lasting users (the batch, the engine, three privates), where a `TypeVar` cannot go; `typ.Union[typ.Sequence[NDArray], NDArray]`; name candidates in §5.4, recommended `RaggedOrPackedUnion`. Until he answers K2 assumes no alias (ruled) |
| 5. the eight texts | **ruled (O4): accepted.** The six of `jets` name `backend.packing.unpack_vectors`; `ut3_operations` keeps the name as a re-export until K5; the translation's two calls are positional and stay until K5 or P17 |

---

## 1. What K2 adds and changes, file by file

| file | what |
|---|---|
| `backend/packing.py` (new) | the module: `form_of`; `pack_vectors`, `unpack_vectors`, `pack_index`, `unpack_index`; the eight checkers; the private rule core `_check_against_z`, moved from `jets`; private helpers `_form`, `_given`, `_is_member`, `_read_int`, `_read_sizes`, `_read_shape`, `_read_stack`, `_index_member`, `_require_index_members`, `_require_input_jets` (a copy of `jets`' with `TypeError`s for containers and non-array members, §4), `_require_ragged_sample`, `_check_data`. Imports `common` and `contractions` only. |
| `backend/common.py` | `RaggedOrPacked` (after `NDArray`, in `__all__`); `xcat`, `xappend`, `xprepend` annotated with it; `xcat`'s sequence branch returns `tuple(x) + tuple(y)` always. |
| `backend/jets.py` | imports `packing`; `_check_against_z` deleted (moved), its one call repointed; `affine_jet` and `probe_data_metric` annotated; `affine_jet`'s `m == 0` returns a tuple for a sequence, and a direction in the other form than `ww`, or a mode that is neither an array nor a number, is a `TypeError` (a count or a shape still a `ValueError`; R2-2); the six texts and two doctest imports name `packing`. |
| `backend/fitting.py` | imports `packing`; `_check_data_space` calls `packing._check_against_z`; `_stack_of_frame` deleted, its call is `sampling_variables.frame_stack_shape`; three texts. |
| `backend/sampling_variables.py` | `frame_stack_shape` after `frame_shape`, in `__all__`. |
| `backend/ut3_operations.py` | the two definitions replaced by a re-export of `packing`'s; the module docstring. |
| `backend/uniform_fitting.py` | two texts name `packing.pack_vectors`. |
| `tests/test_packing.py` (new) | §6.1. |
| `tests/test_import_graph.py`, `tests/test_jets.py`, `tests/test_sampling_definitions.py`, `tests/test_dispatch.py`, `tests/test_jax_absent.py` | §6.2. |

The exact texts: `k2/prose_edits.md`. The exact code: `k2/packing_draft.py` and `k2/proto_code_diff.txt` (the
prototype's diff against `6229d101` for the five existing modules; made by `k2/proto_edit.py` on a scratch copy; the
build writes the code by hand from the note, not by that script, whose `affine_jet` and `xcat` edits are the note's
and whose texts are not).

---

## 2. The module

### 2.1 What each function checks, raises and guarantees

**The rule of errors (D1, ruled for the whole sampling layer).** A wrong container is a `TypeError`: a packed array
where the ragged form is due (the checkers, the packers) or a tuple or a list where one array is due (the unpackers);
**any object that is neither a numpy or jax array nor a number where one array is due** (a member of the input jets
or of a probe object; an apply or entries `y` or full weight; finding 2: an object whose `.shape` attribute is not its
array's is refused, since numpy reads `np.shape` off that attribute). **A number** (a Python number,
`numbers.Number`, or a numpy numeric or boolean scalar, `np.number`, `np.bool_`) **is a 0-d array** (R2-1 of round
2): it passes or fails by its shape like any 0-d array, so the `z` of one sample of apply or entries, which the library
returns as a numpy scalar, passes its data checker, and a number as an input-jet member fails by its axis count (a
`ValueError`, as the old checker said); an `N`, `len_P`, mode size or `stack_shape` that is not an integer, a tuple or a
list of integers. Index members are exempt: ints and lists are legal there (ruling 4). A wrong count, shape, size or
dtype is a `ValueError`. A jet shape is read by `contractions._read_order` (a `TypeError` for a non-tuple or non-integer
entry, a `ValueError` for a negative one), as everywhere. The old checkers (`jets.check_sample`, `check_data`,
`_check_against_z`'s container branches) raise a `ValueError` for a container and keep it until K3 deletes them.

**Every function that takes a per-mode object reads its form with one private reader** (B1, ruled), `_form(value)`:
`'ragged'` for a tuple or a list, `'packed'` for a numpy or jax array, `None` for anything else. Each caller raises its
own message, naming its own argument and ending with what it got (`got one array (packed)`, `got a tuple (ragged)`,
`got a generator`); `form_of` raises its own `TypeError` only for a caller who calls it. A user who called
`check_vectors` never reads about `form_of`.

| function | refuses | guarantees |
|---|---|---|
| `form_of(value)` | anything but a tuple, a list or a numpy or jax array (`TypeError`, its own message): a generator, a Python or numpy scalar, `None`, a string, a dict, any other object (a `PackedVectors` from K4) | `'ragged'` or `'packed'`, from the container alone (a 0-d array is packed; an empty tuple ragged); a traced array is packed |
| `pack_vectors(vectors, N=None, len_P=0)` | anything but a tuple or a list (`TypeError`; an array: packed already); a member that is neither an array nor a number (`TypeError`); `N`, `len_P` not integers (`TypeError`); no mode, `len_P < 0`, a member with fewer than `len_P + 1` axes (a number among them: it has no edge), members whose axes between the jets and the edge disagree (the old message, verbatim), `N` below a width (`ValueError`) | a new array `(d,)+F_in+lead+(N,)`, `F_in` the largest jet sizes; every slot beyond a mode's jet sizes or width exactly zero; the dtype the members promote to; numpy, or jax if a member is jax; under `jit` with `N` and `len_P` static |
| `unpack_vectors(packed, mode_sizes)` | anything but one array (`TypeError`; a tuple or a list: ragged already); `mode_sizes` not a sequence of integers (`TypeError`); fewer than two axes, `len(mode_sizes) != d`, a size outside `[0, N]` (`ValueError`) | `packed[i, ..., :N_i]` per mode; the padding not read; views on numpy, new arrays on jax |
| `pack_index(index)` | anything but a tuple or a list (`TypeError`; an array: packed already); no mode, a member not of an integer dtype, members of different shapes (`ValueError`; no broadcasting) | a new `(d,)+W` integer array; a member may be an array, an int or a nested list (ruling 4: "a list of integers and a list of lists both work"); jax if a member is jax |
| `unpack_index(index)` | anything but one array (`TypeError`); a 0-d or non-integer array (`ValueError`) | `tuple(index[i] for i in range(d))`; views on numpy |
| `check_vectors(vectors, order, shape)` | as `jets.check_sample` for probe and apply (`_require_input_jets`, the same words with `vectors` for `ww`), but anything other than a tuple or a list (a packed array included), a member that is neither an array nor a number, and a `shape` that is not a tuple or a list are `TypeError`s; a `shape` with no mode a `ValueError` (B2) | returns `None`; values not read |
| `check_index(index, shape)` | anything but a tuple or a list (`TypeError`, a single array naming `tuple(index)`); a `shape` with no mode, the count, the dtype, members of different shapes (`ValueError`) | returns `None`; values not read (a range is the engine's, as today) |
| `check_{probe,apply}_data(y, sample, order, stack_shape=())`, `check_entries_data(y, index, stack_shape=())` | a packed sample or index (`TypeError`: for probe its widths are lost; for apply and entries only `W` is read, which survives packing, so there it is the module's one-form rule, and the docstrings say so); a probe `y` not a tuple or a list, a probe mode or an apply/entries `y` that is neither an array nor a number, a `stack_shape` that is not a tuple or a list of integers (`TypeError`); an empty sample, a probe `y` of another count than the sample's (`ValueError`); then the rule (`_check_against_z`, `size_one=('C',)`) | `None` |
| `check_{probe,apply}_full_weight(full_weight, sample, order, stack_shape=())`, `check_entries_full_weight(full_weight, index, stack_shape=())` | the same, the rule with `size_one=('W', 'C')` | `None` |

**`unpack(pack(v))`** (plan §1.1): exactly `v` for every per-mode object packed with `len_P = 0` (`y`, a full weight,
`z`, `r`, `c`) and for the index; for input jets with `len_P > 0` whose jet sizes differ by mode, each mode comes back
with the largest jet sizes, its own coefficients in the leading slots and zeros after (the same polynomial). The
tests check both statements (§6.1).

### 2.2 Messages

The checkers' messages name what is wrong in the terms of their own parameters (`vectors[2] has the mode size 9;
expected N_2 = 6`; `shape is a tuple or a list of integers`; `the data y of the probe kind (mode 0) has shape ...`),
without a function prefix (D2). One exception, kept on purpose: a bad jet shape is reported by the library's one
reader of jet shapes, `contractions._read_order`, whose message names its caller (`check_vectors: order is the jet
shape, ...`) as it does everywhere in the library; a second wording for the one argument would be worse. The packers,
the unpackers and `form_of` prefix their own name, as `pack_vectors` does today. Where a row of the old rejection
tables exists, the new message keeps the old words (the tests of §6.1 match them), the type aside.

### 2.3 The names of the arguments (O3, ruled)

**One object, one name, in the module.** `pack_vectors(vectors, ...)` and `check_vectors(vectors, order, shape)` keep
the plan's `vectors` (it is in their names, and the packer serves `y` and a full weight too). Where a checker takes the
sample to read `W` and the widths off it, the argument is `sample` (as in the engine and the batch); the entries
checkers' is `index`. The checked object is named for what it is: `y` in `check_*_data`, `full_weight` in
`check_*_full_weight`. The tuple of mode sizes keeps the plan's two words, `shape` in the checkers (the target
tensor's shape) and `mode_sizes` in `unpack_vectors` (what a packed object was packed from); the module docstring says
once that they are the same tuple seen from two sides.

---

## 3. Decision 1: the full weight's public checker

**The problem.** `y` and a full weight have different rules on `W` (§2.2 of the plan: `y` exact on `W`; a full weight
1 or full there). One checker cannot read which an argument is: an `F + (1,) + C + (N_i,)` array is a legal full
weight and an illegal `y` (one sample's data passed against many). A flag (`size_one=`) would be a switch, G3.

**Who needs a ragged full-weight checker.** The checkers of this module exist for what packing destroys (G1: the
widths). A probe full weight is packed, so its widths are lost and only a ragged checker can see a mode of the wrong
width; this alone justifies `check_probe_full_weight`. Apply and entries full weights are never packed (no edge): the
engine checks them exactly on both layers, so the G1 argument does not reach them. Two other arguments do: the batch's
`check` is composed of these checkers from K3 (plan §3.1) and needs one for each kind's full weight (today it calls
`jets._check_of_type_of_z(..., size_one=('W', 'C'))`, a private of another module); and a user preparing data before a
tensor exists checks the weight with the data, for every kind alike. So **three**, `check_probe_full_weight(full_weight,
sample, order, stack_shape=())`, `check_apply_full_weight(...)`, `check_entries_full_weight(full_weight, index,
stack_shape=())`, the signatures of the data checkers. They cost one line each over `_check_data` (§1).

**`z`, `r`, `c`, and objects with a stack of directions `K`** (`Jp`, a stack of residuals): no public checker (ruled).
Not because a user never makes them (a custom loss computes `c` itself, plan §4.1) but because the engine checks them
exactly where it takes them (a held `c` or `Jp` by `_check_form`, on every call). `check_probe_data` is `y`'s checker
and lets a `C` axis be 1, so it would be looser than the engine for them (measured by the reviewer: a `c` with a `C`
of 1 passes it and `probe_corewise_transpose` refuses it); its docstring says so plainly (prose §1, finding 3).

**The block weight: still no public checker** (§12.3). After K1 its rule has two private statements
(`sampling_variables._check_block_weight`, `jets._read_block_weight`), but the reason of §12.3 stands: a block weight
has no forms and no edge, so nothing about it is lost by packing, and the engine, the metrics and the batch's `check`
check its exact shape on every call, on both layers. A public checker would add a name and catch nothing earlier.

## 4. Decision 2: where the rule lives, and what moves, slice by slice

**Today** the rule of `y` and the full weight is stated in three places, the dense reference aside (exempt, and
independent on purpose): the engine (`_data_space_arrays`, `_check_y`, `_check_full_weight`,
`sampling_variables.py:1177-1258`, messages prefixed `sampling_variables:`, matched by tests), `jets._check_against_z`
(`:1833`, for `check_data`, the batch's `check` and the oracle's sums through `fitting._check_data_space`), and, for a
looser rule that does not know `W` from `K` and `C`, `jets._read_full_weight` (the metric's; not the same rule, stays).
`packing` may not import `jets` (plan §3.1; `jets` will import `packing`), so K2's checkers either state the rule a
fourth time or take the core.

**Recommended: the core moves in K2.** `_check_against_z` moves verbatim into `packing` (its body and its messages
unchanged; its docstring names its new callers, prose §2.4); `jets._check_of_type_of_z` and `fitting._check_data_space`
call `packing._check_against_z`. The new public checkers do their own container and count checks first (they are
ragged only, and the core's count message offers "one array whose first axis is the mode", which they refuse) and
then call the core for the shapes and the modes' pattern. From K2 the old checkers, the new ones, the batch and the
oracle state the rule once; the engine's statement is the one other. Cost in K2: `jets` and `fitting` import
`packing` (the import-graph pin of `jets` changes, §6.2); about 70 lines leave `jets`. No message, exception type or
behaviour of an existing function changes (the 1,308-case table of K1 and the 172 cases of §6.1 run on the prototype
agree). Why not leave it in `jets` until K3: then K2's checkers are a third full statement of the rule for one slice,
with their own messages to keep in step; the move is mechanical now and the same move later.

**What "verbatim" means** (with the maintainer's ruling on types, §5.4): the body byte for byte, so every message and
verdict; the docstring replaced by prose §2.4's text; and **one permitted difference in the header**, the `value`
annotation, from `typ.Any` to its exact type, `typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]`, which puts
`value` in a blank-line group of its own (its comment re-split to fit): a comparison of the headers (the reviewers' and
the build's) expects exactly the lines of `value` and that blank line to differ, and the bodies to be identical.

**The engine's statement stays until K5.** Making the engine call the core changes its messages (prefix, wording) and
its tests; K5 rewrites the engine's reading of the forms anyway (it then reads ragged objects on a ragged frame and
packed ones on a uniform frame, `_data_space_arrays` with them). The block weight's rule stays in `jets`
(`_read_block_weight`): it is the metric's (it defines the block shape), it has nothing to do with packing, and the
engine may call it in K5 (the engine imports `jets` already).

**What moves, is duplicated, stays** (nothing ragged imports a uniform module; a "re-export" is one name, one body):

| | K2 | K3 | K4 | K5 |
|---|---|---|---|---|
| `pack_vectors`, `unpack_vectors` | defined in `packing`; `ut3_operations` re-exports both (no new code or text names the old path from K2 on; autoapi does not document a re-export, so a `:py:` role to the old path resolves to nothing, silently: the build greps that none is left) | the ragged layer refuses an array, naming `packing.unpack_vectors` | `PackedVectors.pack`/`unpack` call them | the re-exports go with `is_packed` and `pack_if_ragged`; their callers (`ut3_sampling` `:79`, `:190`; `utv_sampling` `:53`; the translation `t3toolbox/optimizers.py:222`, `:243` unless P17 is first; 23 test files' calls) are repointed or deleted |
| `pack_index`, `unpack_index` | new | `pack_batch`'s `pack_index` branch (plan §7 K3) | the uniform frontend's `entries` | the engine refuses a tuple index on a uniform frame |
| the rule core `_check_against_z` | moved to `packing`, verbatim (the body; the `value` annotation exact, §4 above) | its callers: the new checkers, the batch's `check` (composed of them), the oracle. **Its acceptance of a probe object as one array with the mode axis first** (against the module's definition; the new checkers refuse it before the core, but the batch's `check` and the oracle reach it) **ends here**, when the ragged layer stops accepting a mode-leading array and the oracle's uniform path passes a packed object whole | | the engine's `_check_y`, `_check_full_weight` replaced by it (messages change) |
| `jets._require_input_jets` | stays; `packing` has its own copy with `TypeError`s (one slice of duplication, 30 lines; sharing it would change `check_sample`'s exception types) | deleted with `check_sample` | | |
| `check_sample`, `check_data`, `_check_of_type_of_z` | stay | deleted; the frontend's ~30 calls (`k2/sites_6229d101.md` §C: `tucker_tensor_train.py` 15, `manifold.py` 6, `uniform_tucker_tensor_train.py` 1) and the batch's `check` use the new checkers | | |
| the block weight's rule (`jets._read_block_weight`, `sampling_variables._check_block_weight`) | both stay | the batch's `check` keeps `_read_block_weight` | | **on K5's list:** the two statements become one (the engine's may call `_read_block_weight`) |
| `_stack_of_frame` | becomes `sampling_variables.frame_stack_shape` | | | |
| the engine's own reading of `C` (`_read_setting`, `sampling_variables.py:1075`, `np.shape(D[0])[:-2]`: a slice on the uniform layout) | stays, a second statement beside `frame_stack_shape` | | | ends with K5's shape reads (the engine reads `C` with `frame_stack_shape`) |
| `ut3_sampling.Vectors` | stays | | | goes (plan §3.3) |
| `affine_jet`'s exception for mixed forms | a `TypeError` (D1, ruled) | | | |

**The import graph after K2** (by the prototype; `tests/test_import_graph.py` pins the starred rows):
`packing` → {`common`, `contractions`}\*; `jets` → {`common`, `contractions`, `packing`}\* (was without `packing`);
`fitting` gains `packing`; `ut3_operations` gains `packing`; `data_preparation` unchanged ({`common`, `jets`,
`ut3_operations`}\*: it imports a uniform module for `ut3_unscale_coordinates`, K5/K6's); the engine unchanged (it
imports `ut3_operations` for `pack_if_ragged` until K5). Acyclic (`contractions` imports `common` only).

---

## 5. `RaggedOrPacked`, and the union alias

### 5.1 The definition and its place

`RaggedOrPacked = typ.TypeVar('RaggedOrPacked', typ.Tuple[NDArray, ...], NDArray)`, in `common.py` right after
`NDArray` (it needs it, including jax's `Union` form), with a docstring literal (prose §2.1; rendered on the API
page, §5.3), and in `common.__all__`,
so `from t3toolbox.backend.common import *` (the backend's idiom) gives it. It is defined on both Python floors:
a constrained `TypeVar` whose constraint is itself a `Union` is accepted at run time (checked on 3.11 with jax; the
floor environment is run in the gate, §7). `CarryType` (`:132`) is the other `TypeVar`; it stays where it is.

### 5.2 The five functions, and what each does with a list

| function | today | after |
|---|---|---|
| `xcat(x, y)` | `Union[NDArray, Sequence]` both, return `Union[NDArray, Tuple]`; two lists give a tuple unless one is empty, when the other comes back as given | `RaggedOrPacked` all three; a sequence branch always returns `tuple(x) + tuple(y)`; mixed forms a `TypeError` (today's code) |
| `xappend(S, x)` | the same annotations | `S` and the return `RaggedOrPacked`, `x: NDArray`; the code is unchanged (it returns tuples) |
| `xprepend(x, S)` | the same | the same |
| `affine_jet(ww, *directions)` | `Union[Sequence[NDArray], NDArray]`; a list in gives a tuple, but with no direction `ww` as given | `RaggedOrPacked` all three; with no direction `tuple(ww)` for a sequence, the array itself when packed; a direction in the other form than `ww` a `TypeError` (ruled; today a `ValueError`), a count or a shape a `ValueError` |
| `probe_data_metric(order, r, block_weight, full_weight, minibatch_scale)` | `r`, `full_weight`, the return `typ.Any` | `r`, the return `RaggedOrPacked`, `full_weight` `Optional[RaggedOrPacked]`: a list in gives a tuple (today's); a packed `r` with a tuple full weight a `TypeError` (today's) |

Their callers (`k2/sites_6229d101.md` §D): `xcat`/`xprepend`/`xappend` in `t3_orthogonalization.py:384-421` and the
engine's `_with_end` (`:1402`); none passes an empty list, so none sees the change of `xcat`. `affine_jet` with `ww`
alone: in the tests, `tests/test_sampling_definitions.py:2175` (a list: the assertion changes), `:2190` (an array:
unchanged) and `tests/test_engine_data_space.py:91` (wraps the result in `list(...)`: unchanged). Three `typ.Any`s go (`probe_data_metric`'s).

### 5.3 The Sphinx trial

Run on a scratch copy (`git archive 6229d101` of `docs/`, `t3toolbox/`, `pyproject.toml`), with `RaggedOrPacked` in
`common.py` (with a docstring literal after it), the five functions annotated with it, a placeholder union alias
beside it (`EitherForm = typ.Union[typ.Sequence[NDArray], NDArray]`, also with a docstring), and a stub
`backend/packing.py` (four of its signatures, `typ.Literal` return included, and a `:py:data:` cross-reference to
`RaggedOrPacked`): `python -m sphinx -W --keep-going -b html`, the gate's command. **Exit 0, no warning, no error**
(14 min 43 s; 0.6 GB resident). What renders:

- the signatures show the source verbatim (the house's `verbatim_signature`), `x: RaggedOrPacked`, `ww:
  RaggedOrPacked`, `-> typ.Literal['ragged', 'packed']`; the summary lines show `xcat(x, y)`;
- `common`'s page lists `RaggedOrPacked` and the alias under "Attributes", each with its docstring; no value is shown;
- the cross-reference `:py:data:`~t3toolbox.backend.common.RaggedOrPacked`` resolves to that entry (a link);
- the new module gets its pages from autoapi's own toctree (`docs/api_reference.rst` includes `autoapi/t3toolbox/index`
  whole), so no `toctree` warning; naming it in the reference's prose list is P19's (K0's decision 14).

**One trap found:** napoleon reads the first line of an attribute's docstring as `Type : description` when it has a
colon ("A per-site object in one of its two forms: a tuple ..." rendered as "Type : A per-site object in one of its
two forms"). So the docstring's first sentence has no colon (prose §2.1). **The fallback of the plan (a `Union` alias
with the contract in the comment) is not needed:** the `TypeVar` builds clean. CI's Sphinx job is the same command on
`docs/requirements.txt`; the build after K2's push is its confirmation.

### 5.4 The union alias: ruled, none (the maintainer, `K_ARC_DECISIONS.md` 92)

**The question** (O6): a second, plain name for objects held in either form, returned in neither (the batch's
`sample`, `y`, `full_weight`; the engine's and `computed_names`' arguments; private checkers' `value`), where the
`TypeVar` cannot go (a dataclass field cannot carry one; a `TypeVar` used once in a signature says nothing). The count
put to him (K1's 67 `typ.Any`s, `k2/sites_6229d101.md` §E): **17 would have taken an alias** (the batch's 6, the
engine's 9 with `computed_names` and its three checkers, `_check_data_space`'s and the moved core's `value`); **24
take `RaggedOrPacked`** (K2's 3, the steps' 15, six privates in co-varying pairs); 4 go with `check_data` in K3; 22
are not forms.

**His ruling:** "I lean towards option C. For the union, we can spell out the exact type in the function signature.
The reader will not need to go searching for the definition." So `RaggedOrPacked` is the one named type, and an
object merely held in either form is annotated with its exact type written out, `typ.Union[typ.Sequence[NDArray],
NDArray]` where that is true of it. Where it is not, the true type: the moved core's `value` and `_check_data`'s also
take a number (a 0-d array, R2-1), `typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]`; the ragged entries
index, whose members may be ints or lists, is `typ.Sequence[NDArray]` with its shape comment saying so on the public
signatures (`pack_index`, `check_index`) and `typ.Union[NDArray, int, typ.Sequence]` per member in `_index_member`.

**What K2 does with it:** the signatures K2 writes or changes (`form_of`; the moved core; `_check_data`); nothing else.
The batch's fields and the engine's signatures are left to the slice that next rewrites each (K3 and K4 the batch's,
K5 the engine's and the steps'); the rest is the maintainer's audit after K7.

---

## 6. The tests

### 6.1 `tests/test_packing.py` (new), and what each is checked against

No test compares a packing function with itself or with a helper that calls it. The oracles are index loops, the old
checkers' rejection tables (rows written out, each with its expected type and words), and the engine on a ragged frame
(an independent statement of the rule until K5).

- **`TestFormOf`**: every container the library meets: a tuple, a list, an empty tuple, a `NamedTuple` (ragged);
  numpy arrays of ranks 0, 1, 3 and a jax array (packed); a traced array inside `jax.jit` (packed); a generator, a
  Python int and float, `np.float64(1.0)`, `None`, a string, a dict, an object with a `shape` attribute (`TypeError`).
- **`TestNeitherForm`** (B1): an object that is neither form (`None`, a generator, a number, a dict, a `range`) to
  every public function that takes a per-mode object (the packers and unpackers; `check_vectors`, `check_index`; each
  data and full-weight checker for its checked object and for its sample or index): a `TypeError` whose message is
  the function's own (no `form_of` in it), ending with what it got; `form_of` itself keeps its own.
- **`TestPackVectors`** against an index loop (a zero array filled mode by mode, slot by slot): `len_P` 0, 1, 2 with
  jet sizes that differ by mode; `N` default and larger; `d = 1`; `W = ()`; a `C` axis; float32 with float64 (the
  promoted dtype); every padded slot exactly zero (checked separately from the equality: a mutant padding with ones
  must fail); a new array (writing into the result leaves the input unchanged); jax in, jax out; under `jax.jit` with
  `N`, `len_P` static. Refusals: each row of §2.1 with its type and words, the old message of the lead kept;
  a member that is neither an array nor a number (an object with a `.shape` attribute of its own, finding 2; a nested
  list) a `TypeError`; a number as a member (a Python float, `np.float64`) a `ValueError`, its axis count (it has no
  edge).
- **`TestUnpackVectors`**: against loops (`packed[i, ..., :N_i]`); `unpack(pack(v)) == v` exactly at `len_P = 0` for
  ragged objects with `F`, `W`, `C`; at `len_P > 0` the slices equal `v` and the extra slots zero (§2.1); `N_i = 0`;
  views on numpy (`np.shares_memory`); jax and `jit`; the refusals, a packed array of no mode among them (D17).
- **`TestPackIndex`**: against `np.stack`; a tuple of arrays, a list of ints (`W = ()`), a list of lists,
  `np.nonzero(...)`, jax members, int32 and int64; `unpack_index(pack_index(i))` equal member by member; the refusals
  (an array; members `(2,)` and `(1,)`, which numpy would broadcast; a float member; a bool member; empty; a nested
  list of uneven lengths, `pack_index`'s own `ValueError` on both numpy generations, F3); `unpack_index` of no mode.
- **`TestCheckVectors`**: `test_jets.TestCheckers.test_check_sample_passes_every_good_sample` and
  `..._raises_on_each_wrong_form_of_the_input_jets` (`tests/test_jets.py:605-645`) as tables run through
  `check_vectors`: every pass row passes; every refusal row raises with the old words, a `ValueError` but for two rows
  that become `TypeError`s (the packed array, the nested member; the reviewer's `k2_old_vs_new.py` counts 8 rows that
  change type across the old tables and 3 reversed by design, each to be listed in the test; the old row of a Python
  float member stays a `ValueError`, a number being a 0-d array: measured, revision 2), with the words now naming
  `vectors`; the trap of a forgotten jet shape passes (`:647`); a bad jet shape (`:669`); a member that is neither an
  array nor a number (an object with its own `.shape`) a `TypeError`; `shape` given as an array (`TypeError`); `shape
  = ()` (no mode, a `ValueError`, B2).
- **`TestCheckIndex`**: the old index table (`:660-667`) translated to the tuple: `tuple(index[:2])` (count),
  `np.asarray(3)` and `index` itself (`TypeError` naming `tuple(index)`), a float index (dtype), `(index, pp)`
  (count); `index.tolist()` now **passes** (a list of lists: the ruled change); new rows: members of shapes `(7,)` and
  `(1,)`; members of ranks 1 and 2; `shape = ()` (no mode, a `ValueError`, B2).
- **`TestCheckData`** and **`TestCheckFullWeight`**: the old tables of `check_data` (`:679-771`: passes, refusals,
  "larger than `z` where `z` is 1", the size-1 `C` rows) and of the batch's full-weight check (`:774-852`: the 19-row
  table of the deleted `check_weight` and the good-weights sweep), with the sample ragged (an entries index as
  `tuple(index)`), each row's verdict as recorded there, except: a mode-leading probe array is a `TypeError` (ragged
  only) where it passed or failed by shape; a tuple apply `y` a `TypeError`. Plus a packed sample refused, a count of
  modes other than the sample's, a mode given as a list, a mode or an apply `y` that is an object with its own
  `.shape` (finding 2), `stack_shape=2`; **the library's own `z` at `W = ()` passes each data checker of its kind**
  (`x.entries(np.array([1, 2, 3]))`, `x.apply(ww)` with one sample: numpy scalars; `x.probe(ww)` with one sample;
  R2-1), a number as a full weight for apply and entries at `W = C = ()` passes, a number where `W` is not `()` fails by
  shape (a `ValueError`), a numpy string scalar refused (a `TypeError`, D15); **a bad sample** to each data and
  full-weight checker (numbers as probe or apply sample members, a `ValueError`; members with a false `.shape`, a
  `TypeError`; an index member of floats, a `ValueError`), each message ending with the checker to run (D16; F2);
  and **the stated limit**: `check_probe_data` passes a `c` (of the type of `z`)
  whose `C` axis is 1, which the engine refuses as a held `c` (finding 3; a pin of the docstring's sentence).
- **`TestTheRuleAgreesWithTheEngine`**: the rule table of K1's tenth reviewer (`k1/reviewer_tools/r10_rule_table.py`:
  kinds probe at `()`, `(2,)`, `(1,)`, apply at `(2,)`, `(1, 1)`, entries; `C` of `()` and `(2,)`; `y` and the full
  weight; 172 cases) through the new checkers and the engine on a ragged frame: the same verdict and exception type
  for every case, and each the table's. Run on the prototype: **172 cases, PASS** (`k2/rule_table_packing.py`, the
  script form). In the suite it is written out as a table in the test (not an import of the dev tool).
- **`TestFrameStackShape`**: the four forms (ragged frame, ragged point, uniform frame, uniform point) for `C` of
  `()`, `(2,)`, `(2, 3)`, against the frontend object's own `stack_shape`; Python ints; the three bad structures
  `test_frame_shape` uses (`tests/test_least_squares_oracle.py:231`) raise.
- **`TestRaggedOrPacked`**: the joiners and `affine_jet` give a tuple for lists (both branches of `xcat` with an empty
  side; `affine_jet` with no direction), the array for arrays; mixed forms raise a `TypeError` (`xcat`, `xappend`,
  `xprepend`, `affine_jet` both ways); `affine_jet` with a mode of `ww` or of a direction that is a list a `TypeError`
  (R2-2; it was an `AttributeError`), with numbers as modes a jet of 0-d arrays (shape `(2,)`). (Behaviour, not
  annotations.)
- **`TestTheModule`**: every public function has an example (`>>> `), as `test_jets` asks of `jets`; `packing`'s
  imports are `common` and `contractions` (also pinned in the import graph); nothing in `t3toolbox/backend/` but
  `packing` defines or calls one of the module's checkers (§6.2's extension of `test_jets`' scan, or here).

### 6.2 Existing tests K2 edits

- `tests/test_import_graph.py:169`: `jets` → `{common, contractions, packing}`; a new assertion
  `GRAPH['t3toolbox.backend.packing'] == {common, contractions}`; the module docstring's bullet on `jets` says
  "and `packing`".
- `tests/test_jets.py:865` (`test_no_backend_module_calls_a_checker`): the names gain the eight checkers of
  `packing`, and `packing.py` joins the modules that define them (where nothing may call them). Today the test would
  pass without the edit (it does not know the names); the edit keeps "checkers, not guarantees" true of the new ones.
- `tests/test_sampling_definitions.py:2175`: `assertIs(self.ww, jets.affine_jet(self.ww))` becomes a tuple whose
  members are `self.ww`'s, each `assertIs` (D11). `:2201`: `assertRaisesRegex(ValueError, 'affine_jet: direction 0
  must be packed')` becomes a `TypeError` (ruled), and one row is added beside it for the other side (an array
  direction beside a ragged `ww`, a `TypeError`). R2-2 adds no edit of an existing test (no test reaches the old
  `AttributeError`); its rows are `test_packing`'s.
- `tests/test_dispatch.py`: one test, `test_packing_runs_under_jit` (the packers, the unpackers, `form_of` on a
  tracer, `jax` in → `jax` out; the checkers on tracers, a good input passing and a wrong one raising while traced),
  as `test_the_checkers_run_under_jit` (`:822`) does for the old ones.
- `tests/test_jax_absent.py`: the jets script (`:147`) imports `packing` and runs the packers (numpy out) and the
  checkers without jax.

Nothing else in the suite changes: the re-exported names are the same functions, with the old message a test matches.
Measured on the revised prototype: the touched files (`test_jets`, `test_import_graph`, `test_data_metric`,
`test_least_squares_oracle`, `test_oracle_data_space`, `test_sampling_uniform`, `test_sampling_definitions::
TestInputJets`) give **3 failed, 110 passed, 4,062 subtests**, the three failures exactly the three planned edits
(the `jets` import pin, `:2175`, `:2201`).

### 6.3 Mutations (in a scratch copy of `t3toolbox/` and `tests/`, `python -B`), each with the test that must catch it

`form_of` reads a list as packed; `pack_vectors` pads with ones; pads the jet axes on the right of `F_in`'s mode (wrong
side); takes `N = min(N_i)`; skips the lead check; returns a view (`np.asarray` of a single mode); `unpack_vectors`
slices `:N`; drops the length check; `pack_index` broadcasts its members (`np.broadcast_arrays` first); skips the dtype
check; `check_vectors` accepts a packed array (falls through to the shape checks); the data checkers read `W` before the
jet axes (`[:-1]` without `m`); `_check_data` puts `W` into `loose` for `y`; drops the modes' pattern check; reads the
count off `y` instead of the sample; `frame_stack_shape` slices `[1:-1]` on uniform; `xcat` returns `y` on an empty `x`;
`affine_jet` returns `ww` at `m = 0`; the array-member check dropped (in `_require_input_jets`, in `_check_data`, in
`pack_vectors`, each its own mutant); the member test back to arrays only (numbers refused: the library's `z` at `W =
()` must then fail `TestCheckData`); a caller's own form refusal replaced by `form_of` (`TestNeitherForm`); a data
checker reading `W` off its sample without the sample's checker (`TestCheckData`'s bad-sample rows, D16); `np.str_`
accepted as a number (D15); the no-mode check of `check_vectors` dropped; `affine_jet`'s mixed-form refusal back to a
`ValueError`; `affine_jet`'s member check dropped. Expected: each caught by the named class of §6.1; a survivor is
either a missing test (added) or argued equivalent with an experiment.

---

## 7. The order of the work, the gate and the evidence

1. `common.py` (the `TypeVar`, the joiners); `packing.py` from `k2/packing_draft.py` (pasted, not retyped);
   `sampling_variables.frame_stack_shape`; `jets` (the core removed, the import, the texts, the two annotations,
   `affine_jet`); `fitting`; `ut3_operations` (the re-export); `uniform_fitting`'s two texts. Module doctests of the
   seven modules.
2. `tests/test_packing.py`; the edits of §6.2; a targeted run of the touched test files (they are short).
3. The scan `k2/k2_sites.py` rerun on the built tree: §A unchanged but for the moved definitions, §B the six `jets`
   texts gone, §C `_check_against_z` and `_stack_of_frame` at their new homes; `k1/any_table.py` (the three of
   `probe_data_metric` gone).
4. The mutations of §6.3.
5. **The gate** (`run_gate.sh --detach -n 2`): the suite `-v` (kept gzipped as `k2/k2_suite_v.log.gz`), module
   doctests, the quickstart, the pages one by one, the examples, Sphinx `-W`. **The tally** against K1's last suite
   log (`k1/part5_suite_v.log.gz`, and the reviewer's `k1/reviewer_tools/r10_part5_suite_v.log.gz`) with
   `k1/tally.py`: the only differences are the new nodes of `test_packing.py` and `test_dispatch`/`test_jax_absent`'s
   new tests; the three edited nodes pass. **The public surface** by a copy of `k1/reviewer_tools/r10_surface.py`
   with `packing`, `common` and `sampling_variables` added to its modules (`k2/surface.py`): exactly the new names
   (`packing`'s thirteen; `frame_stack_shape`; `RaggedOrPacked`; no alias, ruled), the re-exports of
   `ut3_operations` with `packing` as their home and `unpack_vectors`' parameter renamed, and the five annotations.
   **The floor**: `tests/test_packing.py`, the five edited test files and the module doctests of `common`, `packing`,
   `jets` on `tttt` (Python 3.9, numpy 1.22, jax 0.4.30), serially.
6. **The grep of the old path**: no `:py:` role (and no new text or code) names `ut3_operations.pack_vectors` or
   `ut3_operations.unpack_vectors` in `t3toolbox/` or `docs/`, **relative roles included** (F1: `ut3_operations.py:207`
   has `` :py:func:`pack_vectors` ``, which resolves to nothing after the move). The grep: every role whose target
   ends in either name, by any spelling, ``grep -rnoE ':py:[a-z]+:`[~!]?[A-Za-z0-9_.]*(un)?pack_vectors`'`` over
   `t3toolbox/` and `docs/` (`docs/autoapi` and builds excluded); on today's tree it finds six (`ut3_operations:207`,
   `uniform_fitting:68`, `jets:22, 581, 763, 1340`); on the built tree every one must read
   `~t3toolbox.backend.packing.<name>`, or be a relative role inside `packing.py` itself (plus a plain grep of the two
   names, for a role split across lines). Autoapi does not document a re-export, so a role to the old path would
   resolve to nothing, silently, under `-W` too. The gate's Sphinx run is the first with the re-export and the real
   module (the trial had a stub).
7. The handover, with the `typ.Any`s left on the signatures K2 touched. `form_of` has none; the module's privates
   keep eight, each because it reads any object and is what refuses a wrong one: `_form.value`, `_given.value`,
   `_is_member.value`, `_read_int.n`, `_require_index_members.index` (its members), `_require_input_jets.vectors`,
   `_require_ragged_sample.sample`, `_check_data.sample`. The moved core's `value` takes its exact type (§5.4).
   `_check_data.value` and `_index_member.member` take precise unions (B7, ruled).

The slow tier is not run (K2 does not touch the optimizers' path; plan §8 names K0, K1, K4, K5).

**For P19's upgrade note** (recorded in K2's handover, as K1 recorded `flat_draw`): `ut3_operations.pack_vectors` and
`unpack_vectors` were public in 2026.5.0 with these parameter names. Through the re-export they gain K2's renamed
parameters (`vectors`; `packed`, `mode_sizes`) and stricter refusals (an empty sequence, a non-array member, an `N`
below a width, a size list of another length, a size above `N`), and K5 deletes the two names from `ut3_operations`.
`affine_jet` (not released: `jets` is new on this branch) needs no line.

---

## 8. Decisions (mine; each with its reason)

- **D1. One rule of errors** (**ruled by the orchestrator for the whole sampling layer**): `TypeError` for a
  container, `ValueError` for a count, shape, size or dtype (§2.1); stated in the module docstring. K2's module follows
  it, and so does `affine_jet`'s mixed-form refusal (ruled); the old checkers keep theirs until K3 deletes them; K3
  carries it to the frontend's calls.
- **D2. Checker messages without a function prefix,** in the terms of their own parameters (§2.2); packers and
  unpackers prefixed; the jet shape's reader keeps its library-wide message.
- **D3. `pack_vectors` keeps today's message for disagreeing modes,** verbatim (a test matches it through the
  re-export).
- **D4. Members are arrays or numbers** (`_is_member`: a numpy or jax array, or a number read as a 0-d array, R2-1;
  anything else a `TypeError`: finding 2) in the input jets, in a probe object and for an apply or entries `y` or full
  weight, in the checkers, in `pack_vectors` and in `affine_jet`'s modes (R2-2); **index members may be ints or
  lists** (ruling 4).
- **D5. `pack_index` and `unpack_index` check the integer dtype** (it is what an index is; cheap and static).
- **D6. `unpack_vectors` refuses a size list of another length and a size outside `[0, N]`** (today silent).
- **D7. `pack_vectors` refuses no mode, an array, and a non-integer `N` or `len_P`** with its own messages.
- **D8. `form_of` is annotated `typ.Literal['ragged', 'packed']`** (expressible, so annotated; Python 3.8+).
- **D9. The data checkers require a ragged sample** (`TypeError`) and check `y`'s count against it; an empty sample
  is a `ValueError`. For probe it is a necessity (the widths are read off it); for apply and entries only `W` is read,
  which survives packing, so there it is the module's one-form rule, and their docstrings say so.
- **D14. `shape` and `stack_shape` are a tuple or a list of integers;** an array is refused (`TypeError`): the sizes
  are static structure, and a jax array of them may be traced. `jets.check_sample` accepted a numpy array as `shape`;
  `x.shape` and `frame_shape` are tuples, so no caller in the library passes one.
- **D10. `packing._require_input_jets` is a copy for one slice** (K3 deletes `jets`'), not a shared function: sharing
  would change `check_sample`'s exception types in K2.
- **D11. `xcat` and `affine_jet` return a tuple for a sequence** (§0 item 2), one test assertion changed.
- **D12. The tests in `tests/test_packing.py`**, beside `test_jets.py` (where the old checkers' tables are).
- **D13. `frame_stack_shape` is `_stack_of_frame`'s body**, its docstring rewritten (prose §2.5); the private goes.
- **D15. A number is exactly a numeric or boolean scalar** (F4 of the second reviewer's preparation):
  `numbers.Number`, `np.number`, `np.bool_`, not all of `np.generic`, so a numpy string scalar is refused as a member
  (a `TypeError`). `numbers.Number` alone covers numpy's numeric scalars on numpy 2.4 and on the floor's 1.22
  (`np.float32`, `np.int64`, `np.complex128`: numpy registers them); `np.bool_` is not a `numbers.Number` on either,
  and is accepted beside Python's `bool`, which is one; `np.number` is named for clarity. A string *array* of the
  right shape still passes: the checkers check structure, not dtype, as the old ones did.
- **D16. A data checker reads its sample as the sample's checker does** (F2): through `_require_input_jets` (with no
  mode sizes) or `_require_index_members`, so a bad sample raises the rule's exception with that checker's words,
  ending with the checker to run first (`check_vectors`, `check_index`), never an `IndexError`.
- **D17. Unpacking no mode is refused** (F5), as packing it is: `unpack_vectors` and `unpack_index` of a first axis
  of 0 are `ValueError`s.
- **D18. `xcat` does not police every iterable** (F5): given a `range` it joins it as a sequence. The annotation
  (`RaggedOrPacked`) states the intended types; the function refuses what it can tell is wrong (mixed forms).

## 9. Open points, as ruled (2026-12-01)

- **O1** (decision 1): three full-weight checkers; none for `z`, `r`, `c` or `K`; none for the block weight. **Accepted.**
- **O2** (decision 2): the rule core moves into `packing` in K2, verbatim. **Accepted**, with the two rows of §4's
  table (the core's mode-leading acceptance ends in K3; the block weight's two statements stay on K5's list).
- **O3**: `y` and `full_weight` accepted; `ww` **not**: `vectors` stays, `sample` is the data checkers' second
  argument, `shape` and `mode_sizes` keep the plan's places, one sentence in the module docstring (§2.3).
- **O4** (decision 5): the re-export until K5. **Accepted**, with the grep of §7 step 6.
- **O5**: the `TypeVar`'s constraint stays `typ.Tuple[NDArray, ...]`. **Accepted.**
- **D1** ruled for the layer; `affine_jet`'s mixed forms a `TypeError` in K2 (ruled); D9 stated as the reviewer put it.

**O6, closed** (the maintainer, `K_ARC_DECISIONS.md` 92): no union alias; the exact type written out in each
signature (§5.4).

What I ran (all in scratch or under `k2/`; nothing left running): the site scan (`k2/k2_sites.py`, record
`k2/sites_6229d101.md`); a prototype tree (`6229d101` plus `k2/proto_edit.py`) with the draft module: its doctests,
a jax and `jit` smoke script, the rule table through `packing` and the engine (172 cases, PASS); K1's tenth reviewer's rule table (`k1/reviewer_tools/r10_rule_table.py`: 1,308 verdicts in five places, PASS: the moved core changes no verdict); a targeted run on the prototype, after the Sphinx trial ended, of `test_jets`, `test_import_graph`,
`test_data_metric`, `test_least_squares_oracle`, `test_oracle_data_space`, `test_sampling_uniform` and
`test_sampling_definitions::TestInputJets` (`-n 2`, 41 s): **2 failed, 111 passed, 4,062 subtests**, the two failures
exactly the two edits of §6.2 (the `jets` import pin; the `assertIs` of `affine_jet` at `m = 0`); the Sphinx trial (§5.3).
