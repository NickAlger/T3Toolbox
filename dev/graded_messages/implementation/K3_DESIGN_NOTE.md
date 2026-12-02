# K3 design note: the ragged layer takes sequences only

**Revision 3** (part A's implementer, after `K3_partA_TEXTS_REVIEW_r1.md`, NOT YET with seven should-fix findings,
and decision 102; every finding answered in `K3_partA_TEXTS_RESPONSE_r1.md`). What changed: **the index reader runs
first and returns the members as arrays** (S2: §3.3, §3.4, §3.5, D23; R3 now reachable on every path, the reference's
own words for it, row D2b); **a bool or non-integer packed index refused by the uniform engine** (S4, ruled: §3.8,
D24, row R1u); **one exact type for the ragged index everywhere K3 writes it** (S5, ruled: §3.1, D25); **every index
signature written out** (S3: prose §3); **a `See Also` naming the twin in each of the 18 faces** (S6, ruled: D20
revised); no docstring names a design row (S7); the README's line (S1, prose §6); P1 to P3 ruled yes (§9); §10's
contradiction (M9) removed. The other minors are prose and plan wording (the response).

**Revision 2** (part A's implementer, 2026-12-01 night, on `f5ba7b30`; library identical to `569baaa6`). What changed:
**decision 100 designed at each site** (§3.13, new: the count before the members on every path, an empty index a
`ValueError` everywhere, the entries ambient transpose's count against `len(shape)`; §3.4, §3.5, §3.6 brought in line;
rows E3, A4 changed and R0, A5, A6, D3 added to `k3/prose_edits.md` §0); **§3.12 corrected and extended** from runs on
`git archive v2026.5.0` (`k3/released_rows_A.py`, records `k3/released_rows_A_records.txt`): the old call form with a
nested list, a list of `d` integers or a tuple failed in 2026.5.0 (`AttributeError`), for `entries` and
`entries_derivatives`, and runs after K3 with the array's numbers; `x.entries((True, 0, 1))` ran (read as 1) and is
refused; **round 2's five minors** (`take` under `jit`, §3.8; the false sentence on `test_packing`, §3.9; the
fragments deleted, after §0 and §3.12; part T's overclaim, §7.1; the shim's coverage, done by part T's first builder);
**part A's decisions D18 to D22 and three open points P1 to P3** (§8, §9), from a fresh reading with an attack on a
prototype extended to part A's messages (`k3/protoA.py`, `k3/attackA.py`); a first battery of the entries paths, array
before against tuple after, bitwise (§7.3); §10 updated. Part A's texts are in full in `k3/prose_edits.md` §5; part A's
build plan is `K3_partA_PLAN.md`.

**Revision 1, as signed off.**

Implementer, 2026-12-01, on `graded-messages` at `569baaa6` (K2 committed at `8771fe33`; the tree clean). **Revision 1**
(after `K3_DESIGN_REVIEW_r1.md`, NOT YET, and the builder's first reading `K3_BUILD_NOTES.md`; the orchestrator's
rulings; every finding answered in `K3_DESIGN_RESPONSE_r1.md`). What changed: **one reader of a ragged index on every
backend path** (B1: `packing._require_index_members` in the engine's ragged entry, `index_to_one_hot`, `dense_entries`,
the entries ambient transpose and the dense reference; integer and not bool, one `W` exactly; decision 95(a) carried
out), the members converted once at the engine's entry and the member reader taking lists of tracers (B3); the form
read first by `check_vectors` (S1), refusals of a packed sample naming `unpack_vectors` (M2); a held probe object given
as one array on a ragged frame a `TypeError` (S4); the dense reference refuses a stacked frame (95(c)) and a packed
sample (M4); §3.12 corrected from runs on `v2026.5.0` (S5); the conversion's audit (S2); the texts about the dense index
said of a tuple and an unstacked tensor (S3); the parts reordered, **part T (the tests, on the unchanged library) then
part A** (the orchestrator's ruling on the builder's proposal, §7); the refusal table in `k3/prose_edits.md` §0;
the prototype completed (`k3/proto_edit_r1.py`: D7, D8, B1, B3, S1, S4, M3, M4) and measured again (§2.4). Plan phase: nothing under `t3toolbox/`, `tests/`, `docs/` or `examples/` is
changed. Sources: `PACKING_PLAN.md` §1 (§1.1, §1.5), §3.1 to §3.3, §4.2, §4.3, §4.4, §7 "K3" to "K5", §8;
`PACKING_PLAN_NOTES.md` §4, §7; `K_ARC_DECISIONS.md` 53, 64, 78, 84 to 94; `K2_HANDOVER.md` §6; `K1_part5_PLAN.md` §4;
`K_IMPLEMENTER_CARRYOVER.md`; `k2/reviewer_tools/r2_usage.py`. Working files: `implementation/k3/`. Texts:
`k3/prose_edits.md`. Scratch: `scratchpad/k3_implementer/` (the measuring prototype `proto/`, deleted at the end of
the phase).

**Library methods traced first** (the maintainer's instruction). `TuckerTensorTrain.entries`
(`tucker_tensor_train.py:3458`) → `_as_index` (`:63`) → `jets.check_sample` (`backend/jets.py:1717`, its entries branch
`:1806-1815`) → `entries.t3_entries` (`backend/entries.py:35`) → `sampling_variables.sampling_variables`
(`backend/sampling_variables.py:1778`: the entries `d` check `:1969-1973`, `_read_setting` reading `W` off the index
`:1077-1078`, `_check_stacks` `:1100`, the integer index converted whole `:2023`, the per-site loop `_run` `:1414` with
`_at_sites`) → `sampling_steps.w_one_hot_step` (`:847`, through `jets.index_to_one_hot` `:1596`) and the entries leaf
(`:802-845`, a gather `B[..., index[i]]`). `TuckerTensorTrain.probe` (`:3660`) and `apply` (`:3568`) →
`jets.check_sample` → `_require_input_jets` (`:1683`) → `probing.t3_probe` / `apply.t3_apply` → the engine (the
sample read mode by mode, `sample[0]` for `W`, `:1080`; `_check_stacks`' per-mode `N_i` check `:1156-1165`). The four
transposes and tangents of each kind (`:3759-4215`, `_sample_shape` `:71` for the ambient ones). One arithmetic method,
`__add__` (`:1949` → `t3_linalg`), for the house form. `T3Tangent.probe`, `apply`, `entries` and their `*_transpose`
(`manifold.py:699-985`) → `tv_probe`, `tv_entries` and their transposes. The uniform frontend's `entries`
(`uniform_tucker_tensor_train.py:400`: `t3._as_index`, `_check_sample` `:52` branching on `is_packed`) →
`ut3_sampling.ut3_entries` (`:44`) → the engine's uniform path (`_uniform_index` `:1557`, `pack_if_ragged` `:1982`,
the `y` / full-weight packing `:1999-2001`, the masks). Whole: `backend/fitting.py` (`LeastSquaresBatch`, its `check`
`:192`, `_w_axes` `:237`, `_W` `:247`, `n_measurements`, `take` `:260`, `_y_metric_y_terms` `:347`,
`_check_data_space` `:418`, `_take_W` / `_take_data_space` `:449-487`, the oracle's `query`), `backend/uniform_fitting.py`
(`pack_sample` `:39`, `pack_batch` `:62`), `t3toolbox/fitting.py` (`_is_packed` `:585`, `prepare_batch`),
`t3toolbox/optimizers.py` (the translation `_old_fit` `:189-247`), `backend/packing.py` whole (K2), `backend/jets.py`'s
checkers (`:1679-1960`), the dense functions `entries.dense_entries` (`:287`), `entries.t3_entries_ambient_transpose`
(`:63`) and the dense reference's sample reading (`sampling_definitions._setting` `:250-290`).

---

## 0. Summary

K3 makes the ragged layer take **sequences only**: the sample of probe and apply as `d` arrays; a probe object of the
type of `z` (`y`, a full weight, `c`, held `Jp`, `r`) as `d` arrays; **the entries index as `d` integer arrays of one
shape `W`** (numpy's own multi-index: `x.entries(idx)` and `x.to_dense()[idx]` take the same object). A single array
where a sequence is due is a `TypeError` naming the fix (`tuple(index)`; for vectors, `unpack_vectors`). A list is
accepted wherever a tuple is; a member of an index may be an array, a Python integer or a (nested) list. The ragged
sampling functions (`t3_*`, `tv_*`) refuse a uniform object, naming their uniform twin. The old checkers of `jets`
(`check_sample`, `check_data`, `_check_of_type_of_z`, `_require_input_jets`) are deleted; every caller uses
`packing`'s; the rule core `packing._check_against_z` stops accepting a mode-leading array for a probe object read
mode by mode. `index_to_one_hot`, `dense_entries`, `t3_entries_ambient_transpose` and the dense reference take the
tuple. The batch's `check` is rebuilt from `packing`'s checkers; its readers (`_w_axes`, `_W`, `take`) read a ragged
index; `pack_batch` packs one with `pack_index`; `prepare_batch`'s `_is_packed` knows an entries batch. The translation
of the 2026.5.0 call form turns an old index into `tuple(index)`.

**It breaks things on purpose,** measured by a prototype of the central change and the suite on it (§2):
**215 test nodes in 29 files on the first prototype, 220 on the revised one (§2.4)** (142 failed, 73 with failed subtests; 6,717 subtests, 5,004 of them two oracle
sweeps), **11 module doctests, one page (`getting_started.rst`) and one example (`fit_hilbert_from_entries_lbfgs.py`)**. The plan measured 135 tests, 9 module
doctests, one page and one example (before K0, K1 and K2: the tests added since reach the entries kind too, §2.3).
Every red node but five is an entries index given as one array; the five are two mode-leading probe objects on a
ragged frame, two scan tests of who calls the checkers, and one test that calls a ragged face on a uniform point.
**No test passes a packed probe or apply sample to the ragged layer** (the plan's "nothing passes an array sample",
confirmed).

**Where the plan does not fit today's tree** (each measured):

1. **The checkers stop being uncalled.** `packing`'s eight checkers and its module docstring say "no backend
   function calls it"; from K3 the batch's `check` does (as it called `jets.check_sample` / `check_data`, whose texts
   said "no backend function calls it but `LeastSquaresBatch.check`, itself a checker"). Two scan tests pin who calls
   a checker (`test_jets.TestCheckers.test_no_backend_module_calls_a_checker`,
   `test_packing.TestTheModule.test_no_backend_module_but_packing_names_its_checkers`), red on the prototype. K3
   carries the old wording to the nine texts and moves the scan tests' allowance from `jets`' names to `packing`'s
   (D12).
2. **Only one test relies on a ragged face running a uniform object** (`test_curvature.TestPlainKindsTwoHole.
   test_uniform_supercores`); the plan's E6 behaviour has no other user in the suite.
3. **The dense functions of the index are two, not one**: the dense reference (`sampling_definitions`, 39 red nodes in
   its tests) and `entries.dense_entries` (the dense twin of `t3_entries`, used by the doctests and the sweeps): both
   take the tuple (O2).
4. **`_is_packed` (`t3toolbox/fitting.py:585`) does not know the entries kind**, so a uniform entries fit given a
   packed batch would be refused by the ragged `check` from K3 (D5).
5. **The uniform frontend's `_check_sample` calls `jets.check_sample`**, which K3 deletes, so the uniform frontend
   is touched in K3 although its forms are K4's (D6).

**Decisions taken** (§8) and **open points** (§9), in one table:

| | what | ruled (round 1) |
|---|---|---|
| O1 | `vectors[i]` for a user who called `x.probe(ww)` (decision 89) | keep; a packed sample's refusal names `unpack_vectors` |
| O2 | `dense_entries` takes the tuple | yes |
| O3 | the engine's other container refusals | a held `c` on ragged a `TypeError` in K3 (S4); the rest K5's, listed in §3.7 |
| O4 | the two definitional page lines in K3 | yes |
| O5 | a released call form refused (`x.entries(np.array([9, 4, 7]))`, a `(d,)+W` array) | refused, naming `tuple(index)` |
| O6 | "got one array (packed)" | keep |
| 95(a), 95(c) | the engine and the reference refuse a bool; the reference refuses a stacked frame | in K3 (D13, D17) |
| 100 | the count before the members everywhere; the ambient transpose's count; stale texts; fragments | in K3 (§3.13, D18) |
| P1 to P3 | revision 2: the reference's probe objects; the batch's sample of neither form; `pack_index` under `jit` | open (§9) |

---

## 1. What K3 changes, file by file

| file | what |
|---|---|
| `backend/sampling_variables.py` | the engine's **ragged path**: the sample (probe, apply), the index (entries) and a probe `y` / full weight must be sequences (a single array: `TypeError`, §3.4); a ragged index is read member by member (`W` off `index[0]`, `d` its length; each member `xnp.asarray`'d, kept as a tuple through the per-site loop: no stack); `_data_space_arrays` refuses an array for a probe object on the ragged layout and a sequence for apply/entries data with a `TypeError` (§3.7); a private `_require_layout(frame, layout, function, twin)` (§3.2); the `sample` signature comment and parameter text; the module docstring's sentences on the index |
| `backend/sampling_steps.py` | `w_one_hot_step`: the index as given (a tuple on ragged, unpacked by `packing.unpack_index` on uniform before `index_to_one_hot`, then stacked as today); the entries leaf's texts (`index[i]`, unchanged code) |
| `backend/probing.py`, `apply.py`, `entries.py` | every `t3_*` and `tv_*` that takes an object calls `sampling_variables._require_layout(..., 'ragged', name, twin)` first (§3.2); the entries functions' `index` signatures and texts; `t3_entries_ambient_transpose` takes the tuple (one-hots by member); the ambient transposes of probe and apply refuse a single `ww` / probe `c` (§3.3); `dense_probe`, `dense_apply`, `dense_entries` likewise, `dense_entries` indexing with the tuple itself (`T[(Ellipsis,) + tuple(index)]`) after `_require_index_members` (B1); the index of the entries ambient transpose read by it too |
| `backend/jets.py` | `check_sample`, `check_data`, `_check_of_type_of_z`, `_require_input_jets` deleted (`__all__`, the module docstring's "Checkers" bullet); `index_to_one_hot(index, shape)` takes the tuple (`TypeError` for one array, naming `tuple(index)`; its members read by `packing`'s reader) |
| `backend/packing.py` | `check_vectors` reads the form before `shape` (S1); the container messages of `check_vectors` and the probe data checkers name `unpack_vectors` (M2); `_index_member` reads a non-array member with `jnp` when its leaves are traced (B3); the nine "no backend function calls" texts (D12); `_check_against_z`: a probe object read mode by mode is a tuple or a list (one array: `TypeError`); a sequence where one array is due: `TypeError` (§3.7); its docstring (no longer names `jets._check_of_type_of_z`) |
| `backend/fitting.py` | `LeastSquaresBatch.check` from `packing`'s checkers, three-way on the kind (§3.8); `_W` reads a ragged index through `_require_index_members` (B3); `_w_axes`, `take` read a ragged index (a tuple) and a packed one (an array); the class docstring's `sample` and `y` bullets; `_y_metric_y_terms`' ragged branch refuses a mode-leading array (by the core) |
| `backend/uniform_fitting.py` | `pack_batch`: a ragged entries index packed with `packing.pack_index`, a packed one kept; `pack_sample`'s entries branch likewise (its texts) |
| `backend/sampling_definitions.py` | the dense reference takes the index as a tuple, read by `_require_index_members` (B1, 95(a)); refuses a stacked frame (95(c)) and a packed probe or apply sample (M4) (exempt from the `typ.Any` audit) |
| `tucker_tensor_train.py` | the ragged frontend: every sampling method calls `packing.check_vectors(ww, order, shape)` or `packing.check_index(index, shape)`; the entries methods stop calling `_as_index`; their `index` signatures (`Sequence[NDArray]`) and texts; the `entries` doctest shows `x.entries(idx)` and `x.to_dense()[idx]` on one object (`np.nonzero`); `_as_index` stays (its last caller is the uniform frontend, K4) |
| `manifold.py` | `T3Tangent.probe`, `apply`, `entries` and the three transposes: as the frontend above |
| `uniform_tucker_tensor_train.py` | `_check_sample` (until K4) onto `packing`'s checkers: an index (an array there until K4) checked as `check_index(tuple(index), shape)`; a ragged sample by `check_vectors`; a packed one left to the engine as today |
| `uniform_manifold.py` | none (it calls the uniform frontend's `_check_sample`) |
| `t3toolbox/fitting.py` | `_is_packed`: an entries batch whose index is one array is packed (§3.8) |
| `t3toolbox/optimizers.py` | the translation: an old index `tuple(index)` before the batch and before `index_to_one_hot` (plan §4.4) |
| `examples/fit_hilbert_from_entries_lbfgs.py` | its index made and sliced as a tuple (§6) |
| `docs/getting_started.rst` | `x.entries((3, 1, 2))` (§6) |
| `docs/entries_apply_probe.md:61`, `docs/glossary.md:419` | the index's form (O4) |
| tests | §5 |

The exact texts: `k3/prose_edits.md`. The code of the central change, as measured: `k3/proto_edit.py` (a prototype,
not the build: its messages are placeholders and it stacks the ragged index inside the engine).

---

## 2. Measured on this tree

### 2.1 The scan (`k3/k3_sites.py`, stdlib `ast` + `doctest`; record `k3/sites_569baaa6.txt`)

Every call that takes an entries index, its index argument classed by syntax (RAGGED: a tuple or list display,
`tuple(...)`, `np.nonzero`, `np.unravel_index`; ARRAY: `np.array`, `stack`, `zeros`, `choice`, ...; NAME: a variable,
resolved by the run); every call of an old checker or of `_as_index`; and, in the library modules K3 touches, every
read of a container's type or of a member's shape.

| family | library code | library doctests | tests | pages | examples |
|---|---|---|---|---|---|
| INDEX (calls taking an entries index) | 41 (NAME) | 39 (9 RAGGED, 4 ARRAY, 26 NAME) | 214 (15 RAGGED, 16 ARRAY, 183 NAME or other) | 1 (ARRAY, `getting_started.rst:57`) | 4 (NAME) |
| OLD (`check_sample`, `check_data`, `_check_of_type_of_z`, `_require_input_jets`, `_as_index`, `_check_sample`) | 60 (2 of them `packing`'s own `_require_input_jets`) | 15 | 16 (`test_jets.py`) | 0 | 0 |
| ENGINE (container and member-shape reads) | 98, in 9 modules | | | | |

### 2.2 The run (`k3/proto_edit.py` on a `git archive 569baaa6` copy; the suite `-v -n 2`, 34 min)

Log `k3/proto_suite_v.log.gz`; the red list by node, each with its cause read off its failure text,
`k3/red_proto.txt` (`k3/red.py`). **1,868 passed, 142 failed, 6,717 subtests failed, 89,989 passed** (the tree before:
1,939 passed, 91,159 subtests). 215 red nodes:

| cause (the first failure text of the node) | nodes |
|---|---|
| an array index reaching the engine on a ragged frame | 64 |
| an array index reaching `check_index` (a frontend method or the batch's `check`) | 61 |
| an array index reaching a dense function (`sampling_definitions`, `dense_entries`) | 43 |
| an array index reaching `index_to_one_hot` (the harnesses `tests/_fits.py:107`, `tests/_derivative_data.py:42`) | 36 |
| the oracle sweeps (their own index arrays, and one packed full weight beside a ragged sample) | 4 |
| `test_jax_absent` (index arrays inside the subprocess scripts) | 3 |
| who calls a checker (§0, point 1) | 2 |
| `test_packing.TestTheRuleAgreesWithTheEngine` (an index array to the engine in its table's runs) | 1 |
| a mode-leading probe `y` on a ragged frame (the oracle's own sums, `test_oracle_data_space`) | 1 |

A node may have several causes: across all failure texts, 67 name `check_index`, 65 the engine, 44 a dense function,
39 `index_to_one_hot`, 1 the ambient transpose, 2 a mode-leading probe object, 1 a ragged face given a uniform
object. Outside the suite (`scratchpad/k3_implementer/outside.sh`): module doctests **11 failed, 326 passed**
(`index_to_one_hot`, `dense_entries`, `t3_entries` and its four corewise and tangent functions, `tv_entries_transpose`,
`sampling_definitions.w` and `.z`, `sampling_variables`); pages: 48 run one by one, **one red, `getting_started.rst`**;
examples: 14 run, **one red, `fit_hilbert_from_entries_lbfgs.py`** (its `(d, n)` index array to
`x.entries`). Record: `k3/proto_outside_status.txt`.

### 2.3 Against the plan's numbers

The plan's 135 tests were measured before K0 to K2 (`PACKING_INVESTIGATION.md`), by another method; the run's 215
nodes are on today's suite, which those slices changed (K0 deleted 98 tests; K1 and K2 added about 57 net, 1,882 passed to 1,939; among the red files
are K1's two-weight tests and K2's rule table). Not broken down further: the run, not the old count, is the list the
conversion works from. The module doctests moved from 9 to 11; the page and the example are the plan's.


### 2.4 Measured again on the revised prototype (round 1: B1, B3, D7, D8, S1, S4, M3, M4 added)

`k3/proto_edit.py` then `k3/proto_edit_r1.py` on a `git archive 569baaa6` copy; the suite `-v -n 2` (31 min), log
`k3/proto_r1_suite_v.log.gz`, red list `k3/red_proto_r1.txt`. **1,866 passed; 220 red nodes** (3,422 failed counting
subtests; 85,639 subtests passed). Against the first run: **the same 215 nodes, and 5 more**, each read:
- `test_jets.TestCheckers.test_check_data_passes_size_1_C_axes...` and `test_check_data_raises_on_each_wrong_y`: the
  old `check_data` reaching the rule core, which now refuses a mode-leading probe array (D8). They test the old
  checker, deleted in K3 with its subject; their rows live in `test_packing.py` (K2).
- `test_sampling_graph.TestChecks.test_a_held_variable_of_a_wrong_form_raises`: a held per-mode variable given as one
  array on a ragged frame is now the rule's `TypeError` (S4, row E5): an EXPECT row of part A.
- `test_packing.TestCheckVectors.test_each_wrong_form_raises`: the prototype's placeholder message for S1 does not
  carry K2's words; the build keeps K2's message with the clause added (row C1), which the row's regex matches. Not a
  change of K2's rows: none of `test_packing.py` changes its expectation under S1 (two rows reach the form check
  first, with the same exception type).
- `test_sampling_definitions.TestStructure.test_the_module_calls_nothing_of_the_library_but_the_dense_functions`:
  **the dense reference must not import `packing`** (its independence of the library is pinned: it may call only the
  `dense_*` functions). So the reference states the member rule in its own code (an integer dtype not bool, one
  shape; its own words, row D2), which keeps its errors uncorrelated with the engine's (§3.6). A finding of the
  measurement; the design is corrected.
Module doctests: the same 11. Uniform-object cause: still the one test. Every engine and `dense_entries` refusal of
B1's cases checked by hand on the prototype (members `(3,), (1,), (3,)` either order, `(True, 0, 1)`, float members:
`ValueError` with R1 / R2's words), and B3's `jit` row runs.

---

## 3. The design, function by function

### 3.1 The rule, and where each check happens

**The type of a ragged index** (revision 3, S5, ruled): `typ.Sequence[typ.Union[NDArray, numbers.Integral,
typ.Sequence]]`, written out wherever K3 writes one (the public signatures, the private reader, `pack_index`,
`check_index` and the entries data checkers, the batch's `sample` and the engine's `sample` in a union with the packed
array). `numbers.Integral` covers numpy's integer scalars on both numpy generations (measured). A Python `bool` is an
`Integral` to Python and is refused at run time (R1); the comment says "not bool", which the type cannot.

**The rule of the ragged layer** (plan §1.1, §1.5; notes §4): a per-mode object is a tuple or a list of `d` arrays.
The entries index is `d` integer arrays of one shape `W` exactly (not broadcast); a member may be an array, a Python
integer or a (nested) list of integers (numpy reads each with `asarray`). A single array, of any rank, where a
sequence is due is a **`TypeError`** (a wrong container: the layer's rule since K2, decision 85(c)); a wrong count,
shape, size or dtype a **`ValueError`**.

**Who checks what, on each path** (no checker twice on one path; nothing missing for a backend user):

| path | the container (sequence, not one array) | the count, shapes, widths, dtype | the layer of the object |
|---|---|---|---|
| frontend method (`x.probe(ww)`, `x.entries(idx)`, `v.entries(idx)`, ...) | `packing.check_vectors` / `check_index` (first) | the same checker: `d`, every `N_i`, one `W`, the jet axes, integer dtype | by construction (a `TuckerTensorTrain` holds tuples) |
| backend face (`t3_probe`, `tv_entries`, ...) called directly | the engine (§3.4) | the engine's structural reads (`d`, `W` agreement, `N_i` against `D[i]` on ragged, the stacks) and, for an index, `packing._require_index_members` (integer and not bool, one `W` exactly): the full rule of the index | `_require_layout` in the face (§3.2) |
| the engine called directly | the engine (§3.4) | as above | read, not required (the engine serves both layers) |
| ambient transposes, `dense_*` (no object) | the function (§3.3) | the function's own reads; an index by `_require_index_members` | none (no object) |
| the batch | `LeastSquaresBatch.check` (packing's checkers) where the frontend enters; the engine on every query | the checkers; the engine | `prepare_batch` (`_is_packed`, §3.8) |

On a frontend path the container is therefore stated twice, once by the checker and once by the engine (one
`isinstance`); the checker raises first, so the engine's is the backend user's. The members of an index are read twice
on a frontend path (by `check_index`, then by the engine's reader): one statement of the rule, two calls of it, each a
handful of shape and dtype reads, at trace time under `jit`. The checkers stay checkers, called by the frontend and by
one backend function, the batch's `check`, itself a checker (D12).

### 3.2 The ragged faces refuse a uniform object (plan §1.5)

One private helper in the engine's module, beside `frame_form`:

```python
def _require_layout(
        frame:     typ.Tuple,               # a frame or a point, as the face was given it
        layout:    str,                     # 'ragged' | 'uniform': the face's layer
        function:  str,                     # the face, 't3_probe', for the message
        twin:      str,                     # the face of the other layer, 'ut3_sampling.ut3_probe'
) -> None:
```

It reads `frame_form(frame)[0]` and raises a `TypeError` (a wrong container: the object's form) when it is not
`layout`: *"t3_probe is the ragged layer's function: its point is a TuckerTensorTrain's .data, tuples of cores; got a
uniform one (supercores). For a uniform point call ut3_sampling.ut3_probe."* Each ragged face calls it as its first
line, with its twin's name written out (a literal per face, statically readable):

| ragged face | twin named |
|---|---|
| `t3_probe`, `t3_apply`, `t3_entries` | `ut3_probe`, `ut3_apply`, `ut3_entries` |
| `t3_{probe,apply,entries}_corewise_{tangent,transpose,hessian}` | `ut3_..._corewise_...` (all nine exist) |
| `tv_probe`, `tv_apply`, `tv_entries`, `tv_*_transpose` | `utv_probe`, ... (all six exist) |

Eighteen faces. The twins' own check (`'uniform'`) is K5's (plan §7: "the twins (no mirror; the layer fixed)"); the
helper takes `layout` so that K5 calls the same one. **Why a helper in the engine's module and not an engine
argument:** the plan's §1.5 fixes the layer in each face, and an engine argument would be a public signature the
plan does not have; the engine already reads the layout and serves both. **Today** `t3_probe` on a uniform point runs
and returns the packed form (the plan's E6); the prototype measured who relies on it (§2).

### 3.3 The functions with no object: the ambient transposes and the dense functions

`t3_probe_ambient_transpose(ww, c, ...)`, `t3_apply_ambient_transpose(ww, c, ...)`,
`t3_entries_ambient_transpose(index, shape, c, ...)`, `dense_probe(T, ww, order)`, `dense_apply(T, ww, order)`,
`dense_entries(T, index)`. They are ragged only (no twin). Each refuses a single array for its per-mode arguments
(`ww`; the probe `c`; the `index`) with a `TypeError` naming the fix, by `packing._form`. **An index is read by
`packing._require_index_members`** (B1: members of an integer dtype that is not bool, of one shape `W` exactly), which
returns the members as arrays (revision 3, S2: nothing converts a member before the reader, which left R3 unreachable,
or after it); the function uses what it returns. `dense_entries` then indexes with numpy's own
multi-index, `T[(Ellipsis,) + tuple(index)]`, and moves `C + W -> W + C` as today: after the reader no member can be
a bool (read by numpy as a mask) or broadcast against another. The entries ambient transpose builds its one-hot
factors member by member (`xnp.eye(N_i)[index[i]]`) after the same reader.

### 3.4 The engine's ragged path

In `sampling_variables`, after `_closure_facts` (which reads the layout) and before anything reads the sample:

- **ragged layout, the container:** `packing._form(sample) != 'ragged'` → `TypeError` (messages: `k3/prose_edits.md`
  §0, rows E1 and E2). A probe `y` or full weight given as one array: `_data_space_arrays` (§3.7), row E4. A held
  probe object given as one array: `_check_form` (§3.7, S4), row E5.
- **ragged layout, the index: the count first, then the members, converted once (B1, B3; decision 100).**
  `len(sample)` against `d = len(frame[0])` (row E3, a `ValueError`; the empty index included). Then
  `sample = packing._require_index_members(sample, 'sampling_variables: ')` (revision 3, S2): the reader reads each
  member, converting one that is not an array with the array module of its leaves (a Python integer, a list, a list of
  traced scalars under `jit` become arrays; an array stays itself), requires every member of an integer dtype that is
  not bool and all of one shape `W` exactly (a `ValueError` otherwise: rows R1 to R3, R3 for a member numpy cannot read
  as one array), and returns the members as arrays. The engine's old count check (`:1969-1973`,
  `np.shape(sample)[0]`) stays for the uniform layout only. This is **where a list member becomes
  an array, once, for every face** (the frontend's `check_index` before it only reads). The engine then reads `W` off
  `sample[0]` (`_read_setting`), which is now an array on every path, traced or not.
- **the members, after:** kept as a tuple through the per-site loop (`_run`, `_at_sites` read `index[i]` from a tuple
  as from an array; D2); no stack. The dtype rule is unchanged (the index is never counted or cast,
  `_INTEGER_ARGUMENTS`).
- **the `'w'` echo:** for probe and apply the sample is returned as given (a sequence); for entries `w` is
  `w_one_hot_step`'s.
- **unchanged:** the uniform path (K5). With the reader, the backend user meets the full rule of the index: the engine
  states for the index what `_check_stacks` states for every other operand ("a size-1 axis would broadcast silently").

### 3.5 `index_to_one_hot` and `w_one_hot_step`

```python
def index_to_one_hot(
        index:  typ.Sequence[NDArray],  # index^d: len=d, elm_shape=W, int; a member may be an int or a list
        shape:  typ.Sequence[int],      # the mode sizes N_i, len=d
) -> typ.Tuple[NDArray, ...]:           # e_index: V_i, len=d, elm_shape=W+(Ni,), in the default float dtype
```

A tuple or a list of `d` members: one array, of any rank, is a `TypeError` naming `tuple(index)` (row A1); then the
count against `len(shape)`, a `ValueError` (row A4, the empty index included); then the members read and returned as
arrays by `packing._require_index_members` (integer and not bool, one `W` exactly; the K2 reader, so one statement of
the rule; S2), the array module of the vectors read off them (`tree_contains_jax`: a list of traced scalars was read by
`jnp`); the range check (numpy only) and the numbers unchanged, member by member, nothing stacked.
Ragged only (plan §12.4).
`w_one_hot_step` passes the index as the engine holds it: the tuple on ragged; on uniform (`(d,)+W`, until K5)
`packing.unpack_index(index)` first, then stacks the vectors as today (K5 replaces it with one comparison, plan §6).

### 3.6 The dense reference

`sampling_definitions._setting`: the entries index a tuple or a list (one array: `TypeError`, row A1), its count
`d` (row D3, a `ValueError`, before the members: decision 100), its members converted and read **by the reference's
own few lines** (each member converted in a `try`, so an uneven nested list gets the reference's own words, row
D2b, revision 3) (an integer dtype that is not bool, one shape; row D2): the
reference may import nothing of the library but the `dense_*` functions (pinned by
`TestStructure.test_the_module_calls_nothing_of_the_library_but_the_dense_functions`), and an independent statement
keeps its errors uncorrelated with the engine's (bool and float members, and members of two shapes, refused: decision
95(a) carried out), one-hots member by member with `N_i = D[i].shape[-1]`; **a stacked frame refused** (decision
95(c): `np.ndim(D[0]) != 2`, a `ValueError` "the dense reference has no stack C: apply it element by element", its
documented limit; today `D[i].shape[1]` reads the Tucker rank on a stacked frame and `sdef.f` returns a wrong shape
silently); and the probe and apply sample a tuple or a list (one array: `TypeError` naming `unpack_vectors`, M4; today
`list(sample)` takes a packed array where the widths fit). The module is exempt from the `typ.Any` audit; its
signature comments say `index^d: len=d, elm_shape=W`. **O2, ruled yes:** `entries.dense_entries` takes the tuple too
(§3.3).

### 3.7 The old checkers deleted; the rule core; the exception rule carried

- **Deleted:** `jets.check_sample`, `jets.check_data`, `jets._check_of_type_of_z`, `jets._require_input_jets`;
  `'check_sample'`, `'check_data'` from `jets.__all__`; the module docstring's "Checkers" bullet becomes one sentence
  pointing at `packing` (prose). Not in 2026.5.0 (`jets` is new on this branch): no upgrade line.
- **Every caller onto `packing`:** the ragged frontend (15 `TuckerTensorTrain` and 6 `T3Tangent` calls); the uniform
  frontend's `_check_sample` (until K4); the batch's `check` (§3.8). The scan (`k3/k3_sites.py`, family OLD) lists
  60 code sites and 15 doctest lines in the library; after the build it must list none outside `packing`'s own
  `_require_input_jets` and the uniform frontend's `_as_index` / `_check_sample` (K4's).
- **The core's mode-leading acceptance ends** (K2 left it, decision 85(b)): `_check_against_z` reading a probe object
  mode by mode requires a tuple or a list of exactly `d` (one array: `TypeError`, *"... is a tuple or a list of d
  arrays, one per mode (the ragged form); got one array: unpack it with packing.unpack_vectors"*); its one-array
  branch refuses a sequence with a `TypeError` (was a `ValueError`). Its remaining callers after K3: `packing`'s
  `_check_data` (which refuses an array before it) and the oracle's `_y_metric_y_terms` / `_check_data_space`, whose
  ragged-frame branch therefore refuses a mode-leading probe `y` (today it reads it mode by mode, measured: the
  engine on a ragged frame does too).
- **The engine's `_data_space_arrays`** (`:1178`): on the ragged layout a probe object is a sequence (one array:
  `TypeError`); a sequence for apply or entries data is a `TypeError` (was a `ValueError`); on the uniform layout a
  packed probe object is still read through `value[i]` (K5 rewrites the engine's reading onto the core, decision 64;
  K1's "the checkers read `value[i]` where the shape suffices" is closed on the ragged side by K3, where a member is
  the array itself, and left to K5 on the packed side).
- **A held probe object on a ragged frame (S4, ruled):** `_check_form`'s branch for an indexed variable (a tuple of `d`
  shapes is expected, which happens on the ragged layout only) given one array raises the rule's `TypeError` naming
  `unpack_vectors` (row E5): `x.probe_corewise_transpose(ww, packed_c)`, `T3Tangent.probe_transpose(frame, ww,
  packed_c)` and the corewise Hessian reach it, with no frontend checker of `c` before it. A wrong count stays a
  `ValueError`.
- **The engine's container refusals that keep their type until K5** (O3, ruled), by name: `_check_form`'s branch for
  a variable of no index or a packed one (`sampling_variables: the held %s has shape %s; expected %s`, a `ValueError`
  also for a sequence where one array is due, both layouts); `_data_space_arrays`' count on the uniform layout;
  `_check_stacks`' packed-sample `d` and `N` check; `_uniform_index`; `frame_form` (a frame is not a per-mode object;
  left as is). `_check_block_weight` is already a `TypeError`.
- **Tests that match the old types or messages:** the old checkers' own tables (`test_jets.TestCheckers`) are
  deleted with their subject: K2 moved every row into `tests/test_packing.py` against the new checkers (`K2_HANDOVER`
  §2), and §5.3 shows it row by row. Frontend tests that `assertRaises(ValueError)` on a wrong container become
  `TypeError` (the measured list, §2); each is the same refusal under the layer's rule, recorded as a change of
  behaviour, not a weakening.

### 3.8 The batch, `pack_batch`, `prepare_batch`

**`LeastSquaresBatch.check(shape, stack_shape=())`**, three-way on the kind (the entries checkers take an index and
no `order`; the second K2 reviewer's composition, `r2_usage.py`, agrees with today's `check` on 172 cases):

```python
if self.kind == 'entries':
    packing.check_index(self.sample, shape)
    if self.y is not None:
        packing.check_entries_data(self.y, self.sample, stack_shape)
    if self.full_weight is not None:
        packing.check_entries_full_weight(self.full_weight, self.sample, stack_shape)
else:
    packing.check_vectors(self.sample, self.order, shape)
    if self.kind == 'probe':
        check_data, check_full_weight = packing.check_probe_data, packing.check_probe_full_weight
    else:
        check_data, check_full_weight = packing.check_apply_data, packing.check_apply_full_weight
    if self.y is not None:
        check_data(self.y, self.sample, self.order, stack_shape)
    if self.full_weight is not None:
        check_full_weight(self.full_weight, self.sample, self.order, stack_shape)
```

then the block weight as today (`jets._read_block_weight`). A probe `y` given as one array is now refused here
(`TypeError`, by `check_probe_data`); today `check_data` passes it where every `N_i` is the padded `N` (its docstring
says so). `test_jets.TestCheckers.test_no_backend_module_calls_a_checker` allows the batch's calls (it lists
`packing`'s names since K2).

**The readers.** `_W` of a ragged index is `packing._require_index_members(index, 'LeastSquaresBatch: ')` (B3: it
reads each member's shape whatever it is, an array, an int, a list, a list of traced scalars when the batch is a
pytree leaf under `jit`; and it checks the rule on the way); a packed index's is `np.shape(index)[1:]`. `_w_axes` for
entries: a ragged index `(0, len(self._W()))`, a packed one `(1, np.ndim(index) - 1)`. `take`: a ragged index is drawn member by member, `tuple(_flat_gather(member, 0, n_w, indices) for member in
packing._require_index_members(index, 'LeastSquaresBatch: '))` (revision 3: the reader returns the members as arrays,
each of the array module of its leaves; round 2, minor 1: a list member
of a batch that is a pytree leaf under `jit` is a list of traced scalars; the prototype's `np.asarray` failed there;
measured on `k3/protoA.py`: `jax.jit(lambda b, i: b.take(i).sample)` runs) (a tuple: numpy's multi-index; the probe sample's list stays a list as today, since a sample's
container has no meaning beyond its form, while a tuple index is also numpy's index: `take`'s docstring says so, M6);
a packed one as today. The form is read by the container (plan §1.1), so the batch is still one class for both layouts (K4's
frontend batch wraps it).

**`pack_batch(batch, N=None)`**: an entries batch's ragged index is packed with `packing.pack_index` (no width: an
index has no edge, `N` unused); a packed one is kept, as every packed member is. `pack_sample('entries', ...)` does
the same (its last library caller is `pack_batch`; it goes in K5). Its docstring's "The entries ``index`` ... is not
packed" becomes "is packed with `pack_index`".

**S4 (revision 3, ruled): what D5 opens, and its fix.** With D5 a packed entries batch is no longer checked by the
frontend, and the uniform engine read a bool `(d,)+W` index as 0 and 1 (the reviewer's run: `f = 150.047` with no error,
where the tree before K3 refused it through the old checker). `_uniform_index` now reads the index's dtype first and
refuses one that is not an integer, or is bool, with R1's words for one array (row R1u, a `ValueError`; only the dtype
is read, so it holds under `jit`). This carries out decision 95 (a) ("the engine refuses a bool") on the uniform layer
too. Measured on `k3/protoA.py`: the bool index through `prepare_batch` and the oracle, and `ut3_entries` with a bool
and with a float index, each refused. **Does anything in the suite hand the uniform engine a non-integer index
today?** By scan, no: no test makes an index of a bool or float dtype (`grep` of `tests/` for an index, sample or idx
made with `dtype=bool`, `astype(bool|float)` or a float comparison, and of every call of a uniform entries function
with something other than an index variable: no hit). By run it is not yet measured: an instrumented run of the
uniform test files was refused while part T's run had the machine. The build's run, with R1u in place, is the
measurement: any red node it gives there is a finding, stated in the handover (plan §5).

**`prepare_batch` / `_is_packed`** (`t3toolbox/fitting.py:585`): an entries batch whose index is one array is packed
(as one whose sample is one array, today, for probe and apply), so it is neither checked nor packed again for a uniform
point; for a ragged point its `check` refuses it (`TypeError`, naming `tuple(index)`). `_is_packed` goes in K4.

### 3.9 The ragged frontend

Each sampling method of `TuckerTensorTrain` and `T3Tangent`: `packing.check_vectors(ww, order, self.shape)` or
`packing.check_index(index, self.shape)` (the ambient transposes: `_sample_shape(ww)` and `shape`, as today), then
the backend face. **The form is read first (S1, ruled).** `packing.check_vectors` reads the form of `vectors` before `shape` (one line
moved in K2's function): a packed sample given to a frontend ambient transpose, where `_sample_shape(ww)` returns
`()`, is then the rule's `TypeError` naming `unpack_vectors`, not `ValueError: shape has no mode`. What it changes in
K2's rows: a row giving both a non-sequence and a bad `shape` now meets the `TypeError` first; the build lists such rows
of `tests/test_packing.py` (none changes its expectation under S1; on the revised prototype four `test_packing`
nodes are red for other causes, `k3/red_proto_r1.txt`: the rule table's index arrays, D12's scan, the prototype's
placeholder message, and the library's `z` at one sample through an index array; round 2, minor 2). **The refusals of a packed sample
name the fix (M2):** `check_vectors`' and the probe data checkers' container messages gain "for one packed array, use
packing.unpack_vectors(packed, mode_sizes)" (rows C1, C2; K2's regexes match words before the clause).
The entries methods take `index` as given (no `_as_index`), annotated
`Sequence[NDArray]` with the comment `# index^d: len=d, elm_shape=W, int; a member may be an int or a list`.

**O1, decision 89: the messages say `vectors[i]`** (`check_vectors`' parameter) where the frontend's user wrote `ww`.
Options: (a) keep; (b) a public `name=` keyword on `check_vectors` and `check_index` (a signature the plan does not
have); (c) the frontend catches and re-raises with its own words (two messages to keep in step, and a hidden
`try`); (d) neutral words ("the input jets, mode 2, ...") in `packing` (K2's signed-off messages and their tests
change). **Recommended (a):** the message names the parameter of the function that raises, as Python's own errors do;
the traceback's last library line is `packing.check_vectors(ww, order, self.shape)`, which maps `vectors` to `ww` in
one look; and the frontend docstrings' `Raises` say "as :py:func:`~t3toolbox.backend.packing.check_vectors`". The
index's messages already say `index[i]`, the frontend's own name.

### 3.10 The uniform frontend until K4

`UniformTuckerTensorTrain` and `UT3Tangent` keep `_as_index` (an array) until K4 (plan §4.2). Their
`_check_sample`, whose callee `jets.check_sample` goes, calls `packing.check_index(tuple(index), shape)` for an index
with at least one axis (an index of no axis is passed as is and refused by the checker's container rule), and
`packing.check_vectors` for a ragged sample (a packed one is the engine's, as today). So `ux.entries((3, 5, 7))` and
`ux.entries(np.array(...))` both still run in K3; K4 makes the uniform frontend refuse a tuple.

### 3.11 The translation of the 2026.5.0 call form (plan §4.4, K3's row)

`_old_fit`: the old entries sample (`(d,)+W`, an array or a nested list) becomes `tuple(index)` before the batch is
made, and before `index_to_one_hot` for `entries_derivatives`. `tuple` of either old form is the right object (the
old form's first axis is always the mode). A uniform `x0`'s batch is then packed by `prepare_batch` (`pack_index`),
as today the sample is. The old draw (`_old_draw`) goes through `_old_fit`, so each drawn old sample is converted too.

### 3.12 What a user of 2026.5.0 meets

From runs on `git archive v2026.5.0` (`k3/released_rows.py`, record `k3/released_rows_v2026.5.0.txt`; revision 2:
`k3/released_rows_A.py`, records `k3/released_rows_A_records.txt`, run on `v2026.5.0`, on the tree before K3 and on
the part-A prototype) and on the revised prototype:

| released call | 2026.5.0 | after K3 |
|---|---|---|
| `x.entries([9, 4, 7])`, `x.entries((9, 4, 7))`, a list of `d` arrays of one shape, a nested list | runs | runs, the same numbers |
| `x.entries(np.array([9, 4, 7]))`, `x.entries(rows)` with `rows` of shape `(d,)+W`, a jax array | runs | `TypeError` (row C3): `index must be a tuple or a list of 3 integer arrays, one per mode, each of shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got one array (packed)` (O5, ruled: refused) |
| `x.entries((True, 0, 1))`, `x.entries((np.True_, 0, 1))` (revision 2, decision 100) | runs: the bool read as 1, `x.to_dense()[1, 0, 1]` | `ValueError` (row R1): `index[0] must be an integer array; got dtype bool` (decision 95(a); for P19's list of released changes) |
| `v.entries(rows)` (`T3Tangent`) | runs | the same `TypeError` |
| `x.probe(packed)` (one array) | numpy's broadcast `ValueError` deep inside | `TypeError` naming `unpack_vectors` (row C1) |
| `backend.entries.t3_entries(x.data, rows)` | runs | the engine's `TypeError` naming `tuple(index)` (row E1) |
| `t3_entries(ux.data, ...)`, `t3_probe(ux.data, ww)` (a ragged face on a uniform point) | `ValueError: too many values to unpack` | `TypeError` naming the twin (row L1). The mirroring (a packed result) was this branch's since P12, never released |
| `tv_entries`, `tv_entries_transpose`, `t3_entries_corewise_transpose`, `t3_entries_ambient_transpose` | `(index, variation, frame)`, `(c, index, frame, ...)`, `(c, index, core_pair, ...)`, `(c, index, shape, ...)`; `t3_entries_corewise_tangent` absent | the argument orders changed on this branch before K3 (P arc); in the new order an array index is refused (rows E1, A1) |
| the optimizers' old call form, kind `'entries'` or `'entries_derivatives'`, the sample an array `(d,)+W` or `(d,)` (revision 2: corrected) | runs | runs, the same numbers (the translation; the fitted tensor's norm equal to 12 digits on both layouts) |
| the same with the sample a **nested list**, a **list of `d` integers** or a **tuple** of arrays (revision 2: corrected and added; the tuple row is the reviewer's S5) | `AttributeError: 'list' object has no attribute 'shape'` (`'tuple'` for a tuple), for both kinds and both layouts | runs, with the numbers of the array form (`tuple` of a nested list or a tuple is the right object). On the tree before K3, `'entries'` refused them with the old checker's `ValueError` and `'entries_derivatives'` ran them |
| `ux.entries(...)` (uniform) | runs | unchanged until K4 |

Not released, so no user: `index_to_one_hot`, `dense_entries`, `LeastSquaresBatch`, `jets`, `packing`.

### 3.13 The count before the members, on every path (revision 2: decision 100)

An empty index leaked an `IndexError` from the member reader on 12 backend paths, since the reader ran before the
count (`packing._require_index_members` returns `shapes[0]`); and `t3_entries_ambient_transpose` read `index[i]` for
`i < len(shape)` only, so a (d+1)-th member was dropped silently (today too) and a short index leaked an `IndexError`.
The rule, on every path that reads an index: **the container, then the count, then the members** (each member's
dtype, then the shapes), **then the range** (numpy only). Who checks the count, where, and the words (prose §0):

| path | the count, against | where | row |
|---|---|---|---|
| the engine, ragged | `d = len(frame[0])`, the empty index included | after the container (E1), before the conversion and the reader | E3 |
| the engine, uniform (until K5) | `np.shape(index)[0]` against `d` | as today (`:1969-1973`) | unchanged |
| `index_to_one_hot` | `len(shape)` | after A1, before the reader | A4 |
| `dense_entries` | `1 <= d <= T.ndim` (`d` is the index's own count; `T`'s leading axes are `C`) | after A1, before the reader | A5 |
| `t3_entries_ambient_transpose` | `len(shape)` (F2) | after A1, before the reader | A6 |
| the dense reference | `d = len(D)` | after A1, before its own statement of the members | D3 |
| `check_index` (and so every frontend entries method, the batch's `check`, the uniform frontend until K4) | `len(shape)` | after its container check, before the reader (K2's order, unchanged) | K2's |
| the batch's `_W` (`n_measurements`, `take`), `_check_data` | none known (`d` is not the batch's) | the reader's own guard | R0 |

**The reader guards itself too** (R0): `_require_index_members` raises a `ValueError` for an index with no member,
whoever calls it, so that no future caller can leak an `IndexError` (one line; the callers that know `d` still check
it first, with their own words). Measured on `k3/protoA.py` (`k3/attackA.py`): the empty index `()` and `[]`, `d - 1`
and `d + 1` members, through `t3_entries`, `tv_entries_transpose`, `dense_entries`, the ambient transpose,
`index_to_one_hot`, `sdef.z`, `check_index`, `x.entries` and the batch: a `ValueError` on every path (for `d - 1`,
`dense_entries` reads `T`'s first axis as a stack, its documented meaning, and the batch, which does not know `d`,
counts the samples). **Tests:** the rows of §5.1's member-rule test gain `()`, `[]`, `d - 1` and `d + 1` members on
every path, and the ambient transpose's two rows (F2) each way.

## 4. The texts

`k3/prose_edits.md` holds every public text K3 changes, before and after. In full now: `TuckerTensorTrain.entries`
(its doctest shows `x.entries(idx)` and `x.to_dense()[idx]` on one object, `np.nonzero`'s, and the refusal of one
array with `tuple(rows)` beside it; run on the prototype), `index_to_one_hot`, the signature comment of every ragged
index argument, the engine's `sample`, the batch's texts, the page and the example. Listed with what changes, to be
written in full and reviewed before part A is built (K1's practice, decision 28): the engine's module and parameter
paragraphs, `jets`' "Checkers" bullet, `packing`'s nine "no backend function calls" sentences (D12), `pack_batch`,
`T3Tangent.entries` / `entries_transpose`, `dense_entries`, the ambient transposes' and the frontend methods'
`Raises`. No text names a slice or a part. **Revision 2: all of them are in full** (prose §5, with §0's added rows and §7's corrections),
their doctests run on `k3/protoA.py`.

---

## 5. The tests

### 5.1 New tests, and what each is checked against (never the engine against itself)

| test (file) | establishes | against |
|---|---|---|
| `TestTheIndexIsATuple` (`tests/test_frontend_sampling.py`, new class) | `x.entries(idx)` for `idx` from `np.nonzero`, `np.unravel_index`, a tuple of ints, a list of ints, a list of nested lists, a tuple of jax arrays, `W = ()`, `(5,)`, `(2, 3)`; stacked `C` | `x.to_dense()[(Ellipsis,) + idx]` moved to `W + C` (numpy's own indexing) and an index loop over `np.ndindex(*W)` written out |
| the same class, the transposes and tangent | `entries_corewise_transpose`, `entries_corewise_tangent`, `entries_corewise_hessian`, `entries_ambient_transpose`, `T3Tangent.entries` / `entries_transpose` on a tuple equal the same call on the K3-before form through the apply kind at `index_to_one_hot` | the apply kind at one-hots built by `np.eye(N_i)[idx[i]]` in the test (not `index_to_one_hot`), and the dense tensor for `entries` |
| refusals, cell by cell | one array (`(d,)+W`, `(d,)`, 0-d, jax) → `TypeError` naming `tuple(index)`; `d - 1` members → `ValueError`; a float member → `ValueError`; members of two shapes (`(3,)` and `(1,)`, which numpy would broadcast) → `ValueError`; a generator → `TypeError` | written-out table of (input, exception type, a word of the message) |
| `TestRaggedFacesRefuseAUniformObject` (`tests/test_sampling_functions.py`) | each of the 18 ragged faces given a uniform point or frame raises `TypeError` naming its twin; the twin given the same object runs | the faces read off the three modules' `__all__`, the twin's name derived as `'u' + face` and looked up in `ut3_sampling` / `utv_sampling` (M5: a wrong twin named fails; a face added without a twin fails) |
| `TestTheRaggedEngineTakesSequences` (`tests/test_sampling_variables.py`) | on a ragged frame: a packed sample (probe, apply), an array index, a mode-leading probe `y` or full weight → `TypeError` with the named fix; a list index and a tuple index give the same values; a tuple of traced members under `jax.jit` | the dense reference (`sampling_definitions`) on the tuple; the refusals by a table |
| `index_to_one_hot` (`tests/test_jets.py`) | the tuple; ints and lists as members; one array refused; members of two shapes refused | `np.eye(N_i)[idx[i]]` written in the test |
| `dense_entries` (`tests/test_sampling_entries.py`) | `dense_entries(T, idx) == T[(Ellipsis,) + idx]` moved | numpy indexing in the test |
| the batch (`tests/test_oracle_data_space.py`, `TestCheckBatch`) | `check` agrees with today's on the 172 cases of `r2_usage.py` A (the index given as a tuple), a packed probe `y` refused with `TypeError`, an array index refused | the verdict table of `k2/reviewer_tools/r2_usage.py` (moved into the test as a written-out table, no dev import) |
| the batch's readers | `n_measurements`, `take` on a ragged index (ints, lists, arrays; `W = ()`, `(4,)`, `(2, 3)`) equal `take` on the packed index, member by member | `pack_index` of the result; `np.ravel` + fancy indexing in the test |
| `pack_batch` | a ragged index packed to `np.stack`, a packed one kept (`is`) | `np.stack` in the test |
| **the member rule on every backend path (B1)** (`TestTheRaggedEngineTakesSequences`, `tests/test_sampling_entries.py`, `tests/test_jets.py`, `tests/test_sampling_definitions.py`) | the engine (through `t3_entries` and a corewise transpose: the forward and its adjoint refuse alike), `dense_entries`, `t3_entries_ambient_transpose`, `index_to_one_hot` and the reference each refuse: members `(7,), (1,), (7,)` and `(1,), (7,), (7,)` (R2), a Python bool, a bool array, a float array (R1); with the exact words of §0 | a written-out table; no oracle needed (refusals) |
| **lists of tracers (B3)** | `jax.jit(lambda a, i: a.entries(i))(xj, [[0, 1], [1, 2], [2, 3]])`; a ragged entries batch with list members under `newton_cg(..., use_jit=True)` and `mc_sgd(use_jit=True)` | `x.to_dense()[tuple(np.asarray(m) for m in idx)]`; the same fit with array members (bitwise) |
| **the form first (S1), the held `c` (S4), the reference (95(c), M4)** | `probe_ambient_transpose` and `apply_ambient_transpose` given a packed `ww`, a generator, `None`: row C1; `probe_corewise_transpose`, `T3Tangent.probe_transpose`, `probe_corewise_hessian` given a packed `c`: row E5; the reference given a stacked frame: D1; a packed probe or apply sample: A2 | the table of §0 |
| the translation (`tests/test_optimizers_frontend.py`, `TestTheTranslation`) | an old entries sample given as an array, as a nested list, and as a tuple, on a ragged and a uniform `x0`, and `entries_derivatives`: the losses and iteration counts of the tree before K3 | numbers recorded on `569baaa6` (the battery of §7.3), pinned |

### 5.2 The tests that break, and how each is converted

The list is the run's (`k3/red_proto.txt`, 215 nodes, each with its cause); the build re-takes it on part A's tree
per subtest (`k3/partA_EXPECTED_RED.txt`). The conversion per class:

- **an array index → `tuple(index)`** (or the index built as a tuple where it is made). The same entries are
  computed: `tuple(a)` of a `(d,)+W` array is its `d` rows, each of shape `W`, which is what the engine read from
  the array. No test in the suite relies on broadcasting between the rows (2026.5.0's `xnp.array(index)` refused
  rows of different shapes too); the scan's ARRAY class lists the literal sites, the run the rest.
- **the two harnesses** (`tests/_fits.py:107`, `tests/_derivative_data.py:42`, 36 nodes through them): the index
  they are given is made a tuple where the tests make it; the harnesses pass it on unchanged.
- **the two oracle sweeps and the exact-Hessian sweep** (`tests/oracle_sweeps/o1_*.py`, `sweep_models.py`): their
  index made a tuple; the one packed probe full weight given beside a ragged sample (a batch of mixed forms, which
  the old `check_data` passed where every `N_i` is `N`) given ragged.
- **a ragged face given a uniform object → its twin**, or, where the test is about the mirror (2026.5.0's
  `t3_probe` on a uniform point returning the packed form), re-written as the refusal row of `TestRaggedFacesRefuse...`.
- **`assertRaises(ValueError)` on a wrong container → `TypeError`** (the layer's rule): a change of behaviour, listed.
- **the old checkers' tables (`test_jets.TestCheckers`)**: deleted with their subject. K2 moved every row to
  `test_packing.py`; the build lists each deleted row beside its `test_packing` twin (a script reading both tables'
  inputs), and any row with no twin is moved, not dropped.

**How it is converted, and how no test is weakened** (S2, ruled). By a script of pasted (before, after) pairs, each
asserted to occur once and tagged MADE (the index made as a tuple), CALL (`tuple(...)` at a ragged call), IDIOM,
EXPECT (an expectation changes: a refusal row, an exception type) or STRING (inside a subprocess script)
(`k3/convert_tests.py`), every pair in the review. The audit (`k3/conversion_audit.py`) shows, per changed test
function, before and after:
1. **the counts** of assertion calls, `subTest` calls, the cases of every literal loop (`for ... in (<literal>)`), and
   the `assertRaises` / `assertRaisesRegex` calls with their exception types and regexes; any decrease is listed;
2. **every changed line under a container normalization** (`tuple(X)`, `np.array(X)`, `np.stack(X)`, `list(X)` and the
   brackets around an index display mapped to one token), so that a MADE or CALL change normalizes to its old line;
   every line that does not is listed and read by hand in the handover (the IDIOM, EXPECT and STRING pairs);
3. **coverage beyond the red list:** every node that hands an array index to the ragged layer, green ones included, from
   a run of the suite with a recording shim (each ragged entry point logs the test node when it is given one array;
   the reviewer's witness found two green ones, `test_sampling_entries.py::TestTheIndex::test_a_zero_name_raises` and
   `test_sampling_definitions.py::TestStructure::test_what_cannot_be_run_raises`); each is converted or recorded as a
   refusal test on purpose;
4. **the subtest counts** of every converted node equal before and after (part T's tally; only EXPECT nodes may
   differ, each named).
A test that only tested the array form becomes two rows: the refusal of the array, and the same assertion on
`tuple(array)`. A test that tested broadcasting between index rows (none found) would become a refusal row. The bite
is checked by mutants of code K3 does not touch, run on both trees, the kill sets compared node by node (the
reviewer's `k3_mutants.py`).

### 5.3 Mutations (in a scratch copy, `python -B`), each with the test that must catch it

| mutant | caught by |
|---|---|
| the engine accepts an array index on ragged (the check removed) | `TestTheRaggedEngineTakesSequences` |
| `check_index` call removed from `x.entries` (a list with members of two shapes reaches the gather and broadcasts) | the refusal rows of `TestTheIndexIsATuple` |
| `_require_layout` removed from `t3_probe` | `TestRaggedFacesRefuseAUniformObject` |
| `take` returns the index members swapped / not gathered | the batch's readers test |
| `pack_batch` keeps a ragged index | `pack_batch` test, and the uniform entries fits |
| `_is_packed` without entries (a packed index batch re-checked on a uniform point) | a uniform entries fit with a packed batch |
| the translation without `tuple(index)` | `TestTheTranslation` |
| `dense_entries` reads the index transposed (`index[::-1]`) | the dense test (asymmetric sizes) |
| `index_to_one_hot` stacks members of two shapes by broadcasting | its refusal row |
| `_check_against_z` accepts a mode-leading array again | the batch's `TypeError` row, the oracle's sums row |
| `_W` reads `len(index)` for `W` | `n_measurements` at `W = (2, 3)` |
| the engine's member check removed (B1) | the R1 / R2 rows through `t3_entries` |
| `dense_entries`' member check removed | its R2 row (members `(1,)` beside `(7,)`: numpy would broadcast) |
| `_index_member` reads a list with numpy only (B3) | the `jit` row with list members |
| the batch reads a packed index the ragged way (`_W` / `take` branch swapped) | the readers' test at `d >= b`, `len(W) == 1`, where the wrong reading does not crash (M5) |
| `_require_layout` names the wrong twin | `TestRaggedFacesRefuseAUniformObject` (the twin derived) |
| `check_vectors` reads `shape` before the form again (S1) | the ambient transposes' C1 rows |
| `_check_form` keeps the `ValueError` for a held `c` as one array (S4) | the E5 rows |
| the reference accepts a stacked frame (95(c)) | its D1 row |

---

## 6. Pages and examples

- `docs/getting_started.rst:57`: `x.entries(np.array([3, 1, 2]))` → `x.entries((3, 1, 2))` (the page's only
  break; measured, §2).
- `examples/fit_hilbert_from_entries_lbfgs.py`: the index made by `np.unravel_index` (a tuple) and split member by
  member; its printed numbers equal the tree before K3's (a diff of the outputs but the wall times).
- **O4:** `docs/entries_apply_probe.md:61` and `docs/glossary.md:419` define the index as one `(d,) + W` array; on K3's
  tree that is false for the ragged layer. Recommended: change these two definitional lines in K3 (prose §6), and
  leave the narrative pages to P19 (`docs/fitting_and_optimization.md:125` describes the 2026.5.0 call form, which the
  translation keeps).

---

## 7. The order of the work, the parts, and the evidence

### 7.1 Parts (ruled: part T first, then part A; on a side branch `k3-wip`, each part reviewed and committed there; squashed at the end)

Today's library already takes a tuple index everywhere but the batch's `check` (the old `check_sample` refuses a
sequence) and `take` (it reads `.shape`): `x.entries` converts with `_as_index`, the engine with one `asarray`, the
dense functions and `index_to_one_hot` with `asarray` (the builder's measurement, `K3_BUILD_NOTES.md` §3). So most of
the conversion can be made and shown on the unchanged library. **Corrected (revision 3, part T's measurement):** not under `jax.jit`: a traced
tuple index fails with `TracerArrayConversionError` in the ragged engine and `index_to_one_hot` (numpy conversion of
the members) and in the frontend's `_as_index`; every `jit` node of an entries path with a traced index is part A's,
convertible in its refusers step (`K3_partA_PLAN.md` §1, step 4).

**Part T: the tests converted, alone, on the library of `569baaa6`** (a pure test refactor).
- **In it:** every conversion that keeps its test's meaning and passes on the unchanged library: an index made as a
  tuple where it is made (`np.stack([...])` → `tuple(...)`, `np.array(np.unravel_index(...))` →
  `np.unravel_index(...)`), `tuple(index)` at a ragged call; the harness callers (`tests/_fits.py`,
  `tests/_derivative_data.py` receive tuples; the harnesses unchanged); the sweeps' own indexes; the strings of
  `test_jax_absent`.
- **The four idioms done by hand, each pair tagged IDIOM:** (1) an index shared by both layers stays an array (the
  uniform side's form until K4 and K5, which then need not convert it again), wrapped as `tuple(index)` only at the
  ragged calls (`test_uniform_probing`, `test_sampling_uniform`, `test_curvature`'s `_plain_problem`); (2) array
  operations on the index (`.ndim`, `.shape`, `index - np.array(shape)[:, None]`, `np.resize`, `jnp.asarray`) rewritten
  member by member, or done on the array before `tuple(...)`; (3) `assertRaises` loops whose rows split into two
  exception types (part A's: they change type); (4) scripts inside strings (`test_jax_absent`), listed by hand.
- **Not in it (part A's), from the measurement:** the nodes whose index reaches the batch's `check` or `take` (the old
  `check_sample` refuses a tuple: in `red_proto.txt`, the `check_index` cause through the batch: `test_fitting`,
  `test_least_squares_oracle`, `test_oracle_data_space`, `backend/test_optimizer_display`, `test_data_preparation`,
  `test_optimizers_frontend`'s new-form rows); the tests of refusals and every row whose exception changes (an array
  index refused; `ValueError` → `TypeError` for E4b, E5, K2; the mode-leading probe object of
  `test_oracle_data_space.TestTheOraclesOwnSums`; `test_engine_data_space.TestTheCheck.test_other_forms_raise`'s
  split rows); `test_jets.TestCheckers` (deleted with the old checkers, its rows mapped to `test_packing`); the two scan
  tests of D12; the exact-Hessian sweep's mixed-form batch (a packed full weight beside a ragged sample); the one
  test calling a ragged face on a uniform point. **The exact list is a run**: the converted test files on a
  `git archive 569baaa6` library, every red node recorded with its cause (`k3/partT_RED_ON_OLD.txt`); each such node's
  conversion moves to part A, so part T's tree is green.
- **Evidence of part T:** the suite `-v` on the unchanged library, green; the tally against `k2/k2_suite_v.log.gz` with
  **every converted node keeping its subtest count** (a decrease is a finding); S2's audit (§5.2); the scan's ARRAY
  class in `tests/` reduced to the part-A list. That a converted test passes on the old library and on the new does
  not by itself show it was not weakened (round 2, minor 4): the evidence is the counts, the audit, and the mutants of
  untouched code run on the identical library with the tests before and after (a lost kill can come only from the
  conversion).

**Part A: the library, the new tests, the conversions that need it, the page, the example, the two page lines.**
Its steps, each leaving the tree importable (the builder's, `K3_BUILD_NOTES.md` §4): (1) the texts of prose §5 and
B7's list in full, outputs pasted from runs, reviewed before any library line changes; (2) `packing`
(`_check_against_z`, `_index_member` for traced leaves, `check_vectors` reading the form first, the messages of
§0); (3) the engine (`_require_layout`, the ragged entry: container, members converted and read, `_data_space_arrays`,
`_check_form`), `w_one_hot_step`, `index_to_one_hot`; (4) the 18 faces, the ambient transposes and the dense
functions, the reference; (5) the batch, `pack_batch`, `pack_sample`, `_is_packed`, the translation; (6) the frontend;
(7) the old checkers deleted (the scan: no OLD site outside `packing` and the uniform frontend); (8) the new tests of
§5.1 and part T's moved conversions, a targeted run of the touched files; (9) the full gate. **Green at its end.**
**Revision 2:** the steps, the tests with their oracles, the conversions left by part T and the evidence are
`K3_partA_PLAN.md`; step (1), the texts, is `k3/prose_edits.md` §5 (revision 2), in full.

### 7.2 The gate and the evidence at the end

- the full gate (`run_gate.sh --detach -n 2`): the suite `-v` (gzipped into `k3/`), the module doctests, the
  quickstart, the pages one by one, the 14 examples, Sphinx `-W`; the slow tier serially (K3 reaches the optimizers'
  path: the translation and the entries fits);
- the tally against `k2/k2_suite_v.log.gz` (`k1/tally.py --part=k3`, a `'k3'` renames table): every node that
  appears, disappears or changes its subtest count accounted for by name;
- the scan (`k3/k3_sites.py`) on the built tree: no OLD site outside `packing` and the uniform frontend; no ARRAY
  index on the ragged layer in the library, the tests, the doctests, the pages or the examples;
- the public surface (`k2/surface.py` on `569baaa6` and the build, `--diff`): exactly the annotations of the index
  arguments, `index_to_one_hot`'s, the deletions of `jets.check_sample` / `check_data`, and the engine's `sample`;
- the mutations of §5.3;
- the battery (§7.3);
- the floor environment (`tttt`) on the new and changed test files;
- the `typ.Any`s on the signatures K3 touched (`k1/any_table.py --base 569baaa6`): removed and left, each with its
  reason (§10).

### 7.3 The battery: the numbers do not move

A script (`k3/battery.py`, after `k1/battery.py`'s form) records on `569baaa6` (a `git archive` copy) and on the build:
every entries function (frontend and backend, ragged; the six engine names of the entries kind) at a set of indices
given as an array before and as `tuple(array)` after, `W` in `()`, `(5,)`, `(2, 3)`, `C` in `()`, `(2,)`, on numpy and
jax; the old-form fits of entries and `entries_derivatives` (ragged and uniform `x0`; losses, iteration counts, stop
reasons, the represented tensor at a few entries); a fit with a new-form batch of each kind. **Bitwise** expected
everywhere (the computation does not change: the engine reads the same members). A difference is a finding.

**Measured for the design (revision 2):** `k3/partA_battery.py` records every ragged entries function at an index
given as one array on the tree before K3 and as `tuple(array)` on the part-A prototype (`k3/protoA.py`: the index kept
a tuple in the engine, D2), on numpy: `C` in `()`, `(2,)`; `W` in `()`, `(5,)`, `(2, 3)`; negative indices; both
values of `sum_over_samples`; the engine's `w`, `z`, `xi`; `index_to_one_hot`, `dense_entries`, the ambient
transpose: **315 records, 0 differ** (bitwise). The build extends it (jax, the fits, the frontend: `K3_partA_PLAN.md`).

---

## 8. Decisions (mine; each with its reason)

- **D1. The ragged faces' layer check is a private helper, `sampling_variables._require_layout`,** called first in
  each of the 18 faces with its twin's name as a literal; not an engine argument (a public signature the plan does
  not have) and not a decorator (the face stays one statically readable engine call). K5 calls it from the twins.
- **D2. The engine keeps a ragged index as a tuple** of `xnp.asarray`'d members through the per-site loop; it does not
  stack it. The ragged layer then has no `(d,)+W` array anywhere; `W` and `d` are read off the members, which also
  works on traced members (the prototype stacks, which is why its jit tests of the entries kind pass only through
  the member-wise reads it added).
- **D3. `take` returns a drawn ragged index as a tuple** (numpy's multi-index), whatever sequence it was given.
- **D4. `pack_sample`'s entries branch packs a ragged index too** (`pack_index`), as `pack_batch` does: until K5
  deletes it, the function's one rule is "a packed sample for the uniform layout".
- **D5. `_is_packed` knows the entries kind**: an entries batch whose index is one array is packed. Without it a
  uniform entries fit given a packed batch (accepted today) would be refused by the batch's `check`, which takes the
  ragged form.
- **D6. The uniform frontend's `_check_sample` until K4** checks an index as `check_index(tuple(index), shape)` (the
  uniform index is still an array there); K4 replaces it.
- **D7. The ambient transposes and the dense functions refuse a single array** for their per-mode arguments: they
  are ragged-only and the plan's rule is "on the ragged layer every per-mode input is a sequence".
- **D8. The containers refusals that K3 rewrites follow the layer's rule** (`TypeError`): the engine's ragged entry,
  `_data_space_arrays`, `_check_against_z`; the others in the engine are K5's (O3).
- **D9. The batch's `sample`, `y` and `full_weight`, fields and `__init__` parameters, take their exact types**
  (decision 92 assigns "the batch's 6" to K3 and K4; K3 rewrites the batch's reading of all three):
  `sample: typ.Union[typ.Sequence[NDArray], NDArray]` (a ragged index's members may be ints or lists: said in the
  comment, as `check_index`'s), `y` and `full_weight: typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray,
  numbers.Number]]`.
- **D10. Two parts, T then A** (§7.1; ruled by the orchestrator on the builder's proposal).
- **D11. The test conversion is a script of pasted pairs with an audit of the asserts** (§5.2), as K1's part 4.
- **D12. The checkers are called by one backend function, the batch's `check`, as the old ones were.** `packing`'s
  module docstring and its eight checkers' "no backend function calls it" become "no backend function calls it but
  :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker" (the old checkers' own words); the
  two scan tests that pin who calls a checker (`test_jets.TestCheckers.test_no_backend_module_calls_a_checker`,
  `test_packing.TestTheModule.test_no_backend_module_but_packing_names_its_checkers`) allow `fitting.py`'s calls of
  `packing`'s checkers in place of `jets`' (the allowance moves; it does not widen).
- **D13. One reader of a ragged index on every backend path** (B1, ruled): `packing._require_index_members` in the
  engine's ragged entry, `index_to_one_hot`, `dense_entries` and `t3_entries_ambient_transpose`; the dense reference
  states the same rule in its own code (it imports nothing of the library, §2.4); it
  refuses a bool member, which carries out decision 95(a) (the engine and the dense reference refuse a bool).
- **D14. A list member becomes an array once, at the engine's entry** (B3): `xnp.asarray` per member with `xnp` read
  off the members' leaves, before any shape is read; the readers before the engine (`check_index`, the batch's `_W`)
  only read, through `_index_member`, which reads a non-array member with `jnp` when its leaves are traced.
- **D15. `check_vectors` reads the form before `shape`** (S1); the refusals of a packed sample name
  `packing.unpack_vectors` (M2), in K2's two messages by an added clause.
- **D16. A held probe object given as one array on a ragged frame is the rule's `TypeError`** (S4, ruled).
- **D17. The dense reference refuses a stacked frame** (decision 95(c)) **and a packed sample** (M4), and reads
  `N_i` as `D[i].shape[-1]`.

Revision 2 (part A's implementer):

- **D18. The count before the members, on every path, and the reader guards itself** (decision 100; §3.13): the
  callers that know `d` check it first in their own words (E3, A4, A5, A6, D3); `_require_index_members` refuses an
  empty index whoever calls it (R0), one line, so that no later caller can leak an `IndexError`.
- **D19. The engine's container refusals of the ragged layout are raised together, on entry** (E1, E2, E4), after
  `_closure_facts` and before anything reads a shape; `_data_space_arrays` then documents that one array for a probe
  object was refused before it (one place for the ragged layer's rule, read before any member).
- **D20. The frontend's `Raises`**: the six forward methods (`entries`, `apply`, `probe` of `TuckerTensorTrain` and
  of `T3Tangent`) and the three ambient transposes carry a `Raises` section (two of the six had one); the twelve
  corewise transposes, tangents and Hessians and the two tangent transposes keep their docstrings, which say "as" a
  forward method or point to it. Twelve copies of one paragraph would be the drift `signature_style.md` warns of; the
  checkers' own texts are the reference. **The 18 ragged faces' refusal of a uniform object** is said once per module
  (`probing`, `apply`, `entries`: a paragraph of the module docstring), and (revision 3, S6, ruled) each face's own page
  names its twin in its `See Also` (autoapi renders each function on a page of its own, `docs/conf.py:48`, without the
  module docstring); the faces test checks the names. The ambient transposes and the dense functions have no twin, and
  the module paragraph promises one only to a function that takes a point or a frame.
- **D21. `dense_entries`' count is its own** (row A5): `1 <= d <= T.ndim`, since `T`'s leading axes are its stack `C`
  by the function's documented meaning; it is the only count `dense_entries` can check (it has no `shape`).
- **D22. `w_one_hot_step` takes both forms until K5**: the tuple on the ragged layout, one array on the uniform one,
  unpacked with `packing.unpack_index` before `index_to_one_hot` (which takes the tuple only); its signature says the
  union written out.

Revision 3:

- **D23. The index reader runs first and returns the members as arrays** (S2): `_index_member` returns the member as
  one array (where it returned its shape and dtype), `_require_index_members` the tuple of them (where it returned `W`);
  every path checks the container and the count, calls the reader and uses its return, so no member is converted
  twice or before the rule is read; `take` needs no array module of its own. A private change of K2's reader; its K2
  callers (`check_index`, `_check_data`, `pack_index`) read `W` off the first member or stack the return.
- **D24. The uniform engine refuses a packed index of a dtype not integer, or bool** (S4, ruled; row R1u).
- **D25. One exact type for the ragged index** (S5, ruled; §3.1, prose §3). With it, the long signatures are wrapped
  as `signature_style.md` allows for pathologically long types, every line within 120 columns, generated from the
  tree by `k3/partA_sigs.py` so that only the index lines change.

## 9. Open points

**Revision 3: P1 to P3 ruled yes (decision 102).** P1 measured by the reviewer: exactly five subtests of
`tests/test_sampling_definitions.py` change from `ValueError` to `TypeError` (two of them, "a mode axis of 1", become
container rows; the count rule stays covered by "d - 1 arrays"); nothing in the suite relies on the reference
accepting a mode-leading array.

**Revision 2 (part A's implementer), for the orchestrator** (each designed in the prose, rows A7, A8, B0 and §5.4 (e);
each measured on `k3/protoA.py` with `k3/attackA.py`):

- **P1. The dense reference reads a probe `y`, full weight or `w_tilde` given as one array along its first axis**
  (`_modes_of_data`, `sampling_definitions.py:672-686`), where the engine on a ragged frame refuses it from K3 (E4):
  `sdef.r('probe', frame, ww, y=one_array)` runs, `sv.sampling_variables('probe', frame, ww, ('r',), y=one_array)` is a
  `TypeError`; and it refuses an apply `y` given as a tuple with a `ValueError` where the engine says `TypeError`. The
  plan's K3 paragraph names the dense reference among what takes "a probe object of the type of `z` as `d` arrays".
  **Recommended: carry it out** (rows A7, A8: the reference's `_modes_of_data` refuses one array for probe and a
  sequence for apply and entries, each a `TypeError`, in its own words; three lines). The tests of the reference that
  pass one array for a probe object (if any: the shim's tags did not record them) are converted in part A; the build
  measures them by a run before it changes anything.
- **P2. The batch reads a sample of neither form as packed** (`_W`: `np.shape(None)`): `LeastSquaresBatch('entries',
  (), None, None).n_measurements` is `1`, silently, today and on the prototype. **Recommended: a `TypeError`** (row B0)
  in `_W`, for every kind (the form is read by the container, plan §1.1; `form_of` refuses the same objects). It costs
  nothing (`_W` already branches on the container) and touches no released name. A batch whose sample is `None` and
  that is only asked for `data_metric` (the doctest of `data_metric`) is unaffected.
- **P3. `packing.pack_index` reads the array module off its array members only**, so a list member of traced scalars
  fails under `jit` (`TracerArrayConversionError`, measured); from K3 `pack_batch` calls it on a ragged index. The
  library calls `pack_batch` eagerly (`prepare_batch`), so no library path meets it; a user jitting `pack_batch` would.
  **Recommended: fix it in part A** (`tree_contains_jax(index)`, one line and one sentence of K2's docstring, §5.4 (e);
  B3's rule: a member is read by the array module of its leaves wherever it is read). **For K4 (recorded, not K3's):**
  `jax.jit(lambda u, i: u.entries(i))(ux, [[0, 1], [1, 2], [2, 3]])` fails today in `_as_index` (`np.asarray` of
  tracers); K4 removes `_as_index`.

**Revision 1: all ruled in round 1.**

O1 keep `vectors[i]` (a refusal of a packed sample names `unpack_vectors`, D15); O2 `dense_entries` takes the tuple;
O3 as S4 (D16), the engine's other container refusals keep their type until K5, listed in §3.7; O4 the two
definitional page lines in K3; O5 an array index refused naming `tuple(index)`; O6 keep "got one array (packed)".
Decision 95(c) in K3 (D17). **None open.** For the build, the stops of `K3_BUILD_NOTES.md` §4 hold: anything red that
is not a recorded cause; a battery row that is not bitwise; a test that can pass only weakened; a released behaviour
beyond §3.12.

## 10. The `typ.Any`s on the signatures K3 touches (planned; the build's `k1/any_table.py` gives the record)

**Revision 2:** also removed, `_check_stacks.sample` (now the union written out, §5.1 (d)) and
`_require_index_members.index` (`typ.Sequence[typ.Any]` becomes the members' exact type, §5.4 (c)); annotated where
there was none, the uniform `_check_sample`'s `sample` (§5.11). Left, with the reason: `_data_space_arrays.value` (its
comment changes, its form is read by the layout and K5 rewrites the engine's reading, decision 64); the reference's
`sample` (exempt). `w_one_hot_step.index` was `NDArray` (false on ragged) and becomes the union written out.

**Removed (about 15):** the six of the deleted `jets` checkers (`_require_input_jets.ww`, `check_sample.sample`,
`_check_of_type_of_z.sample` and `.value`, `check_data.sample` and `.y`); the engine's `sample`; `_read_setting`'s
`sample` (its comment changes); the batch's six (D9). (`_data_space_arrays`' `value` stays `typ.Any`: revision 2's
paragraph above, M9.)
**Left on touched signatures:** `_check_y.value` and `_check_full_weight.value` if their comments change (K5 rewrites
them: decision 64); `_take_data_space.value` is not touched. **Not touched:** the engine's other arguments and the
steps (K5).
