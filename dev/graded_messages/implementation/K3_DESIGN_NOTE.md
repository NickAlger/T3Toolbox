# K3 design note: the ragged layer takes sequences only

Implementer, 2026-12-01, on `graded-messages` at `569baaa6` (K2 committed at `8771fe33`; the tree clean). **Revision 0**
(first draft, for the design review). Plan phase: nothing under `t3toolbox/`, `tests/`, `docs/` or `examples/` is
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
**215 test nodes in 29 files** (142 failed, 73 with failed subtests; 6,717 subtests, 5,004 of them two oracle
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

| | what | recommendation |
|---|---|---|
| O1 | the wording `vectors[i]` for a user who called `x.probe(ww)` (decision 89) | keep (§3.9) |
| O2 | `dense_entries` takes the tuple (the plan names "the dense reference", which is `sampling_definitions`) | yes (§3.6) |
| O3 | the engine's container refusals K3 does not otherwise touch (`_check_form` of a held variable, `frame_form`) keep their `ValueError` until K5 | yes (§3.7) |
| O4 | two pages' definitional lines on the index (`entries_apply_probe.md:61`, `glossary.md:419`) changed in K3, not P19 | yes (§6) |
| O5 | a released call form refused: `x.entries(np.array([9, 4, 7]))`, `x.entries(rows)` of shape `(d,)+W` | refuse, as planned (§3.12) |
| O6 | the message's "got one array (packed)" for a ragged user | keep |

---

## 1. What K3 changes, file by file

| file | what |
|---|---|
| `backend/sampling_variables.py` | the engine's **ragged path**: the sample (probe, apply), the index (entries) and a probe `y` / full weight must be sequences (a single array: `TypeError`, §3.4); a ragged index is read member by member (`W` off `index[0]`, `d` its length; each member `xnp.asarray`'d, kept as a tuple through the per-site loop: no stack); `_data_space_arrays` refuses an array for a probe object on the ragged layout and a sequence for apply/entries data with a `TypeError` (§3.7); a private `_require_layout(frame, layout, function, twin)` (§3.2); the `sample` signature comment and parameter text; the module docstring's sentences on the index |
| `backend/sampling_steps.py` | `w_one_hot_step`: the index as given (a tuple on ragged, unpacked by `packing.unpack_index` on uniform before `index_to_one_hot`, then stacked as today); the entries leaf's texts (`index[i]`, unchanged code) |
| `backend/probing.py`, `apply.py`, `entries.py` | every `t3_*` and `tv_*` that takes an object calls `sampling_variables._require_layout(..., 'ragged', name, twin)` first (§3.2); the entries functions' `index` signatures and texts; `t3_entries_ambient_transpose` takes the tuple (one-hots by member); the ambient transposes of probe and apply refuse a single `ww` / probe `c` (§3.3); `dense_probe`, `dense_apply`, `dense_entries` likewise, `dense_entries` indexing with the tuple itself (`T[(Ellipsis,) + tuple(index)]`) |
| `backend/jets.py` | `check_sample`, `check_data`, `_check_of_type_of_z`, `_require_input_jets` deleted (`__all__`, the module docstring's "Checkers" bullet); `index_to_one_hot(index, shape)` takes the tuple (`TypeError` for one array, naming `tuple(index)`; its members read by `packing`'s reader) |
| `backend/packing.py` | `_check_against_z`: a probe object read mode by mode is a tuple or a list (one array: `TypeError`); a sequence where one array is due: `TypeError` (§3.7); its docstring (no longer names `jets._check_of_type_of_z`) |
| `backend/fitting.py` | `LeastSquaresBatch.check` from `packing`'s checkers, three-way on the kind (§3.8); `_w_axes`, `_W`, `take` read a ragged index (a tuple) and a packed one (an array); the class docstring's `sample` and `y` bullets; `_y_metric_y_terms`' ragged branch refuses a mode-leading array (by the core) |
| `backend/uniform_fitting.py` | `pack_batch`: a ragged entries index packed with `packing.pack_index`, a packed one kept; `pack_sample`'s entries branch likewise (its texts) |
| `backend/sampling_definitions.py` | the dense reference takes the index as a tuple (exempt from the `typ.Any` audit) |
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

---

## 3. The design, function by function

### 3.1 The rule, and where each check happens

**The rule of the ragged layer** (plan §1.1, §1.5; notes §4): a per-mode object is a tuple or a list of `d` arrays.
The entries index is `d` integer arrays of one shape `W` exactly (not broadcast); a member may be an array, a Python
integer or a (nested) list of integers (numpy reads each with `asarray`). A single array, of any rank, where a
sequence is due is a **`TypeError`** (a wrong container: the layer's rule since K2, decision 85(c)); a wrong count,
shape, size or dtype a **`ValueError`**.

**Who checks what, on each path** (no checker twice on one path; nothing missing for a backend user):

| path | the container (sequence, not one array) | the count, shapes, widths, dtype | the layer of the object |
|---|---|---|---|
| frontend method (`x.probe(ww)`, `x.entries(idx)`, `v.entries(idx)`, ...) | `packing.check_vectors` / `check_index` (first) | the same checker: `d`, every `N_i`, one `W`, the jet axes, integer dtype | by construction (a `TuckerTensorTrain` holds tuples) |
| backend face (`t3_probe`, `tv_entries`, ...) called directly | the engine (§3.4) | the engine's own structural reads (`d`, `W` agreement, `N_i` against `D[i]` on ragged, the stacks); not the dtype of an index beyond numpy's own gather | `_require_layout` in the face (§3.2) |
| the engine called directly | the engine (§3.4) | as above | read, not required (the engine serves both layers) |
| ambient transposes, `dense_*` (no object) | the function (§3.3) | the function's own reads | none (no object) |
| the batch | `LeastSquaresBatch.check` (packing's checkers) where the frontend enters; the engine on every query | the checkers; the engine | `prepare_batch` (`_is_packed`, §3.8) |

On a frontend path the container is therefore stated twice, once by the checker and once by the engine (one
`isinstance`); the checker raises first, so the engine's is the backend user's. The checkers stay checkers: no
backend function calls them (`packing`'s module docstring and `test_jets.TestCheckers.test_no_backend_module_calls_a_checker`
hold), the frontend does, as today.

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
(`ww`; the probe `c`; the `index`) with a `TypeError` naming the fix, by `packing._form`. `dense_entries` becomes
numpy's own indexing, `T[(Ellipsis,) + tuple(index)]`, then `C + W -> W + C` as today; the ambient transpose of
entries builds its one-hot factors member by member (`xnp.eye(N_i)[xnp.asarray(index[i])]`).

### 3.4 The engine's ragged path

In `sampling_variables`, after `_closure_facts` (which reads the layout) and before anything reads the sample:

- **ragged layout:** `packing._form(sample) != 'ragged'` → `TypeError`: for entries *"sampling_variables: on a ragged
  frame the entries index is a tuple or a list of d integer arrays, each of shape W (numpy's multi-index); for one
  array of shape (d,)+W, pass tuple(index); got ..."*; for probe and apply *"... the input jets are a tuple or a list
  of d arrays; for one packed array of shape (d,)+F_in+W+(N,), unpack it with packing.unpack_vectors(packed,
  mode_sizes); got ..."*. A probe `y` or full weight given as one array: the same, from `_data_space_arrays` (§3.7).
- **the index's `d` and `W`:** `len(index)` against `d` (today `np.shape(index)[0]`, `:1971`), `W = np.shape(index[0])`
  (today `np.shape(index)[1:]`, `:1078`). Reading the members' shapes, not the tuple's, also works on a tuple of
  traced arrays (numpy cannot convert a tuple of tracers; measured on the prototype under `jax.jit`).
- **the members:** converted with `xnp.asarray` one by one (a Python integer or a list becomes an array), kept as a
  tuple: the per-site loop on the ragged layout reads `index[i]` from a tuple as from an array (`_run`, `_at_sites`),
  and the dtype rule is unchanged (the index is never counted or cast, `_INTEGER_ARGUMENTS`). No stacking: the
  ragged layer has no `(d,)+W` array inside it either.
- **the `'w'` echo:** for probe and apply the sample is returned as given (a sequence); for entries `w` is
  `w_one_hot_step`'s.
- **unchanged:** the uniform path (K5); the members' agreement in `W` beyond what the gather needs is the checkers'
  (`check_index`), as the mode sizes are today (the engine's docstring says so).

### 3.5 `index_to_one_hot` and `w_one_hot_step`

```python
def index_to_one_hot(
        index:  typ.Sequence[NDArray],  # index^d: len=d, elm_shape=W, int; a member may be an int or a list
        shape:  typ.Sequence[int],      # the mode sizes N_i, len=d
) -> typ.Tuple[NDArray, ...]:           # e_index: V_i, len=d, elm_shape=W+(Ni,), in the default float dtype
```

A tuple or a list of `d` members, read by `packing._require_index_members` (integer dtype, one `W`; the K2 reader,
so one statement of the rule); one array, of any rank, is a `TypeError` naming `tuple(index)`; a count other than
`len(shape)` a `ValueError`; the range check and the numbers unchanged. Ragged only (plan §12.4).
`w_one_hot_step` passes the index as the engine holds it: the tuple on ragged; on uniform (`(d,)+W`, until K5)
`packing.unpack_index(index)` first, then stacks the vectors as today (K5 replaces it with one comparison, plan §6).

### 3.6 The dense reference

`sampling_definitions._setting` takes the entries index as a tuple or a list (one array: `TypeError`), one-hots member
by member. The module is exempt from the `typ.Any` audit; its signature comments say `index^d: len=d, elm_shape=W`.
**O2:** `entries.dense_entries` is the other dense function of the index; the plan's sentence "the dense reference
take ..." names `sampling_definitions`, but `dense_entries(T, index)` with `T = x.to_dense()` must take what
`x.entries` takes, or the doctests that compare them need two forms. Recommended: it takes the tuple (§3.3).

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
  the array itself, and left to K5 on the packed side). **O3:** the other engine container refusals (`_check_form` of
  a held variable, `frame_form`) keep their `ValueError` until K5 rewrites them: K3 does not otherwise touch them.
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

**The readers.** `_w_axes` (where `W` starts, how many axes) for entries: a ragged index `(0, np.ndim(index[0]))`,
a packed one `(1, np.ndim(index) - 1)`; `_W` reads `np.shape(index[0])` or `np.shape(index)[1:]` (a member may be
a Python int or a list: `np.shape` reads both; under `jit` a member is a tracer and `np.shape` reads its static
shape). `take`: a ragged index is drawn member by member, `tuple(_flat_gather(xnp.asarray(member), 0, n_w, indices)
for member in index)` (a tuple: numpy's multi-index; the probe sample's list stays a list as today); a packed one as
today. The form is read by the container (plan §1.1), so the batch is still one class for both layouts (K4's
frontend batch wraps it).

**`pack_batch(batch, N=None)`**: an entries batch's ragged index is packed with `packing.pack_index` (no width: an
index has no edge, `N` unused); a packed one is kept, as every packed member is. `pack_sample('entries', ...)` does
the same (its last library caller is `pack_batch`; it goes in K5). Its docstring's "The entries ``index`` ... is not
packed" becomes "is packed with `pack_index`".

**`prepare_batch` / `_is_packed`** (`t3toolbox/fitting.py:585`): an entries batch whose index is one array is packed
(as one whose sample is one array, today, for probe and apply), so it is neither checked nor packed again for a uniform
point; for a ragged point its `check` refuses it (`TypeError`, naming `tuple(index)`). `_is_packed` goes in K4.

### 3.9 The ragged frontend

Each sampling method of `TuckerTensorTrain` and `T3Tangent`: `packing.check_vectors(ww, order, self.shape)` or
`packing.check_index(index, self.shape)` (the ambient transposes: `_sample_shape(ww)` and `shape`, as today), then
the backend face. The entries methods take `index` as given (no `_as_index`), annotated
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

| released call | after K3 |
|---|---|
| `x.entries([9, 4, 7])`, `x.entries((9, 4, 7))`, `x.entries([i0, i1, i2])` (arrays of one shape), a nested list `[[...], [...], [...]]` | runs, the same numbers |
| `x.entries(np.array([9, 4, 7]))`, `x.entries(np.array(rows))` (`(d,)+W`), a jax array | `TypeError: index must be a tuple or a list of 3 integer arrays, one per mode, each of shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got one array (packed)` |
| `x.entries_corewise_transpose(...)`, `entries_corewise_tangent`, `entries_corewise_hessian`, `entries_ambient_transpose`, `v.entries`, `v.entries_transpose` with one array | the same `TypeError` (their argument orders already changed in this release) |
| `t3toolbox.backend.entries.t3_entries(x, index_array)` (public in 2026.5.0) | the engine's `TypeError`, naming `tuple(index)` |
| `t3_entries(ux.data, ...)`, any `t3_*` on a uniform point | `TypeError` naming the `ut3_*` twin (2026.5.0 ran it and mirrored) |
| the optimizers' old call form with an entries `sample` (array or nested list) | runs, the same numbers (the translation) |
| `ux.entries(...)` (uniform) | unchanged until K4 |

Not released, so no user: `index_to_one_hot`, `dense_entries`, `LeastSquaresBatch`, `jets`, `packing`.

---

## 4. The texts

`k3/prose_edits.md` holds every public text K3 changes, before and after. In full now: `TuckerTensorTrain.entries`
(its doctest shows `x.entries(idx)` and `x.to_dense()[idx]` on one object, `np.nonzero`'s, and the refusal of one
array with `tuple(rows)` beside it; run on the prototype), `index_to_one_hot`, the signature comment of every ragged
index argument, the engine's `sample`, the batch's texts, the page and the example. Listed with what changes, to be
written in full and reviewed before part A is built (K1's practice, decision 28): the engine's module and parameter
paragraphs, `jets`' "Checkers" bullet, `packing`'s nine "no backend function calls" sentences (D12), `pack_batch`,
`T3Tangent.entries` / `entries_transpose`, `dense_entries`, the ambient transposes' and the frontend methods'
`Raises`. No text names a slice or a part.

---

## 5. The tests

### 5.1 New tests, and what each is checked against (never the engine against itself)

| test (file) | establishes | against |
|---|---|---|
| `TestTheIndexIsATuple` (`tests/test_frontend_sampling.py`, new class) | `x.entries(idx)` for `idx` from `np.nonzero`, `np.unravel_index`, a tuple of ints, a list of ints, a list of nested lists, a tuple of jax arrays, `W = ()`, `(5,)`, `(2, 3)`; stacked `C` | `x.to_dense()[(Ellipsis,) + idx]` moved to `W + C` (numpy's own indexing) and an index loop over `np.ndindex(*W)` written out |
| the same class, the transposes and tangent | `entries_corewise_transpose`, `entries_corewise_tangent`, `entries_corewise_hessian`, `entries_ambient_transpose`, `T3Tangent.entries` / `entries_transpose` on a tuple equal the same call on the K3-before form through the apply kind at `index_to_one_hot` | the apply kind at one-hots built by `np.eye(N_i)[idx[i]]` in the test (not `index_to_one_hot`), and the dense tensor for `entries` |
| refusals, cell by cell | one array (`(d,)+W`, `(d,)`, 0-d, jax) → `TypeError` naming `tuple(index)`; `d - 1` members → `ValueError`; a float member → `ValueError`; members of two shapes (`(3,)` and `(1,)`, which numpy would broadcast) → `ValueError`; a generator → `TypeError` | written-out table of (input, exception type, a word of the message) |
| `TestRaggedFacesRefuseAUniformObject` (`tests/test_sampling_functions.py`) | each of the 18 ragged faces given a uniform point or frame raises `TypeError` naming its twin; the twin given the same object runs | the list of faces read off the three modules' `__all__` (the test fails if a face is added without a row) |
| `TestTheRaggedEngineTakesSequences` (`tests/test_sampling_variables.py`) | on a ragged frame: a packed sample (probe, apply), an array index, a mode-leading probe `y` or full weight → `TypeError` with the named fix; a list index and a tuple index give the same values; a tuple of traced members under `jax.jit` | the dense reference (`sampling_definitions`) on the tuple; the refusals by a table |
| `index_to_one_hot` (`tests/test_jets.py`) | the tuple; ints and lists as members; one array refused; members of two shapes refused | `np.eye(N_i)[idx[i]]` written in the test |
| `dense_entries` (`tests/test_sampling_entries.py`) | `dense_entries(T, idx) == T[(Ellipsis,) + idx]` moved | numpy indexing in the test |
| the batch (`tests/test_oracle_data_space.py`, `TestCheckBatch`) | `check` agrees with today's on the 172 cases of `r2_usage.py` A (the index given as a tuple), a packed probe `y` refused with `TypeError`, an array index refused | the verdict table of `k2/reviewer_tools/r2_usage.py` (moved into the test as a written-out table, no dev import) |
| the batch's readers | `n_measurements`, `take` on a ragged index (ints, lists, arrays; `W = ()`, `(4,)`, `(2, 3)`) equal `take` on the packed index, member by member | `pack_index` of the result; `np.ravel` + fancy indexing in the test |
| `pack_batch` | a ragged index packed to `np.stack`, a packed one kept (`is`) | `np.stack` in the test |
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

**How it is converted, and how no test is weakened.** By a script of pasted (before, after) pairs, each asserted to
occur once (`k3/convert_tests.py`), every pair in the review. The audit (`k3/conversion_audit.py`): every changed test
line differs from its old form only by `tuple(...)` around an index argument, an index built as a tuple, `ValueError`
→ `TypeError` in an `assertRaises` whose input is a container, or a face → its twin; anything else is listed and read
by hand in the handover. A converted test checks the same thing: the expectations (`assert*` lines) are unchanged,
which the audit verifies by comparing the `assert` statements of each changed test before and after
(`ast`-normalized). A test that tested broadcasting between index rows, or an array index as such, does not convert:
it becomes a refusal row.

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

### 7.1 Parts (on a side branch `k3-wip`, as K1; each part reviewed and committed there; squashed at the end)

**Part A, the backend's ragged layer** (the tree red at its end by a recorded list): `packing._check_against_z`;
`jets` (the four deletions; `index_to_one_hot`); the engine's ragged path and `_require_layout`; `w_one_hot_step`; the
18 faces; the ambient transposes and the dense functions; the dense reference; the batch (`check`, readers, `take`),
`pack_batch`, `pack_sample`; the frontend's checks (`tucker_tensor_train.py`, `manifold.py`, the uniform frontend's
`_check_sample`), `_is_packed`, the translation; their texts (prose §1 to §5) and the library doctests. The new tests
of §5.1. **Red at its end:** the measured list of §2 less what the library's own edits turn green; recorded by a run
(`k3/partA_EXPECTED_RED.txt`, per subtest, each with its cause), the page and the example included.

**Part B, the tests converted** (`k3/convert_tests.py`, the audit), the page and the example, the two definitional
lines. **Green at its end:** the full gate.

Why two parts and not one: the library edits are about 300 lines over 15 modules and the test conversion 215 red nodes
over 29 files (§2); reviewing them apart keeps the library diff readable, and the red list between
them is the evidence that every break is one of the measured causes. Why not more: the library changes are one
rule in one layer; splitting it would leave a tree where the frontend checks one form and the engine accepts the
other.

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
- **D10. Two parts** (§7.1).
- **D11. The test conversion is a script of pasted pairs with an audit of the asserts** (§5.2), as K1's part 4.
- **D12. The checkers are called by one backend function, the batch's `check`, as the old ones were.** `packing`'s
  module docstring and its eight checkers' "no backend function calls it" become "no backend function calls it but
  :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker" (the old checkers' own words); the
  two scan tests that pin who calls a checker (`test_jets.TestCheckers.test_no_backend_module_calls_a_checker`,
  `test_packing.TestTheModule.test_no_backend_module_but_packing_names_its_checkers`) allow `fitting.py`'s calls of
  `packing`'s checkers in place of `jets`' (the allowance moves; it does not widen).

## 9. Open points for the orchestrator

- **O1 (decision 89).** `vectors[i]` in `check_vectors`' messages for a user who called `x.probe(ww)`. Recommended:
  keep (§3.9); the alternatives need a public keyword or change K2's signed-off messages.
- **O2.** `dense_entries(T, index)` takes the tuple, as `x.entries` (§3.6). Recommended: yes.
- **O3.** The engine's other container refusals (`_check_form` of a held variable, `frame_form`) keep their
  `ValueError` until K5 rewrites the engine's reading of the forms. Recommended: yes (K3 does not otherwise touch them).
- **O4.** Two definitional page lines in K3 (§6). Recommended: yes.
- **O5. A released call form is refused:** `x.entries(np.array([9, 4, 7]))` (one grid point given as a 1-d array) and
  `x.entries(rows)` with `rows` of shape `(d,) + W`. The plan's rule refuses both ("a single array is refused"); the
  message names `tuple(index)`, the doctest shows it, and the translation keeps the optimizers' old form running.
  The alternative (reading a 1-d integer array of length `d` as one point) is a guess by shape, which the plan's
  second principle rules out. Recommended: refuse, as planned; P19's upgrade note carries the line.
- **O6. The message's last words, "got one array (packed)",** come from `packing._given` and use the module's word
  for the form; for a frontend user of the ragged layer "packed" may read as jargon. Recommended: keep (the hint
  before it, "pass tuple(index)", is the actionable part, and one wording across the layer).

## 10. The `typ.Any`s on the signatures K3 touches (planned; the build's `k1/any_table.py` gives the record)

**Removed (about 15):** the six of the deleted `jets` checkers (`_require_input_jets.ww`, `check_sample.sample`,
`_check_of_type_of_z.sample` and `.value`, `check_data.sample` and `.y`); the engine's `sample`; `_read_setting`'s
`sample` and `_data_space_arrays`' `value` (their comments change); the batch's six (D9).
**Left on touched signatures:** `_check_y.value` and `_check_full_weight.value` if their comments change (K5 rewrites
them: decision 64); `_take_data_space.value` is not touched. **Not touched:** the engine's other arguments and the
steps (K5).
