# K3 reviewer's prenotes: my own first look, before the design note

Reviewer (Claude), 2026-12-01, on `graded-messages` at `569baaa6` (library = `8771fe33`, K2; tree clean but for the
maintainer's untracked files). Written before the implementer's `K3_DESIGN_NOTE.md` exists, so that the review is not
anchored on it (I did not open `k3/k3_sites.py`, the implementer's file that appeared while I worked). Every
`file:line` is at `569baaa6`. Nothing in the repository changed but this file and `k3/reviewer_tools/`.

**Read.** `K_BRIEF.md`, `BRIEF.md`; `CLAUDE.md`; `PACKING_PLAN.md` whole, closely §1, §3.1 to §3.3, §4.2 to §4.4, §5,
§7 K3 to K5, §8; `PACKING_PLAN_NOTES.md` §4, §7 to §9; `K_ORCHESTRATOR_HANDOFF.md` §0; `LOG.md` from "The packing
sub-arc starts" (the K0, K1-complete and K2-complete entries); `K_ARC_DECISIONS.md` whole; `K_REVIEWER_CARRYOVER.md`
(twice); `K2_HANDOVER.md`; `k2/REVIEWER_PRENOTES.md` (the form); `backend/packing.py` whole. The docs pages the brief
lists I knew from `CLAUDE.md`'s summaries and read only where K3 touches them.

**Traced** (the library, down to the steps):
- `TuckerTensorTrain.entries` (`tucker_tensor_train.py:3458`) -> `_as_index` (`:63`, `np.asarray` of anything not an
  array) -> `jets.check_sample('entries', ...)` (`jets.py:1717`; the array branch `:1806-1814`) -> `entries.t3_entries`
  (`entries.py:35`) -> `sampling_variables` (the entries count check `:1969-1973`, `_read_setting` `:1062` reading
  `W = np.shape(sample)[1:]` at `:1077`, the cast `xnp.asarray(index)` at `:2020`) -> the steps `xi_gather_step`,
  `w_one_hot_step`, `V_scatter_step` (`sampling_steps.py:831-905`) -> `jets.index_to_one_hot` (`jets.py:1596`).
- `TuckerTensorTrain.probe` and `probe_ambient_transpose` (`_sample_shape`, `:71`; `:3814`) -> `jets.check_sample`
  -> `jets._require_input_jets` (`jets.py:1683`) -> `probing.t3_probe` -> the engine's `_check_stacks` (`:1103`).
- `entries_ambient_transpose` (frontend `:3933`; backend `entries.py:63`, no engine: `xnp.array(index)`, `eye(N)[index[i]]`
  then `apply.t3_apply_ambient_transpose`); `dense_entries` (`entries.py:287`).
- `T3Tangent.entries` / `entries_transpose` (`manifold.py:876`, `:957`) -> `tv_entries`, `tv_entries_transpose`.
- `__add__` (`tucker_tensor_train.py:1949`) -> `t3_linalg` (the arithmetic, for the style; K3 does not touch it).
- The uniform frontend: `UniformTuckerTensorTrain.entries` (`uniform_tucker_tensor_train.py:400`) -> `t3._as_index` ->
  its `_check_sample` (`:52`, which calls `jets.check_sample`) -> `ut3_sampling.ut3_entries` -> the engine's uniform
  path (`_uniform_index`, `sampling_variables.py:1557`); `uniform_manifold.py:610`, `:700` likewise.
- The fitting layer: `LeastSquaresBatch` (`backend/fitting.py:70-320`: `check` `:192` built on `jets.check_sample`,
  `check_data`, `_check_of_type_of_z`; `_w_axes` `:237`, `_W` `:247`, `take` `:260`, `_flat_gather` `:45`); the oracle's
  `_y_metric_y_terms` (`:347`, "a mode-leading array included" on a ragged frame); `uniform_fitting.pack_sample` /
  `pack_batch` (`:39`, `:62`, the entries index kept as given); `t3toolbox/fitting.py` `_is_packed` / `prepare_batch`
  (`:585`, `:592`); the translation `t3toolbox/optimizers.py` `_old_fit` (`:193`, entries derivatives through
  `index_to_one_hot` at `:240-241`), `_old_draw`, `_translate`, `_frontend_draw` (`:132`).
- The dense reference `sampling_definitions._setting` (`:251`, the entries one-hot at `:280-281`) and `_z` (`:641`).
- `packing.py` whole (K2): `form_of`, `_index_member`, `_require_index_members`, `pack_index`, `check_index`,
  `_check_data`, `_check_against_z`.

---

## 1. My measurement of what K3 touches (by scan; `reviewer_tools/k3_scan.py`, record `scan_head.json` in scratch)

`python3 k3_scan.py <root>` (an `ast` scan of `t3toolbox/`, `tests/`, `examples/`, of the doctest code in every string
literal, and of every `>>>` session of `docs/*.md|rst` and `docs/contributor/`, fenced or not; 15 s). On `569baaa6`:

**A. Calls that take an entries index: 484.** By the class of the index expression: `array` 78, `seq` 16,
`scalar-seq` 16 (a literal of numbers), `unknown` 191 (a parameter, an attribute, a loop variable), `kind-variable`
183 (a call whose kind is a variable, `for kind in (...)`: may be entries).
- **Module doctests that pass one array to a ragged-layer function: 10 docstrings, 11 if `dense_entries` changes**
  (the plan measured 9): `entries.py` `t3_entries` (`:56`), `tv_entries` (`:108`), `tv_entries_transpose`
  (`:146-147`), `t3_entries_corewise_tangent` (`:185-186`), `_corewise_transpose` (`:228-229`), `_corewise_hessian`
  (`:272-273`), and `dense_entries` (`:336-357`, three examples); `jets.index_to_one_hot` (`:1644-1647`);
  `sampling_definitions.w` (`:989`) and `z` (`:2645`, `:2664`); the engine's docstring (`sampling_variables.py:1934-1936`).
  Plus `jets.check_sample`'s own (deleted with it). The three in `packing.py` are arrays on purpose (`unpack_index`,
  `check_index`'s refusal) and stay. The frontend doctests already pass tuples or lists (`(1, 2, 3)`, `[9, 4, 7]`).
- **Pages: one, the quickstart** `docs/getting_started.rst:57`, `x.entries(np.array([3, 1, 2]))` (CI's quickstart
  step). No `docs/*.md` page passes an index.
- **Examples: one**, `examples/fit_hilbert_from_entries_lbfgs.py`: `sample_indices` returns
  `np.array(np.unravel_index(...))` (`:114`), sliced `index_all[:, :N_TRAIN]` (`:195`), passed to `X.entries` (`:130`,
  `:217-218`) and `LeastSquaresBatch('entries', ...)` (`:145`). The tuple form loses the one-slice train/validation
  split: `tuple(m[:N_TRAIN] for m in index_all)`. The example should show the idiom.
- **Tests:** 20 files hold a statically-array index (31 test scopes); 73 scopes hold an `unknown` one. The exact
  count is dynamic: **`reviewer_tools/k3_witness.py`**, a pytest plugin that records the form and layer of every
  entries index reaching the frontend (`_as_index`, before conversion), the old checkers, the engine, the reference,
  `dense_entries`, `index_to_one_hot`, the batch and the ambient transpose. Validated on single files (no suite run):
  `test_sampling_entries` 7 nodes break, `test_manifold` 4, `test_least_squares_oracle` 8 (`TestQuery`, `TestTheBatch`,
  `TestTheEngineAdditions`, `TestTheMinibatchScale`), `test_sampling_definitions` 40 (34 through the reference, 33 of
  them also through `dense_entries`: fewer if `dense_entries` keeps the array). The whole count is a suite run with the plugin
  (`K3_WITNESS=... pytest tests/ -p k3_witness`): for the review, to compare with the note's "135".

**B. References to what K3 replaces or changes** (code 169, text 248): library code `jets.check_sample` 26 (the
ragged frontend 15 in `tucker_tensor_train.py`, 6 in `manifold.py`; the uniform frontend's `_check_sample` 1, itself
called 19 times in `uniform_tucker_tensor_train.py` and `uniform_manifold.py`; the batch's `check` 1; `jets` 3);
`check_data` 4, `_check_of_type_of_z` 3, `jets._require_input_jets` 2 (all in `jets` and the batch's `check`);
`_as_index` 14 (ragged 7: `tucker_tensor_train.py` 5 calls, `manifold.py` 2; uniform 6, which K3 must leave until
K4); `_sample_shape` 3; `index_to_one_hot` 6 (re-exported at `t3toolbox/__init__.py` and `t3toolbox/fitting.py`; not
in 2026.5.0, so no release note). Tests: `test_jets.py` `check_sample` 30, `check_data` 33 (`TestCheckers`, which K2
mirrored into `test_packing.py`); `index_to_one_hot` 22 in 9 files.

**C. The ragged layer's surface that takes a per-mode object, by parameter name: 124 functions (103 public)** in
`probing`, `apply`, `entries`, `jets`, `data_preparation`, `sampling_definitions`, `sampling_variables`, `fitting`, the
two ragged frontends. The refusal table (§3) exercises the public ones that K3's rule reaches.

**D. Shape reads off a container on a per-mode object: 70** (`jets` 26, `sampling_variables` 15, `probing` 9, ...).
Those that read the entries index through its container (`np.shape(sample)[1:]`, `np.ndim(sample)`,
`np.shape(index)[0]`) are right on a tuple **eagerly, by coincidence** (numpy stacks the tuple), and raise under
`jit` (`TracerArrayConversionError`, measured: §3, the jax rows). K3 must read members, never the container: the
engine `sampling_variables.py:1077`, `:1971`, `:2020`; the batch `fitting.py:241-251`; `index_to_one_hot`
`jets.py:1663-1666`; the reference `sampling_definitions.py:280`; `dense_entries` `entries.py:378-380`.

## 2. What the plan's K3 gets wrong or leaves open, for today's tree

### 2.1 The entries index as a tuple, against numpy at the edges (`k3_dense_index.py`)

The plan's reason holds where it claims to: a **tuple** of `d` integer arrays of one shape is numpy's multi-index,
and `x.entries(idx) == x.to_dense()[idx]` in every such case I tried (15 cases SAME, against an index loop: ints,
numpy and 0-d integer scalars, `uint8`/`int8`, `W = ()`, `(7,)`, `(2, 3)`, `(0,)`, negatives, duplicates, `np.nonzero`,
`np.unravel_index`, `np.indices`). **What the checker must refuse so that the two are the same object** (numpy reads
each of these otherwise, silently):
- **one array** (numpy: a fancy index on axis 0, `T[np.array([1,2,3])]` has shape `(3, 5, 6)`);
- **members that broadcast** (an int beside arrays, `W` of `(7,)` beside `(1,)`): numpy broadcasts, the library must
  not (the stack rule);
- **booleans, Python's included**: numpy reads a bool array as a mask and `True` as a new axis
  (`T[True, 0, 1]` has shape `(1, 6)`); **today the library reads `True` as `1`** (`np.asarray((True, 0, 1))` is an int
  array), in 2026.5.0 too (checked on `git archive v2026.5.0`): `x.entries((True, 0, 1)) == T[1, 0, 1]`. K2's
  `_require_index_members` refuses it (bool is not `np.integer`); the engine and `index_to_one_hot` must too, for a
  backend user;
- **fewer than `d` members** (numpy: partial indexing returns a sub-array), and **a slice, `Ellipsis` or `None`**
  (basic indexing): `_index_member` refuses these as dtype `object` (`ValueError`);
- floats (numpy refuses too).

**Caveats, to be documented, not refused:**
- **A list is not numpy's multi-index**: `x.entries([9, 4, 7])` is the entry, `T[[9, 4, 7]]` three slices along axis 0
  (and on numpy 1.22, the `tttt` floor, a list of sequences still reads as a tuple with a `FutureWarning`). "The same
  object" holds for tuples; the ruling accepts lists anyway (notes §4). The docstrings must not say "the same object"
  of a list.
- A **stacked** tensor: `x.entries(idx)` is `W + C`, `T[(Ellipsis,) + idx]` is `C + W`.
- `d = 1`: `x1.entries([3])` is a number, `T1[[3]]` a 1-vector (the list caveat again).
- **The points layout** (a list of `M = d` points, `np.argwhere` rows): read per mode by the library and by
  `T[tuple(...)]` alike, silently transposed from the user's intent. The tuple reduces the coincidence (an array is
  refused) and does not remove it (notes §4 say so).
- **Out of range under jax** (today, documented as "clamps silently under jax"): the ragged forward clamps (as jax's
  `T[idx]` does), the uniform forward reads the padding (zero; `_uniform_index`'s docstring), `index_to_one_hot` gives a
  zero vector, and the scatter of the transposes drops the update. Measured: at `idx = ((4, 1), (0, 6), (2, 3))` on
  `(4, 5, 6)` the ragged `entries` gives the clamped values, the uniform `[0, 0]`, and `<entries(x), c>` is 0.249 while
  `<x, entries_corewise_transpose(c)>` is 1.244 = 5/6 of Euler's 6 f: the adjoint pair breaks. Documented already
  (`entries.py:12-14`); not K3's to fix, but K3's texts should not claim the transposes are exact adjoints without the
  in-range condition.

### 2.2 What a user of 2026.5.0 meets after K3

In 2026.5.0 every entries entry point converted the index with `xnp.array(index)` (`git show
v2026.5.0:t3toolbox/backend/entries.py`, `:78`, `:107`, `:353`, `:381`), so **a tuple of `d` arrays was accepted
there too**, eagerly; only the one-array form goes. Entry point by entry point, an array index after K3:
- `x.entries`, `entries_corewise_{tangent,transpose,hessian}`, `TuckerTensorTrain.entries_ambient_transpose`,
  `T3Tangent.entries`, `T3Tangent.entries_transpose`: refused, `TypeError` naming `tuple(index)` (owed);
- the backend `t3_entries*`, `tv_entries*` (through the engine): refused by the engine's ragged path;
- `entries.t3_entries_ambient_transpose`: **no engine call** (`entries.py:79-85`): it must refuse by itself, or it keeps
  accepting both forms (the same meaning, but the layer's rule broken). For the design;
- `dense_entries(T, index)`: public, released, takes `(d,)+W` (its docstring examples). The plan does not list it.
  For the design: if the reason for the tuple is "the dense tensor and the library take the same object", the dense
  ground truth of entries should take the tuple, and refuse the array, in K3;
- the old call form (`gradient_descent(geometry, 'entries', index, ...)`): translated (`tuple(index)`, §4.4). **A
  tuple in the old form failed in 2026.5.0** (`AttributeError: 'tuple' object has no attribute 'shape'`, checked) and
  fails on the branch today (`ValueError`, `check_sample`); after K3 it runs. Not a regression either way;
- the uniform frontend (`ux.entries(array)`): unchanged in K3 (K4 keeps the array and refuses the tuple).

**Silent reinterpretation: none found.** An array of shape `(d,)+W` iterates to exactly its `d` members, so any path
that reads it as a sequence reads it right; a nested list means the same before and after (its outer level is the
mode, as `np.asarray` stacked it); a `(d, d)` array is refused. The only silent case is the points layout above, the
same in 2026.5.0, in K3 and in numpy. **The silent risk K3 creates is elsewhere: the batch's readers** (§2.3, R1).

### 2.3 The seam with the uniform layer, K3 to K5

The paths that cross from the ragged form to the uniform today, and what must hold at each between K3 and K5:
1. **`pack_batch` for entries** (`uniform_fitting.py:101`, today keeps the sample as given): from K3 a ragged index is
   a tuple, so it must `pack_index` it. And a batch already packed (an array index)? Today's probe and apply branches
   *keep* a packed sample (until K5); the entries branch should too, by the form, or K3's `pack_batch` refuses what
   `prepare_batch` hands it (next item). For the design.
2. **`prepare_batch` / `_is_packed`** (`t3toolbox/fitting.py:585`, K4's): `_is_packed` is `False` for every entries
   batch, so a uniform entries fit always checks and packs. From K3 a packed entries batch would be refused by
   `check_index` at `batch.check` (a `TypeError`) while a packed probe batch passes unchecked: asymmetric, and K4
   then *requires* the packed form for a uniform fit. **`_is_packed` should read the form of the sample for every kind
   in K3** (or the note says why a packed entries batch on a uniform fit is refused for one slice). The same in
   `_frontend_draw` (`check=False`, then `pack_batch`).
3. **The batch's readers on both forms.** One backend class holds both forms: ragged (a tuple index; a draw's
   source on a ragged fit) and packed (`(d,)+W`, after `pack_batch`; the default draw `flat_draw` calls `take` and
   `n_measurements` on it in every uniform fit, and the oracle's sums call `_W`). `_w_axes`, `_W`, `take` must
   dispatch on `form_of(sample)` for the entries kind as they do for probe and apply. **A reader that takes the
   ragged reading of a packed index (W from `sample[0]`, gathered at axis 0) gathers along the mode axis: wrong
   samples, and a wrong `n` in the minibatch scale `n / b`, silently** when the indices are small enough not to
   raise. Tests must draw from a ragged and from a packed entries batch with `d >= b` and `len(W) == 1`, where the
   wrong reading does not crash.
4. **The engine's uniform path** with a tuple index (a backend user calling `ut3_entries(ux.data, tuple)`):
   `_uniform_index` takes `np.asarray(index)` (works eagerly, fails under jit for a tuple of tracers). It is K5's to
   refuse; between K3 and K5 it converts, as `pack_if_ragged` does for samples. Nothing to change in K3, but K3's
   tests of the uniform seam should use the packed index.
5. **The uniform frontend's `_check_sample`** (`uniform_tucker_tensor_train.py:52`, K4's file) calls
   `jets.check_sample`, which K3 deletes. **K3 must touch it** (the plan's K3 does not say so): for a ragged sample
   `packing.check_vectors`; for the entries index, which is an array there until K4, `check_index(tuple(index),
   shape)` or `unpack_index` first. The uniform frontend's refusal of a bad ragged sample then changes type
   (`ValueError` to `TypeError` for a container): uniform tests may break in K3. To be measured.
6. **The translation**: `_old_fit` turns the old array into `tuple(index)` before the batch and before
   `index_to_one_hot` (`optimizers.py:240-241`); `_old_draw` goes through `_old_fit`. A uniform `x0` then reaches
   `prepare_batch` with a ragged batch: checked, packed by `pack_index`. Holds if item 1 holds.

### 2.4 The checks: where each happens

| path | the object | today | K3 (my reading of the plan) | to watch |
|---|---|---|---|---|
| `x.entries(idx)` (ragged frontend) | the index | `_as_index` (converts anything; fails under `jit` on a tuple of tracers), `jets.check_sample` (array: count, dtype), the engine's count | `packing.check_index` (form, count, integer dtype, one `W`), then the engine | the engine checks again (count): harmless, the frontend's message wins |
| `x.probe(ww)` | the sample | `jets.check_sample`, the engine's `_check_stacks` (`W`, `N_i`) | `packing.check_vectors`, the engine | messages say `vectors[i]` to a user who wrote `ww` (decision 89's question) |
| `x.probe_ambient_transpose(ww, c)` | the sample | `_sample_shape(ww)` (`()` for an array), `check_sample` with `shape = ()` | `check_vectors(ww, (), _sample_shape(ww))` | **`check_vectors` reads `shape` before the form**: an array then fails "shape has no mode", a `ValueError` (§3 owes a `TypeError` naming `unpack_vectors`); `_sample_shape` of a 0-d member leaks an `IndexError` |
| `t3_entries(x, idx)` (backend user) | the index | the engine: count only; dtype unchecked (a Python `True` read as 1); members' shapes via `np.asarray` (numpy 2's "inhomogeneous" message; numpy 1.x an object array) | the engine's ragged path: the form refused | **the engine must check the members itself** (integer, not bool; one `W` exactly): the backend user has no other check. One reader for it, K2's `_require_index_members`, not a second statement |
| `t3_entries_ambient_transpose`, `index_to_one_hot`, `dense_entries`, the reference | the index | their own `np.asarray` | each takes the tuple | the same member reader, or a stated reason |
| `t3_probe(ux.data, ww)` (a uniform object to a ragged function) | the point | runs uniform, returns packed (E6) | refused, naming `ut3_probe` | where: in each of the 21 faces, or an engine argument (a public signature change). For the design |
| `batch.check` (frontend `prepare_batch`) | sample, `y`, weights | `jets.check_sample` + `check_data` + `_check_of_type_of_z` + `_read_block_weight` | the `packing` checkers, a three-way branch on the kind (r2_usage A: agrees with today's on 172 cases) | the mode-leading `y` refused on a ragged batch |
| the oracle's sums (`_y_metric_y_terms`) | `y`, full weight | the core, "a mode-leading array included" on a ragged frame | the core, a ragged frame takes tuples only | the same refusal as the engine's, one wording |
| the default draw (`take`, `n_measurements`) | the index | `np.ndim(sample)` | per member (ragged) or per axis (packed) | no check, by design: the reader must be right on both forms (§2.3 3) |

**No path should meet two different rules for one object**, and none should meet none: the backend user's
`t3_entries` and `t3_entries_ambient_transpose` are the two where today's rule is numpy's.

### 2.5 The tests that break: mechanical or weakened

A conversion is **mechanical** when the same index values reach the library and the same assertion is made on the
result: `np.array(L)` -> `tuple(L)` or a literal of another container; `idx` -> `tuple(idx)`; an expected `ValueError`
for a wrong container becoming a `TypeError` by decision 85(c), its regex still naming the same defect. It is
**weakened** when an assertion, a `subTest`, a literal case or a regex is dropped, an `assertRaises` is broadened, a
refusal row becomes an acceptance, `W` shrinks to `()`, or a test is deleted without its property landing elsewhere
(the old `TestCheckers` rows: `k2_old_vs_new.py` maps each to `test_packing.py`). Over a hundred tests, I will verify
with two tools written now:
- **`k3_conversion_audit.py BASE NEW`**: per test function, assertions / `subTest`s / literal cases / `assertRaises`
  types and regexes before and after (any decrease flagged); per changed line, both sides normalized (containers
  dropped, `[` read as `(`, `TypeError`/`ValueError` as one `EXC`): equal is MECHANICAL, the rest printed to read.
  Self-tested on a synthetic diff: it flags a deleted test, a dropped regex, a dropped assertion and a dropped case,
  and classes `np.array([[...]])` -> `([...])` as mechanical.
- **`k3_mutants.py`**: six mutants of code K3 leaves alone (the gather reads the next column; the numpy and the jax
  scatter keep one of duplicates; `index_to_one_hot` does not wrap; the batch's gather in reverse; the uniform index
  wraps off by one), run on the tree before K3 and on K3's, **the kill sets compared node by node**: a node that
  killed a mutant before and does not after lost its bite in the conversion. Plus a slot for K3's own mutants, filled
  from the built text. Validated on `tests/test_sampling_entries.py` (M1 killed by 4 nodes, M2 by 6).

## 3. My tools (`k3/reviewer_tools/`), and what each showed on today's tree

Run with `PYTHONPATH=<tree> /home/nick/miniconda3/envs/t3toolbox/bin/python -B <tool>`.

| tool | what it is | today (`569baaa6`) |
|---|---|---|
| `k3_scan.py ROOT [--json] [--list CLASS]` | §1's scan, A to D | the counts of §1 |
| `k3_witness.py` (pytest plugin) + `summarize` | the form and layer of every entries index (and probe/apply sample) at the chokepoints, per test node | 4 single files run: 59 nodes break (§1); the suite run is for the review |
| `k3_refusals.py --mode today\|k3 [--jax]` | **every refusal K3 owes, with its exception type and the word its message must hold** (`tuple(index)`, `unpack_vectors`, the twin's name), and every acceptance with its value against the dense truth: the ragged frontend (7 entries methods x 17 bad indices, 13 good ones), the probe/apply samples, the backend faces and the engine, a uniform object to 8 ragged functions, the old checkers gone, the batch (`check`, `n_measurements`, `take` on a tuple, a list of lists, ints; `pack_batch`; a packed entries batch's `take`), the uniform seam (unchanged), the old call form, jax eager and `jit` | 300 rows: 158 already as owed, 130 for K3 to change, 12 OPEN (my view, for the design: a slice member; `dense_entries`; `pack_batch` of a packed index; the old form). Today a held `c` given packed to a ragged transpose is a `ValueError` ("the held Jp must be a tuple"), a packed `y` in the batch's `check` a shape error: both owe the form's `TypeError`. `--mode k3` is the check of the build |
| `k3_dense_index.py --api old\|new [--jax]` | §2.1: 27 index cases, each against an index loop and against numpy's `T[idx]`, classed SAME / CAVEAT / SUBSET / BOTH-REFUSE / WRONG; then `v.entries`, the ambient transpose (its dense CP sum against a loop scatter), the corewise and the tangent adjoint pairs, a stacked tensor, `d = 1`, jax eager and `jit` | `--api old`: 74 method checks pass; **one WRONG, the Python bools** (today's silent `True` = 1). `--api new` today: the 10 `jit` rows fail (`TracerArrayConversionError` in `_as_index`): K3 must make them pass |
| `k3_values_witness.py OUT --form old\|new`, `--diff` | **the witness of what K3 claims not to change: bitwise values** (exact bytes, dtype, shape) of every entries entry point at `W` of `()`, `(7,)`, `(2, 3)`, `C` of `()`, `(2,)`, `K = (3,)`, negatives included; the engine (`z`, `Jp`, `f`/`g` with both weights, `xi`/`mu`/`nu`, the held `Kp`, `sum_over_samples=False`); the reference; the batch's `check`, `n_measurements`, `take`, `data_metric`; the oracle ragged and through `pack_batch` uniform; the uniform frontend; the old call form (entries and its derivatives); probe/apply as the control | 134 records. **Today with `--form new` against `--form old`: only 6 differ** (the batch's `check` and `take`, `pack_batch`'s output form): the engine already takes a tuple eagerly. On K3's tree, `--form new` must equal today's `--form old` with **0 differences** (keep `scratchpad/k3_reviewer/wit_old.json`, or regenerate it from `git archive 569baaa6`) |
| `k3_conversion_audit.py BASE NEW` | §2.5 | self-tested |
| `k3_mutants.py TREE SCRATCH --tests ...`, `--compare` | §2.5 | validated on one file |

Earlier tools that still apply: `k2/reviewer_tools/r2_usage.py` (A: the batch's `check` rebuilt from the new
checkers, 172 cases), `k2_old_vs_new.py` (the old `TestCheckers` rows against the new checkers: the map for deleting
`TestCheckers`), `k1/reviewer_tools/r10_rule_table.py` (1,308 verdicts; its `check_data` column goes with the function:
refit it to the batch's `check`), `r2_message_witness.py` (the batch's `check` and the oracle's sums; its entries
sample must become a tuple on K3's tree, then the messages must be equal), `k2_surface.py` (the public surface).

## 4. The risks, ranked

1. **The batch's readers on the two forms** (§2.3 3): one class, two forms of the entries index from K3; a wrong
   reading of a packed index in `take` / `n_measurements` / `_W` gathers modes for samples and mis-scales the
   minibatch, silently. Every uniform entries fit with the default draw goes through it.
2. **The engine as the backend user's only check** (§2.4): the form, the count, integer and not bool, one `W`
   exactly; read member by member so that it runs under `jit` (today it does not, on a tuple). If the engine only
   refuses the array and keeps `np.asarray` for the rest, the backend user meets numpy's rules for broadcasting
   members and Python bools.
3. **The uniform frontend touched by K3** (§2.3 5): `_check_sample` must leave `jets.check_sample`; its refusal types
   change; tests of K4's files may break in K3. Unplanned scope.
4. **`prepare_batch` and `pack_batch` on a packed entries batch** (§2.3 1, 2): today's code keeps packed probe and
   apply samples; if the entries kind is made to refuse its packed form in K3, K4 reverses it.
5. **The tests' conversion** (§2.5): about a hundred and more; the witness gives the count, the audit and the
   mutants say whether each conversion kept its bite.
6. **The order of the checks in `check_vectors`** (`shape` read first): every ambient transpose given a packed sample
   gets "shape has no mode", a `ValueError`, from `_sample_shape`'s `()`. Small, but on a released entry point.
7. **The "same object" text** (§2.1): true of tuples, not of lists, not of stacked tensors; the docstrings K3 writes
   should say which.
8. **A ragged function refusing a uniform object**: 21 faces (7 per module) plus the reference; one helper and one
   wording, or 21 statements.

## 5. Questions I want the design note to answer

1. Where the engine reads the entries index on the ragged path: which checks (form, count, dtype not bool, one `W`),
   by which reader (K2's `_require_index_members`?), and that nothing reads the container's shape (runs under `jit`).
2. Where "a ragged function refuses a uniform object" is enforced: in each face (a shared private helper, its one
   message naming the twin), or by a new engine argument fixing the layer (a public signature: then for the
   orchestrator).
3. The batch: `_w_axes` / `_W` / `take` / `n_measurements` on a ragged and a packed entries index; the members
   normalized where (Python ints and lists in a pytree; `take` returning a tuple for a list: G2's canonical out?).
4. `pack_batch` and `prepare_batch` (`_is_packed`) on an entries batch already packed, between K3 and K4.
5. The uniform frontend's `_check_sample` and `t3._as_index` callers: what K3 changes there and why; the uniform
   tests that change.
6. `dense_entries`, `t3_entries_ambient_transpose`, `index_to_one_hot` (re-exported at the top level): the tuple, and
   their refusals.
7. The messages: `vectors[i]` for a user who passed `ww` (decision 89); the one wording of "pass tuple(index)".
8. The count of what breaks, by a run (the witness or its equivalent), against the plan's 135 / 9 / 1 / 1; the module
   doctests are 10 or 11 (§1), the page is the quickstart.
9. The old checkers' tests (`TestCheckers`, 63 references): deleted with a map to `test_packing.py`, row by row.
10. Python bools: refused everywhere (a recorded change of released behaviour: 2026.5.0 read `True` as 1).
11. The slice member and other non-integer members: `ValueError` (K2's `pack_index`) or `TypeError` (the container
    rule)? I expect K2's choice kept, for one rule.

## 6. Found outside the slice (for the orchestrator)

- `sampling_steps.py:795-829`: inside `H_readout_step`, after its `keep_W` return, a **nested, dead copy of
  `xi_gather_step`** with its banner comments (from P10, `fcb20bcd`; never called; the module-level one follows at
  `:831`). Harmless; a scripted-edit artifact. K5 edits this module.
- `sampling_definitions._setting` builds the entries one-hot with `xnp.eye(D[i].shape[1])` (`:281`): the Tucker rank on
  a stacked frame, not `N_i`. The reference documents "no `C`" (`:126`), so this is out of contract; but nothing
  checks it, and `sdef.f('entries', stacked_frame, ...)` returns a value of the wrong shape (`(1,)` for `C = (2,)`)
  with no error. K3 rewrites that line: `shape[-1]` costs nothing, or a refusal of `C`.

## 7. The checks I intend to run at the review

On the note: each question of §5 answered with its reason; every refusal of `k3_refusals.py` placed (where, which
type, which word); the scan's sites against the note's list (mine: §1); the seam (§2.3) item by item.

On the build, long runs first and detached: the suite `-v` with `k3_witness` (the per-node forms, and the tally
against `8771fe33`'s log); the mutants on both trees over the changed test files; then `k3_refusals.py --mode k3
--jax`, `k3_dense_index.py --api new --jax`, `k3_values_witness.py --form new` against today's `--form old` (0
differences), `k3_conversion_audit.py`, `r2_usage.py`, `r2_message_witness.py` (adapted), `k2_surface.py`; the floor
(`tttt`) on the changed test files; Sphinx `-W`; the quickstart, the page, the example (its output against today's).

**Scratch:** `scratchpad/k3_reviewer/` (`scan_head.json`, `wit_old.json`, `wit_new.json`, `refusals_today.txt`, the
witness records, `trees/base` = `git archive 569baaa6`, `v265/` = `v2026.5.0`).
