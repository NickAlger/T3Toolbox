# K6 design note: the remaining kind-switched helpers, ragged only; `aligned_padded_frame`

> **Revision 1 (2026-12-04, after `K6_DESIGN_REVIEW_r1.md`, NOT YET on three should-fix findings, "the design is right
> in substance", and the orchestrator's rulings, `K_ARC_DECISIONS.md` 161; answered in `K6_DESIGN_RESPONSE_r1.md`).**
> What changed: S1, the member's return is checked where the optimizers call it, in the library's words
> (`optimizers._aligned_padded_frame` is kept as that one call: §3.4, D9); S2, every function that pairs per-mode
> sequences by index checks their counts, and the frontend's probe face checks `y`'s widths against the sample's
> (§3.2, §3.3, D12); S3, `docs/aligned_padded_frame.md`'s paragraph and the scan of every sentence on the member's
> return (§6); m1 `X` defined; m2 a `PackedVectors` given to an apply face is told `.unpack()` too, and every fix is
> run to its end; m3 `order`'s role in the coordinate rescalings said; m4 `t3_unscale_coordinates` refuses a uniform
> `x` (D13); m5 recorded (§9). O1, O2, O3 ruled (§9). The table: 149 rows; the battery: 5,620 cases; both rerun on the
> revised prototype.
>
> **Status: revision 0 (2026-12-04, the K6 implementer, plan phase), on `graded-messages` at `533168b7` (the library is
> K5's `9bf45937`; the tree clean of library changes).** Nothing under `t3toolbox/`, `tests/`, `docs/`, `examples/` is
> changed. Texts: `k6/prose_edits.md`. Working files: `k6/` (below). Runs: on scratch copies only (a part-A prototype
> and a part-R prototype of `git archive HEAD`), single test files and scripts, no full suite; nothing left running.

**Sources.** `PACKING_PLAN.md` (whole; closely §1.4, §3.3, §4.3's last bullet, §5's K6 rows, §7 "K6", §8, §9);
`PACKING_REFACTOR.md` §2.6, §2.7 (C5), §2.9; `PACKING_PLAN_NOTES.md` (the kind-first names, §7); `K_ARC_DECISIONS.md`
(closely 85 (c) the exception rule, 89 and 94 numbers as 0-d arrays and the exact type, 92 no alias, 95 (b) the dead
copy, 97, 134 (C5), 154 and 155 a reach claim settled by a trace); `LOG.md` from "K0 complete" to "K5 complete";
`K4_partR_HANDOVER.md` §6; `K5_DESIGN_NOTE.md` §3.9 and `K5_partR_HANDOVER.md` §7 (what is carried into K6);
`K_IMPLEMENTER_CARRYOVER.md`; `K_BRIEF.md`, `BRIEF.md`; `TARGET_DECISIONS.md:318-327` (checking in the two tiers).

**Library traced first** (the maintainer's instruction). `TuckerTensorTrain.unscale_coordinates`
(`tucker_tensor_train.py:1180`) → `data_preparation.check_coordinate_scales` (`:706`) → `t3_unscale_coordinates`
(`:496`) → `_scaled` (`:107`); `fitting.rescale_coordinates` (`fitting.py:476`) → `jets._kind_and_order` (`:220`, →
`contractions._read_order`) → `check_coordinate_scales` → `data_preparation.rescale_coordinates` (`:391`);
`jets.derivatives_to_taylor` (`:1100`) → `_scale_slots` (`:273`) → `_arrays` / `_of_type_of_z` (`:249`, `:256`),
`_factorials`, `_lowest_precision_dtype`; `jets.prepare_probe_derivative_data` (`:1300`) → `_prepare_derivative_data`
(`:493`) → `_read_jet_axes`, `_read_block_weight`, `_scale_slots`, `_taylor_block_weight`; `jets.probe_data_metric`
(`:917`) → `_probe_pairs` (`:395`) → `_metric`; `jets.apply_data_metric` → `_apply_pair` (`:445`);
`data_preparation.data_block_norms` (`:130`) → `_block_norms_F`; `rescale_direction` (`:279`) → `_scale_jet`,
`_slot_factors`; `newton_cg(padded_from=, g0_reference='cone', timing=True)` → `optimizers._padded_start` (`:1050`) and
`_cone_reference` (`:1110`) → `_aligned_padded_frame` (`:1068`, its `inspect.signature` reading) → the members
`ManifoldGeometryOps.aligned_padded_frame` (`geometry.py:418`) and `UniformManifoldGeometryOps.aligned_padded_frame`
(`:966`) → `padded_frames._fv_aligned_padded_frame` / `uniform_padded_frames._ufv_aligned_padded_frame` (which already
return three, `seconds` `None` unless `timing`); `sampling_steps.H_tilde_step`, `H_tilde_dot_step`, `H_readout_step`
(the dead copies). Read whole: `backend/jets.py`, `backend/data_preparation.py`, `backend/packing.py`'s readers and
refusal endings, `fitting.py` to the batch, the members and the optimizers' alignment helpers.

**Working files** (`dev/graded_messages/implementation/k6/`; `reviewer_tools/` is the reviewer's):

| file | what |
|---|---|
| `k6_sites.py`, record `sites_533168b7.txt` | the scan (§2.1): every call of the five names with its kind and the name it maps to (code, module doctests, pages), every other reference by word |
| `today_verdicts.py`, record `today_verdicts_533168b7.txt` | what each function K6 touches accepts and says today (§2.2), on ragged, packed, `PackedVectors`, a single array, a number, wrong counts and shapes |
| `proto/jets_A.py`, `proto/prep_A.py`, `proto/fitting_A.py`; `proto_edit.py ROOT A`; `proto_edit_R.py ROOT`; `partT_pages_examples.py ROOT` | the prototype: part A (additive), part R (the end state), part T's pages and examples; the texts of `prose_edits.md` are theirs |
| `battery.py`, records `battery_inprocess_protoA.txt`, `battery_compare_base_vs_protoR.txt` | "bitwise: the computation moves" made testable (§2.3): 5,620 cases, old against new |
| `refusals.py`, record `refusals_protoR.txt` | every row of prose §0 with its whole message and its fix run to its end (149 rows) |
| `partT_compat.py` | for the measurement only: today's names as wrappers over the new functions, so that a run of today's tests on part R separates the call forms (part T) from what R changes on purpose (§2.4) |
| `dead_copies.py`, record `dead_copies_record.txt` | the nested copies in `sampling_steps.py`: what they are, that nothing reads them, the module's AST after their removal (§2.6) |
| `any_count.py`, record `any_count_protoR.txt` | the `typ.Any`s of the headers K6 writes, changes or deletes (prose §5) |
| `examples_base_vs_protoR.txt` | the six examples that call a K6 name, on the tree before and on the prototype |
| `make_prose_texts.py`, `render_replacements.py` | generate prose §2 and §3 from the prototype |

---

## 0. Summary

K6 finishes G3 for the data-preparation helpers and closes two seams of the earlier slices:

- **The five kind-switched helpers split by kind, ragged only** (plan §5): `derivatives_to_taylor` →
  `probe_derivatives_to_taylor`, `apply_derivatives_to_taylor`; `taylor_to_derivatives` → `probe_taylor_to_derivatives`,
  `apply_taylor_to_derivatives` (`jets`); `data_block_norms` → `probe_data_block_norms`, `apply_data_block_norms`,
  `entries_data_block_norms`; `rescale_direction` → `probe_rescale_direction`, `apply_rescale_direction`;
  `rescale_coordinates` → `probe_rescale_coordinates`, `apply_rescale_coordinates` (`data_preparation`); and the
  frontend's own `fitting.rescale_coordinates` → `fitting.probe_rescale_coordinates`, `fitting.apply_rescale_coordinates`
  (the check of the scales, then the backend). **Eleven backend functions and two frontend functions replace five and
  one.** The entries kind's converters have no successor: with no jets they returned the data as given.
- **Bitwise: the computation moves, it does not change.** Each new function calls the array-level core today's
  function calls, on the same arrays, with the array module chosen over the same inputs. Measured on the prototype:
  **5,620 cases** (two `d`, five jet shapes with a size-1 jet axis among them, four stacks, three dtypes, tuples and
  lists, input jets of three kinds of sizes, four forms of the length, jax eager and under `jit`; and K1's functions
  whose readers part R rewrites), every leaf equal in
  container, module, dtype, shape and bytes, and every leaf that was the input itself still the input itself (§2.3).
- **Ragged only, refused by container** (plan §3.3): a single array, or the frontend's `PackedVectors`, where one array
  per mode is due is a `TypeError` naming `packing.unpack_vectors` (or `.unpack()`); an apply or entries face given a
  tuple, a list or a `PackedVectors` is a `TypeError` naming its probe twin. **The data are read against the jet
  shape**: each array leads with `F` exactly, as K1's `prepare_*` already require. Today a size-1 jet axis is
  broadcast against the factorials silently (§2.2): the split, whose second reason is that the kind decides the
  check (plan §1.4), makes the check.
- **`aligned_padded_frame`** (plan §4.3, `PACKING_REFACTOR.md` C5): the two geometry members return four elements always,
  the seconds `None` unless `timing=True`; the optimizers pass `timing` always and the signature inspection goes
  (`import inspect` goes). `optimizers._aligned_padded_frame` stays as the optimizers' one call of the member and
  checks what it returns: a tuple of four, else a `ValueError` (a `TypeError` for no tuple) naming the geometry's class
  and the protocol, so `padded_start` passes no other shape on (S1, decision 161).
- **Carried into K6, each decided** (§3.5): `check_coordinate_scales` raises a `TypeError` for a wrong container (now
  named, `unpack_vectors` / `.unpack()`); every public function of `jets` and `data_preparation` given a `PackedVectors`
  raises a `TypeError` that names it and its fix (K4's C5, the raw-backend half; it reached a `ValueError` "has shape
  ()" or numpy's own errors); `t3_unscale_coordinates` refuses scales in another container and a uniform `x`, naming
  `ut3_unscale_coordinates` (no mixing, plan §1.1); every function that pairs per-mode sequences by index refuses a
  count mismatch (S2); the
  **three dead nested copies** in `sampling_steps.py` deleted (they are executed, never read; the module's AST is
  otherwise identical).
- **No released call form changes for the helpers:** none of the five, nor `check_coordinate_scales`, `jets`,
  `data_preparation` or `fitting.rescale_coordinates`, exists in 2026.5.0 (`git grep` on `v2026.5.0`: §3.6). The
  one released contract K6 changes is the geometry protocol's member: a custom `aligned_padded_frame` without `timing`
  stops working (it already broke on this branch, in P16, by the centers): **for the orchestrator**, O1.

**What breaks** (§2.4, by runs on the prototype): through today's names, **no library path**; the call forms of 93
test call sites in 10 files, 6 lines of `test_jax_absent`'s subprocess scripts, 15 example calls, 2 page doctests and 23
module doctests (part T converts the tests, the examples and the pages on part A's library; the module doctests are
part R's texts); by what R changes on purpose, **17 test nodes**, and 2 that pin a list part A extends (§5.2; the
21 nodes red through the wrappers, `k6/red_protoR_compat_nodes.txt`, 2 of them part T's `test_jax_absent`).

**Where the plan does not fit today's code** (§2.7; the plan predates K1 to K5): its K6 rows hold as to the split,
but (a) K1's helpers already refuse an array and describe a `PackedVectors` wrongly, so K6 changes their words; (b)
`t3_unscale_coordinates` takes per-mode scales and is in no row: by "no mixing" it refuses the other form (D2); (c) the
frontend's `rescale_coordinates` reads widths off the sample before anything checks its form (a packed sample gets a
misleading message about the scales today); (d) `data_preparation` must import `contractions` for the jet shape's one
reader (an import-graph test pins its imports); (e) "each new function against the function it replaces" cannot be a
permanent test once the old one is deleted (a test-local copy would compare the code with itself): it is the battery,
a record run per part, as K1's was; (f) §4.3's line on `aligned_padded_frame` does not mention the protocol's text, the
deleted inspection, the seven tests that pin it and the three-element return (§5.2), or the page that describes it
(`docs/aligned_padded_frame.md`, S3).

---

## 1. What K6 changes, file by file

| file | what |
|---|---|
| `backend/jets.py` | `probe_derivatives_to_taylor`, `apply_derivatives_to_taylor`, `probe_taylor_to_derivatives`, `apply_taylor_to_derivatives` (new); the readers `_is_packed_vectors`, `_require_ragged`, `_require_probe_data`, `_require_one_array` and the core `_factorial_scaled` (new, private); `derivatives_to_taylor`, `taylor_to_derivatives`, `_require_kind`, `_kind_and_order`, `_KINDS`, `_arrays`, `_of_type_of_z`, `_scale_slots` deleted; `_prepare_derivative_data` on the new readers and core; `_probe_pairs`' words (C1 to C4), `_apply_pair` through `_require_one_array` (C5), `_read_block_weight` and `derivative_block_weight_to_taylor` refuse a `PackedVectors` (C7), `affine_jet` likewise (C8); the module docstring's two paragraphs on the kind, its "Derivative data" bullet and its examples; four docstring sentences |
| `backend/data_preparation.py` | `probe_data_block_norms`, `apply_data_block_norms`, `entries_data_block_norms`, `probe_rescale_direction`, `apply_rescale_direction`, `probe_rescale_coordinates`, `apply_rescale_coordinates` (new); `_read_lengths`, `_read_direction_order` (new, private: today's inline code); `data_block_norms`, `rescale_direction`, `rescale_coordinates` deleted; `check_coordinate_scales`' `TypeError`s (D1); `t3_unscale_coordinates`' container check (D2); the module docstring and the docstrings that name a deleted function; imports `contractions` and `numbers`, and the readers from `jets` |
| `fitting.py` | `probe_rescale_coordinates`, `apply_rescale_coordinates` (new, the frontend's own); `rescale_coordinates` deleted; the re-exports: the nine new backend names in, the four old out; `__all__`; the module docstring's list |
| `tucker_tensor_train.py`, `uniform_tucker_tensor_train.py` | `unscale_coordinates`' texts: the new names; the ragged method's `Raises` (a `TypeError` for a container) and its doctest |
| `backend/geometry.py` | the two members: four elements always; their return annotations and texts |
| `backend/optimizers.py` | `_aligned_padded_frame` and `import inspect` deleted; `_padded_start` and `_cone_reference` call the member with `timing`; the `Geometry` protocol's text on the member; `newton_cg`'s timing sentence |
| `backend/sampling_steps.py` | the three dead nested copies (and their banner comments) deleted |
| `docs/fitting_and_optimization.md`, `docs/glossary.md` | part R: the timing caution's sentence on a custom member; the `ℓ` row's function name. Part T: the setup block's helper (one doctest block) |
| `docs/numerical_contracts.md` | part T: one doctest line |
| `examples/` (six files) | part T: the import and the calls of `taylor_to_derivatives` take the kind-first name |
| tests | §5 |

---

## 2. Measured on this tree

### 2.1 The scan (`k6/k6_sites.py`, stdlib `ast` + `doctest` + `re`; record `k6/sites_533168b7.txt`)

Calls of the five names, each with its kind and the name it maps to (section A), tallied (section B):

| where | `derivatives_to_taylor` | `taylor_to_derivatives` | `data_block_norms` | `rescale_direction` | `rescale_coordinates` |
|---|---|---|---|---|---|
| library code | 0 | 0 | 0 | 0 | 1 (the frontend's call of the backend) |
| module doctests | 5 (`jets`) | 3 (`jets`) | 7 (`data_preparation`) | 3 | 2 + 3 (`fitting` 2, `tucker_tensor_train` 1) |
| tests (`ast`) | 11 | 20 | 16 | 19 | 27 |
| `test_jax_absent`'s subprocess strings (by word) | 1 | 2 | 1 | 1 | 2 |
| examples | 0 | 15 (six files) | 0 | 0 | 0 |
| page doctests | 0 | 2 | 0 | 0 | 0 |

Of the 93 test calls, **34 pass the kind as a variable** (`kind`, or an expression); the rest a literal. The tests by
file: `test_data_preparation` 42, `test_dispatch` 22, `test_jets` 17, `test_sampling_typed` 4, `test_frontend_sampling` 2,
`test_type_laws` 2, and one each in `_derivative_data.py` (the shared helper of ten test modules), `oracle_sweeps/sweep_models.py`,
`test_block_sums.py`, `test_optimizers_frontend.py`. `check_coordinate_scales`: 1 library call (`TuckerTensorTrain.unscale_coordinates`)
and the frontend's; 10 test calls. The geometry member: called by `optimizers._aligned_padded_frame` only in the
library; 12 test calls (`backend/test_padded_start.py` 9, `test_dispatch.py` 3). The other session's pages
(`docs/howdoi/`) call none of these names.

### 2.2 What each function accepts and says today (`k6/today_verdicts.py`; record `k6/today_verdicts_533168b7.txt`)

| function (today) | ragged list / tuple | packed array | `PackedVectors` | apply: a tuple | a size-1 jet axis | one mode short |
|---|---|---|---|---|---|---|
| `derivatives_to_taylor('probe', ...)`, `taylor_to_derivatives` | tuple of `d` | **a tuple of `d` padded slices** (F7) | raw `TypeError: object of type 'PackedVectors' has no len()` | `'apply'`: **made into one array** (`asarray`): a tuple of equal shapes passes, its first axis read as the jet axis; probe data of unequal widths fail in numpy | **broadcast to `F`, silently** (`(1, 7, 5)` comes back `(3, 7, 5)`: the constant copied into every slot, then divided by `k!`) | a tuple of 2 |
| `data_block_norms('probe', ...)` | `(d,)+F` | `(d,)+F` (right only with zero padding) | raw `'PackedVectors' object is not iterable` | `'apply'`: made into one array | numpy's "all input arrays must have the same shape" | `(2,)+F` |
| `rescale_direction` | tuples | `y`: a tuple of padded slices | raw `not iterable` | `'apply'`: made into one array | scaled at its own sizes | `y` short, the sample not |
| `rescale_coordinates` (backend) | tuples | numpy broadcast `ValueError` | raw `not iterable` | **`'apply'`: the tuple returned as given** | (not read) | `y` short |
| `fitting.rescale_coordinates` | tuples | **a misleading scales message** (`scales[0] has shape (4,); expected (N_0,) = (6,)`: the widths read off a packed sample's slices) | raw `not iterable` | as the backend | (not read) | as the backend |
| `check_coordinate_scales` | passes | `ValueError ...; got a ndarray` | `ValueError ...; got a PackedVectors` | | | `ValueError ...; got length 2` |
| `t3_unscale_coordinates` | the tensor | numpy broadcast `ValueError` | raw `not iterable` | | | **a tensor with fewer Tucker cores** (documented) |

And K1's functions given a `PackedVectors` (the carried item): `prepare_probe_derivative_data`, `probe_jet_to_dual_jet`,
`probe_dual_jet_to_jet` say "a single array (packed for the uniform layout) is refused: unpack it with
packing.unpack_vectors(...)" (not what was given); `prepare_apply_derivative_data`, `apply_data_metric`,
`apply_jet_to_dual_jet` a `ValueError` "has shape ()" (`np.shape` of the object); `probe_data_metric` a `ValueError` "r
has shape ()", and for a `PackedVectors` full weight "pack both, or neither"; `entries_data_metric` numpy's raw `TypeError:
float() argument must be a string or a real number, not 'PackedVectors'`; `affine_jet` a raw `no len()`;
`index_to_one_hot` already names it (K3).

None of the bold rows is a released behaviour (the five functions are not in 2026.5.0). The size-1 jet axis is a
silent wrong answer on this branch: a wrong input (a jet axis of 1 where the jet shape says 4) gives a result of the
right shape with wrong numbers. K6 refuses it (J3, J5).

### 2.3 "Bitwise: the computation moves, it does not change", made testable (`k6/battery.py`)

A case is one call of today's function with its kind and one of the new function without, on the same inputs
(regenerated from a seed per case, so that `save` on the tree before and `compare` on the tree after see the same
arrays). Compared, leaf by leaf: the container (tuple, list, array, number), the array module, the dtype, the shape,
the bytes (`tobytes`: a signed zero or a `nan` pattern counts), and whether the leaf **is** an input leaf (today's
converters return an input as it is with no jets; `rescale_coordinates` returns the apply data as given).

The matrix: `d` 1 and 3; jet shapes `()`, `(1,)`, `(3,)`, `(1, 2)` and `(2, 0)` (whose box `(3, 1)` has a legal size-1
jet axis); stacks `W` of `(7,)`, `()`, `(2, 3)` and `W = (7,)` with a stack `(2,)` after it; float64, float32 and int64
(the converters and the norms); tuples and lists for probe; for the rescalings, input jets of the box, of a line
`(2,)*m` and of sizes of their own per mode, scales as a list and as a tuple, and the length as a number, a 0-d array,
a tuple per variable and a 1-d array; the entries kind's norms; a subset on jax float32, eager and under `jit` (the
arrays traced, the kind, the order and a Python length static). And, the same name before and after, **the K1
functions whose readers or body part R rewrites**, on legal inputs: `prepare_{probe,apply}_derivative_data` (with and
without a block weight and validation data: `_prepare_derivative_data` moves onto the new core), the three metrics'
two kinds and the four dual-jet converters with a block weight, and `affine_jet`. **5,408 numpy cases and 212 jax
cases.** (A `None` leaf is compared as `None`: the bytes of an object array are an address.)

Records: on the part-A prototype, both names in one process, **5,620 cases, 0 differ, none raised**
(`battery_inprocess_protoA.txt`); saved on `533168b7` (the old names) and compared on the part-R prototype (the new
names), **5,620 cases, 0 differ** (`battery_compare_base_vs_protoR.txt`). The entries kind's converters, which have no
successor, return the data as given (recorded by the same script).

This is evidence, not a permanent test (D4): the build runs `save` on the commit before each part and `compare` on the
part's tree, for A and for R.

### 2.4 The runs on the prototype (what breaks)

- **Part A alone** (additive; the touched test files of today, unchanged): 156 passed; **2 red, both pinning a list that
  part A extends**: `test_data_preparation.py::TestPublicNames::test_the_public_names_are_these_seven` (`__all__` exact)
  and `test_import_graph.py::TestImportGraph::test_the_jet_and_preparation_modules_import_downward` (`data_preparation`
  now imports `contractions`, for the jet shape's one reader). Part A updates both (§5.2).
- **Part R with today's tests through `partT_compat.py`** (today's names as wrappers over the new functions; the run
  over the 18 test files that reach K6's names or its changed refusals, and `test_dispatch.py`'s K6 tests by `-k`): every
  call-form test is green through the wrappers, so part T's conversion is a renaming; red, **what part R changes on
  purpose** (§5.2 lists them node by node): the tests of today's `kind` argument (an unknown kind, the entries kind
  refused by the rescalings: 4 nodes), `check_coordinate_scales`' exception type (3 nodes, 10 subtests), the frontend's
  names (1 node, 5 subtests), the member's arity and timing (7 nodes; 30 subtests and one plain test), F7's acceptance
  pinned under `jit` (1 node), the backend's unchecked count of `scales` (1 node, revision 1: S2); and, not R's, `test_jax_absent`'s subprocess scripts (2 nodes, part T's: the wrappers cannot reach a
  subprocess), `__all__` and the import graph (2 nodes, part A's).
- **Module doctests:** the seven changed modules pass on the R prototype with prose §3's texts. **Pages:**
  `fitting_and_optimization.md`, `numerical_contracts.md`, `glossary.md`, `aligned_padded_frame.md`,
  `entries_apply_probe.md` pass after part T's two page edits. **Examples:** §2.5.

### 2.5 The examples (`k6/examples_base_vs_protoR.txt`)

The six examples that call `taylor_to_derivatives` ran on `533168b7` and on the R prototype with part T's conversion:
each prints the same lines but for the seconds (`fit_hilbert_uniform_probe_derivatives_newton_cg` and
`fit_shared_factors_jetted_probes` byte for byte). The longest is `fit_shared_factors_jetted_probes`, 5 minutes here.

### 2.6 The dead nested copies (`k6/dead_copies.py`; record `k6/dead_copies_record.txt`)

`backend/sampling_steps.py` has four `def`s nested directly in the bodies of module-level functions. One is a real
closure (`_with_K.placed`, read). **Three are copies of module-level steps, each after an `if keep_W: return ...` block,
at the function body's level: so they are executed on every call with `keep_W=False` (each binds a local name) and
never read** (no load of the name in the function): `H_tilde_step` holds `xi_dot_step` (`:303`, identical by
`ast.dump`), `H_tilde_dot_step` holds `eta_top_step` (`:661`), `H_readout_step` holds `xi_gather_step` (`:807`) (these
two identical but for their docstrings' indentation). Each sits under a copy of the banner comment of its section.
K3's record (`K_ARC_DECISIONS.md` 95 (b)) found one of them; there are three, each reached on every call with
`keep_W=False`, each doing nothing but bind a name. On the prototype with the three removed: no unread nested `def` left, and the module's AST equals the
tree's with exactly those three statements dropped; the scan floor of `test_contractions_interpreter` is unaffected
(113 call sites before and after, the floor 90).

### 2.7 Against the plan's rows

- **§5's K6 rows are right as to the split** (the names are the maintainer's; each row's "Why" holds: the `k!` acts on
  the jet axes; the reduced axes depend on the kind; where the slots of `y` sit; different mathematics). §5's count of
  successors (eighteen from the other rows) counts K6's as eleven: 2 + 2 + 3 + 2 + 2, as here.
- **§3.3: "every other probe helper of `jets` and `data_preparation` ragged only, refusing a single array and naming
  `unpack_vectors`; the helpers renamed in K1 refuse an array from K1, the others from K6".** True of today's tree for
  K1's helpers, which refuse an array but describe a `PackedVectors` wrongly (§2.2): K6 brings their words to
  `packing._ragged_refusal_end`'s. `t3_unscale_coordinates` takes per-mode scales (plan §1.1) and §3.3 does not list it:
  by "no mixing" it refuses the other form; K6 adds that (D2).
- **The frontend's `fitting.rescale_coordinates` reads widths off the sample before anything checks the sample's form**
  (§2.2): the frontend functions read the form first, through the backend's reader (D6).
- **"Tests: each new function against the function it replaces, bitwise"** cannot be a permanent test once the old
  function is deleted: it is the battery (§2.3), run per part; the permanent tests are today's, converted, whose oracles
  are independent of the code (dense functions, factorials written out, `np.linalg.norm`, polynomial derivatives, the
  jet and input laws).
- **The plan has `aligned_padded_frame` in §4.3 (the frontend), and nothing about the protocol text, the deleted
  helper, or the tests that pin the introspection and the three-element return** (`backend/test_padded_start.py`:
  three custom-geometry classes and a helper, five tests; `test_dispatch.py`: two): §3.4, §5.2.

---

## 3. The design

### 3.1 The split, row by row

Plan §5, quoted, then today, after, callers, released.

1. **"`derivatives_to_taylor(kind, order, jets)` | `probe_derivatives_to_taylor(order, jets)`, `apply_derivatives_to_taylor` | K6 | the `k!` acts on the jet axes"** and **"`taylor_to_derivatives(kind, order, jets)` | `probe_taylor_to_derivatives`, `apply_taylor_to_derivatives` | K6 | likewise".** Today (`jets.py:1100`, `:1190`): `_kind_and_order`, then `_scale_slots(kind, ...)`, which maps over `_arrays(kind, jets)` (the elements of a sequence, or the slices of a packed array, for probe; the one array otherwise) and returns `_of_type_of_z`. After: `_factorial_scaled(jet_FX, order, divide, xnp)`, the loop body of today's `_scale_slots` verbatim, is the array-level core; the probe functions map it over the tuple, the apply functions call it once (plan §1.4's shape of a split, with no offset: a packed array is refused, so there is no leading mode axis to skip). The entries kind has no successor (no jets: the data are given to a fit as they are). Callers: §2.1; `prepare_*_derivative_data` (through `_prepare_derivative_data`, rewired to the core: bitwise, by the battery's K1 rows, §2.3). Released: no.
2. **"`data_block_norms(kind, order, y)` | `probe_data_block_norms(order, y)`, `apply_data_block_norms(order, y)`, `entries_data_block_norms(y)` | K6 | which axes are reduced".** Today (`data_preparation.py:130`): `xnp.stack` of `_block_norms_F` per mode for probe; `_block_norms_F` once otherwise. After: the same, per function; `entries_data_block_norms` is the apply function at `order = ()` with its own name in its messages (plan §5's "Entries" bullet; as `entries_data_metric`). Released: no.
3. **"`rescale_direction(kind, order, sample, y, length)` (probe and apply only) | `probe_rescale_direction`, `apply_rescale_direction` | K6 | where the slots of `y` sit".** Today (`:279`): the kind, the jet shape with at least one variable, the length read, `_scale_jet` over the sample and over `y` per mode or once. After: the same, with the length's reader and the jet shape's reader as two private functions (`_read_lengths`, `_read_direction_order`: today's inline code, so that the two faces state them once). Released: no.
4. **"`rescale_coordinates(kind, order, sample, y, scales)` (probe and apply only), and the frontend's `fitting.rescale_coordinates` | `probe_rescale_coordinates`, `apply_rescale_coordinates`, in both tiers | K6 | different mathematics: probe data are divided by the scales, apply data are unchanged".** Today (`:391`, `fitting.py:476`): `_scaled` over the sample and the scales; for probe `_scaled(..., divide=True)` over `y` and the scales; for apply `y` as given. After: two backend functions and two frontend functions. **`apply_rescale_coordinates` keeps `y` in and out** (D3) and returns it as given, the same object, as today. Released: no.

### 3.2 What each new function checks, and why (from the mathematics and the user's view)

The split exists for two reasons (plan §1.4): the computation depends on the kind, and so does the structural check of
the arguments ("a function that can compute without the kind but cannot check its arguments without it turns a wrong
argument into a silent misread on a coincidence of sizes"). So each face checks what its kind makes checkable, and
nothing that it does not read:

- **The container of every per-mode argument** (the plan's): a probe object, the sample, the scales: a tuple or a list
  (`TypeError` otherwise, naming the converter); an apply or entries object: one array (`TypeError` for a tuple, a list
  or a `PackedVectors`, naming the probe twin: the likeliest cause is probe data passed to the apply face). A probe
  object or a sample of no mode is a `ValueError` (K1's `prepare_*` refuse it the same way; `xnp.stack` of nothing
  would raise numpy's error).
- **The data against the jet shape:** each array of the data leads with `F` exactly (and, for probe, has a mode axis
  after it), by K1's `_read_jet_axes`, in every K6 function that takes data and an `order`. For the converters and the
  norms the jet axes are what the computation acts on: a size-1 jet axis is broadcast silently today (§2.2). For the
  rescalings the computation reads the sizes off each array and would scale a truncated `y` correctly for its own
  sizes; the check is there because the data of a fit have exactly `F` (the engine, the batch and the metrics refuse
  anything else), so a `y` that fails it is a `y` for another `order`, and the call that rescales it is a mistake the
  function can name at no cost. The same rule in every function that takes data: one sentence in the module docstring,
  no exception per function.
- **The counts of the per-mode arguments a function pairs by index** (revision 1, S2): `probe_rescale_coordinates`
  divides `y[i]` by `scales[i]` and multiplies `sample[i]` by it, so a `y` missing a mode is divided by the wrong mode's
  scales, silently (the reviewer's cubic tensor); `apply_rescale_coordinates` pairs the sample with the scales;
  `t3_unscale_coordinates` the Tucker cores with the scales (a short list returned a tensor with fewer cores). Each
  refuses a mismatch with a `ValueError` naming the two counts (`jets._require_same_count`). **The scan for pairings**
  (every `zip(` and every `[i]` over per-mode sequences in the functions K6 writes or changes, read by hand on the
  prototype: `grep -n "zip(\|\[i\]" t3toolbox/backend/jets.py t3toolbox/backend/data_preparation.py
  t3toolbox/fitting.py`): those three, closed; the frontend's `zip(y, widths)`, after the same count check; K1's
  `_probe_pairs` (`r` with the full weight) and `_prepare_derivative_data` (`y` with the validation data) and K2's
  `affine_jet` (`ww` with each direction) already compare counts; the direction rescalings pair nothing (the sample and
  `y` are each scaled by the lengths alone, so their counts stay theirs); the converters and the norms take one
  per-mode object.
- **Not checked, as today** (the backend gives checkers, not guarantees, `TARGET_DECISIONS.md:318-327`): the widths of
  `scales` (that is `check_coordinate_scales`, which the frontend calls: the backend's docstrings keep saying what
  wrong widths do silently); the widths of `y` against the sample's in the backend (the frontend checks them, §3.3);
  the input jets' jet sizes (their own, by definition); members that are numbers.

The exception rule is the arc's (decision 85 (c)): a wrong container a `TypeError`; a wrong count, shape, size or dtype
a `ValueError`. Every refusal names its fix and every fix runs in a test (prose §0; `k6/refusals.py`).

### 3.3 The frontend's two `rescale_coordinates`

The frontend function exists for one thing, the check of the scales against the widths read off the sample (P3,
`PART1_PLAN.md:1145`; the backend does not check them). Today it reads `np.shape(w)[-1]` for each `w` of the sample
first, so a packed sample's slices give a wrong width and a misleading scales message, and a `PackedVectors` a raw
`TypeError`. After, each of the two: the sample's form, by the backend's own reader (`jets._require_ragged`: one
statement of the words; a `PackedVectors` is told its `.unpack()`); then `check_coordinate_scales`; then the backend
function, which reads the jet shape, the sample, the data and the scales again (a few container checks). The probe
face also reads `y`'s container and count and then its widths against the sample's (revision 1, S2: a mode of `y`
that is another mode's is named there, where the backend would broadcast or, on a coincidence of sizes, divide by the
wrong scales). Same names as
the backend's, same parameters (a test checks it, as today's `TestFrontendReach` does), same results bitwise (the
battery has them). They are `t3toolbox.fitting`'s own; the other nine new backend names are re-exported there as the
backend functions themselves.

### 3.4 `aligned_padded_frame`

**From the mathematics and G3.** The member's `timing` chose the type of its result (three elements or four): a
switch, which G3 forbids. Four elements always, the fourth `None` unless `timing=True`, makes `timing` an option of
the content of one element, not of the type. The loops the members call already return their seconds that way
(`_fv_aligned_padded_frame`, `_ufv_aligned_padded_frame`: `(frame, movements, seconds)`, `None` unless `timing`), so
each member's body becomes `return frame, centers, movements, seconds` (from `... if timing else (frame, centers,
movements)`). The movements stay layer-natural (a tuple of 0-d arrays on ragged, a NaN-padded array on uniform: a
diagnostic, `PACKING_REFACTOR.md` C5).

**The optimizers.** `_aligned_padded_frame` existed to read the member's signature (`inspect.signature`) and pass
`timing=True` only to a member that names it, "so a member without it keeps working". With one return type it becomes
the optimizers' one call of the member (from `_padded_start`, so `padded_start` and `newton_cg(padded_from=)`, and from
`_cone_reference`): it passes `timing=timing` always and **checks the result** (revision 1, S1, decision 161): a tuple
of four, else a `ValueError` for a tuple of another length and a `TypeError` for anything else, naming the geometry's
class, what came back, the protocol's four elements and where it is documented (prose §0, S1). It gains a `geom`
argument for the class's name; `import inspect` goes. `padded_start` (public) returns the first three of a checked
four (`_padded_start(...)[:3]`), so a member of another arity no longer passes through it silently.

**What a custom geometry meets** (O1, ruled): a member written to the old protocol (no `timing`) raises Python's own
`TypeError: ... got an unexpected keyword argument 'timing'` at its first call, timed or not (no wrapper around the
user's member, which would hide errors raised inside it; no reading of the signature, which is what K6 removes); one
that takes `timing` and returns 2026.5.0's two elements, P16's three or anything but four meets the library's words.
The `Geometry` protocol's text (`backend/optimizers.py:119-127`) states the keyword and the four elements; the user
guide's timing caution (`docs/fitting_and_optimization.md:877`) and `docs/aligned_padded_frame.md`'s "Timing the
passes" (`:153-158`, "they return a third element") change (prose §3; the scan of §6).

### 3.5 What earlier slices left to K6, item by item

| item | source | K6 |
|---|---|---|
| `check_coordinate_scales`' exception type for a wrong container | `K4_partR_HANDOVER.md` §6 (O7); `K5_DESIGN_NOTE.md` §3.9 | **in K6** (D1): a `TypeError`, named with `packing._ragged_refusal_end` (`unpack_vectors`; a `PackedVectors`' `.unpack()`); a member that is a tuple, a list or a `PackedVectors` a `TypeError` too (a wrong container is a wrong container); the count and the shapes keep their `ValueError`s |
| the objects with no edge given as a `PackedVectors`; raw-backend refusals not naming `.unpack()` | decision 134 (C5); `K5_DESIGN_NOTE.md` §3.9 ("`jets.prepare_*_derivative_data`'s and the probe metric's refusals in K6") | **in K6, over the whole of the two modules K6 rewrites** (D7): `prepare_*`, the three metrics, the four dual-jet converters, `derivative_block_weight_to_taylor`, `_read_block_weight` (and so the engine's and the batch's block weight), `affine_jet` (prose §0 C1 to C8). The old call form's entries index given a `PackedVectors` stays P17's (K5's ruling) |
| the dead nested copies in `sampling_steps.py` | decision 95 (b) ("K6 or the backlog"); `LOG.md`, "K3 complete" | **in K6** (D8): three found, not one (§2.6) |
| `t3_unscale_coordinates` given a uniform `x` (the reviewer's m4: numpy's `too many values to unpack`) | review r1 | **in K6** (D13), the mirror of `ut3_unscale_coordinates`' refusal of a ragged `x` (K5's S1) |
| a `TypeVar` for the converters | (none) | not needed: the K6 functions take one form; `RaggedOrPacked` stays on the two parametric functions (`affine_jet`, `probe_data_metric`) |

### 3.6 What a user of 2026.5.0 meets

`git grep` on `v2026.5.0 -- t3toolbox` finds none of `jets`, `data_preparation`, `derivatives_to_taylor`,
`taylor_to_derivatives`, `data_block_norms`, `rescale_*`, `check_coordinate_scales`, `affine_jet`, `unscale_coordinates`:
the whole data-preparation surface was built on this branch (P3, P4d, K1). **No released call form of a helper
changes.** The released contract K6 changes is the geometry protocol's optional member: in 2026.5.0
`aligned_padded_frame` returned `(frame, movements)`, and `(frame, movements, seconds)` with `timing=True`, which the
optimizers passed only to a member whose signature named it. On this branch P16 added the centers (three and four);
K6 makes it four always and `timing` a keyword the optimizers always pass. For P19's upgrade note: a custom geometry's
`aligned_padded_frame` takes `timing` and returns `(frame, centers, movements, seconds)`.

---

## 4. The texts

`k6/prose_edits.md`: §0 every refusal K6 adds or changes (function, condition, exception, exact words, the fix run);
§1 the signatures; §2 the new functions in full, code and docstrings, generated from the prototype; §3 every replacement
and deletion of part R, in full; §4 part T's pages and examples; §5 the `typ.Any`s; §6 what is not written. Each
docstring describes the tree it is in and names no slice. Every doctest in them ran on the prototype.

---

## 5. The tests

### 5.1 New tests, and what each is checked against (never the code against a copy of itself)

1. **The refusal table** (`tests/test_data_preparation.py`, a class `TestTheRaggedOnlyHelpers`; `tests/test_jets.py`, a
   class for the converters' and K1's rows): every row of prose §0 (J1 to J10, F1, C1 to C8, D1, D2), the exception
   type and the whole message (`re.escape`, anchored), and each row's fix run against the ragged call it names, values
   equal. The prototype of this test is `k6/refusals.py` (149 rows, all passing on the R prototype). With `nan` and `inf`
   in the padding of a packed `y`, the fix `unpack_vectors` gives the clean call's values (the padding is never read).
   **Every named fix is run to its end** (revision 1, m2): a fix that would lead into a second refusal is a finding; the
   apply faces' `PackedVectors` rows run the probe twin on the `.unpack()` they name. With the rows of S2 (each pairing's
   count, and the frontend's widths of `y`: its modes in another order), M4 (a uniform `x`) and S1 (below).
2. **The four converters against independent oracles** (today's `TestDerivativeData`, converted, per kind): `exp(a s)`
   and `exp(a s_1 + b s_2)` written out; the mixed partial derivatives of a polynomial by `numpy.polynomial.polyder`;
   the derivatives of the dense tensor's outputs by an interpolating polynomial; slot by slot against `math.factorial`
   and the round trip. **New in it:** the entries kind's cases of `test_slot_by_slot_and_the_round_trip` go (no
   successor), and the test asserts `hasattr(jets, 'derivatives_to_taylor')` is false.
3. **The norms** (today's `TestEqualizing`, per kind): against `np.linalg.norm` block by block; the block shape accepted by
   a batch's `check` as its block weight; the weighted blocks of real data of norm one.
4. **The rescalings** (today's `TestRescaleDirection`, `TestRescaleCoordinates`, per kind): the data of the same dense
   tensor at the new sample (direction), of the tensor in the new coordinates (coordinates); `apply_rescale_coordinates`
   returns `y` itself; the round trip with `t3_unscale_coordinates`; the dtype rules; the length's forms.
5. **The frontend's two functions**: each raises on each wrong form of the scales (the `wrong_scales` table, now with
   its containers' rows as `TypeError`s) in safe and unsafe mode and under `jit`; on good input bitwise the backend's;
   the sample's form read before the scales (a `PackedVectors` sample: J9's words, not the scales' message); the
   parameters the backend's (`inspect.signature`).
6. **The public surface** (`TestPublicNames`, `TestFrontendReach`): `data_preparation.__all__` the eleven names of prose
   §2; `jets.__all__` with the four new names and without the two old; `fitting.__all__` and its re-exports the
   backend functions themselves, its own two not; the five old names absent from every module (`hasattr` false).
7. **The member** (`backend/test_padded_start.py`): `test_three_elements_off_four_on` becomes **four elements, off and
   on** (off: the fourth `None`; on: one positive float per pass; the frame, centers and movements bitwise equal);
   `test_untimed_calls_ask_for_nothing` becomes **every call passes `timing`** (`False` from `padded_start`,
   `gradient_descent`'s cone and an untimed `newton_cg`, `True` from `newton_cg(timing=True)`); a **custom member that
   reads no seconds** (takes `timing`, returns `None` there) runs timed and reports `alignment_passes` and
   `reference_passes` as `None`, the run bitwise the stock member's (what `test_a_member_without_timing` proved of the
   old protocol, for the new); a member without `timing` raises Python's `TypeError` (the type only: the words are
   Python's). The tests that unpack three from the member unpack four (`TestThePaddedFrameCenters`, `test_dispatch.py`'s
   two `TestPaddedStartSeam` / `TestAlignmentTiming` tests, whose `len(off) == 3` becomes 4 with `off[3] is None`).
   **The member's return** (revision 1, S1): a custom geometry whose member takes `timing` and returns 2026.5.0's two
   elements, P16's three, five, or a list of four: `padded_start` (public) and `newton_cg(padded_from=)` raise S1's
   words (the whole message); with four, both run as the stock member does.
8. **jax** (`tests/test_dispatch.py`): every new function under `jit` (the cases of `_jets_and_data_preparation_cases`
   under their new names, the arrays traced); the "packed probe array" cases of today (F7's acceptance, pinned for the
   converters) become refusals raised while tracing; `test_one_dispatch_over_all_the_inputs_of_a_call`'s calls by the
   new names; `test_the_frontend_rescale_coordinates_under_jit` for both kinds' frontend functions.
9. **`test_jax_absent`**: its two subprocess scripts call the new names.
10. **The counts** (revision 1, S2; `tests/test_data_preparation.py`): with a cubic tensor `(5, 5, 5)`, where a short `y`
    reads silently today, `probe_rescale_coordinates` (both tiers) given `y[1:]`, the sample short, or `scales[:2]`;
    `apply_rescale_coordinates` and `t3_unscale_coordinates` given `scales[:2]`: S2's words; the frontend given `y`'s
    modes in another order: F2's words. Today's `test_the_backend_functions_do_not_check_scales` keeps its subject
    (widths: a scale of length 1 broadcast, silently) and loses its short lists (now refused: §5.2).
11. **`t3_unscale_coordinates` given a uniform `x`** (revision 1, m4): M4's words; the fix
    `ut3_unscale_coordinates` gives the same dense tensor.
12. **No test for the dead copies**: they have no behaviour. The evidence is `dead_copies.py` (the AST without them) and
    the interpreter scan's floor.

### 5.2 The tests that change, and how

**Part T: the call form only, on part A's library** (both names exist there; the values each test computes are the
battery's, bitwise): the 93 `ast` calls of §2.1 and `test_jax_absent`'s 6 lines. A literal kind becomes the kind-first
name. A kind passed as a variable (34 calls) is a test looping over kinds: it reads the function from a dict keyed by
the kind (`{'probe': prep.probe_data_block_norms, 'apply': prep.apply_data_block_norms}[kind](order, y)`; with entries,
`entries_data_block_norms(y)`), as `docs/fitting_and_optimization.md`'s helper does; the shared helper
`tests/_derivative_data.py::_scale` likewise (it serves ten test modules), and
`oracle_sweeps/sweep_models.py:168`. The tests whose subject is today's `kind` argument are not converted in T (they
cannot pass on both libraries): R's. Evidence for T: the same nodes and subtest labels before and after the
conversion, on part A's library (a tally), and green.

**Part R: what R changes on purpose** (measured by `partT_compat.py` on the R prototype):

| node | why | becomes |
|---|---|---|
| `test_data_preparation.py::TestEqualizing::test_the_block_norms_are_the_norms_of_the_blocks` | its last lines pin today's "unknown sampling kind" and the entries kind's jet shape | those lines go (no `kind`); the norms part is T's |
| `TestRescaleDirection::test_no_jets_entries_an_unknown_kind_and_an_integer_order_raise` | the entries kind and an unknown kind refused by today's `kind` | the no-jets and integer-order rows per face; the rest goes with its subject |
| `TestRescaleCoordinates::test_entries_an_unknown_kind_and_an_integer_order_raise` | likewise | the integer-order row per face (backend and frontend) |
| `TestRescaleCoordinates::test_check_coordinate_scales_passes_good_scales_and_raises_on_each_wrong_form` (3 subtests), `test_the_methods_raise_on_scales_of_the_wrong_form` (1), `test_the_frontend_rescale_coordinates_checks_the_scales_and_gives_the_backend_s_numbers` (6) | `wrong_scales`' container rows are `ValueError`s today | the table carries an exception per row (`TypeError` for the packed array, the number per mode, the list member); the frontend test per face |
| `test_jets.py::TestDerivativeData::test_the_dtype_is_kept_and_an_unknown_kind_raises` | "unknown sampling kind" | the dtype rows per face; the kind row goes |
| `test_jets.py::TestFrontendReach::test_the_names_of_t3toolbox_fitting` (5 subtests) | the old names and today's own `rescale_coordinates` | §5.1 item 6 |
| `test_data_preparation.py::TestPublicNames::test_the_public_names_are_these_seven`, `test_import_graph.py::...import_downward` | `__all__` exact; `data_preparation` imports `contractions` | **part A** (its additive change): `__all__` with both sets in A, the final eleven in R; the import graph's set gains `contractions` in A |
| `backend/test_padded_start.py::TestMemberTiming::test_three_elements_off_four_on` (8), `TestNewtonTimingAtTheSeam::test_untimed_calls_ask_for_nothing` (3), `::test_a_member_without_timing` (3), `TestThePaddedFrameCenters::test_consistent_and_reproducing_x0` (12), `::test_a_stack_and_garbage_in_the_old_point` | the member's arity and the inspection | §5.1 item 7; `_FixedSignatureMember`, `_KwargsMember`, `_Unreadable`, `_UnreadableMember` go with their subject |
| `test_dispatch.py::TestPaddedStartSeam::test_members_and_padded_start` (2 subtests), `::TestAlignmentTiming::test_timing_adds_no_program` (2) | the member's arity (three unpacked; `(len(off), len(on)) == (3, 4)`) | four, the fourth `None` off |
| `test_data_preparation.py::TestRescaleCoordinates::test_the_backend_functions_do_not_check_scales` (revision 1) | it pins that a short `scales` drops a mode in `rescale_coordinates` and `t3_unscale_coordinates` | its short-list lines become S2's refusals (§5.1 item 10); its length-1 lines (the widths, unchecked) stay |
| `test_dispatch.py::TestDispatch::test_jit_jets_and_data_preparation` | its "a packed probe array" cases of the two converters (F7's acceptance, pinned) | refusals raised while tracing (§5.1 item 8) |
| `test_jax_absent.py::TestJaxAbsentPolicy::test_jets_the_checkers_and_data_preparation_run_without_jax`, `::test_requests_for_jax_run_on_numpy_with_a_warning` | the subprocess scripts call the old names | T (the scripts' lines are call forms; listed here because the compat wrappers cannot reach a subprocess) |

The `test_dispatch.py` K6 tests were run through the wrappers on the R prototype by `-k` (22 tests, 193 subtests;
record `k6/red_protoR_compat_dispatch.txt`); the other 18 files whole (record `k6/red_protoR_compat_run.txt`). The
build's tally on the whole suite is the list's check: a node red at R that is not here is a finding.

### 5.3 Mutations (in a scratch copy, `python -B`), each with the test that must kill it

M1. `probe_derivatives_to_taylor` reads the container only (`_require_ragged` for `_require_probe_data`): J3's rows.
M2. `_require_one_array` lets a `PackedVectors` through: J4's and C5's `PackedVectors` rows.
M3. `apply_rescale_coordinates` divides `y` (the probe body): §5.1 item 4 (`y_rescaled is y`; the dense oracle).
M4. `probe_rescale_coordinates` multiplies `y` (`divide=False`): the dense oracle of item 4.
M5. `probe_taylor_to_derivatives` divides (`divide=True`): the polynomial derivatives of item 2.
M6. `entries_data_block_norms` keeps one leading axis (`m = 1`): item 3's shape `()` and its norm.
M7. `probe_data_block_norms` reduces the jet axes too (`m = 0`): item 3's shape `(d,)+F`.
M8. a member returns three when `timing=False`: item 7.
M9. the optimizers pass `timing` only when it is `True`: item 7's "every call passes `timing`".
M10. `check_coordinate_scales` raises `ValueError` for a container: D1's rows.
M11. `t3_unscale_coordinates` without its container check: D2's rows.
M12. the frontend reads the widths before the sample's form: F1's `PackedVectors` sample row.
M13. `_probe_pairs` keeps today's ragged-only words for the full weight: C2's row.
M14. `affine_jet` without its `PackedVectors` check: C8's rows.
M15. `_read_lengths` takes the lengths in reverse order: item 4's two-length cases (the dense law).
M16. the frontend's `probe_rescale_coordinates` calls the backend's apply face: item 5 (bitwise against the backend's
probe face).
M17. `_aligned_padded_frame` returns the member's result unchecked: §5.1 item 7's member rows (two, three, five
elements; a list).
M18. `probe_rescale_coordinates` without its count check: item 10's short `y` (the cubic tensor: silent otherwise).
M19. the frontend's probe face without its widths of `y`: item 10's modes in another order.
M20. `t3_unscale_coordinates` without its layer check: item 11.
M21. `_require_one_array` names the twin without `.unpack()` for a `PackedVectors`: J4's and C5's `PackedVectors` rows
(whole message).

---

## 6. Pages and examples

Part T: the six examples' import and calls; the two page doctests (prose §4); the examples print what they printed
(§2.5). Part R: three page passages (prose §3): `docs/fitting_and_optimization.md`'s timing caution,
`docs/aligned_padded_frame.md`'s "Timing the passes" (two sentences: "a third element", revision 1, S3), and
`docs/glossary.md`'s `ℓ` row.

**The scan of every sentence on the member's return or its `timing`** (revision 1, S3; two had been found by two
readers separately), on the tree before, docs, docstrings and examples, the other session's pages excepted:

    grep -rn -i -E "third element|fourth element|a fourth|returns? (three|four|two) elements?|\(frame, (centers, )?movements|timing=(True|False)|seconds per pass|signature names|names .?.?timing" docs t3toolbox examples --include=*.md --include=*.py --include=*.rst | grep -v "docs/howdoi\|docs/_build"

Read line by line (69 lines at `533168b7`): **false after K6, and changed by part R:** `docs/aligned_padded_frame.md:153-158`,
`docs/fitting_and_optimization.md:877-879`, `backend/optimizers.py:119-128` (the protocol), `:1083-1084` (the helper's
docstring), `:2209-2210` (`newton_cg`'s), `backend/geometry.py:432`, `:439`, `:447-448`, `:981`, `:988`, `:995-997`
(the members). **True after K6, unchanged:** the `newton_cg(timing=True)` phase-timing sentences (`docs/release_notes.md`
(history), `fitting_and_optimization.md` §4.13, the glossary, `optimizer_display`, `NewtonTiming`'s "None when the
geometry member cannot report them", `:1516`); the private loops' `_fv_aligned_padded_frame` and
`_ufv_aligned_padded_frame` (three elements, theirs); the public loops' `(frame, movements)`
(`frame_variations_format.py:1850`, `uniform_frame_variations_format.py:1640`): those are the loops, not the member. The narrative of `docs/naming_conventions.md` (the kind-first preparation names) and the upgrade note are
P19's (plan §9).

---

## 7. The order of the work, the parts, the evidence

### 7.1 Parts

**Part A: the new functions, additive.** The eleven backend functions with their readers and cores, the frontend's two,
their re-exports and `__all__` entries beside today's (prose §2; `k6/proto_edit.py` is the step's draft); the two tests
that pin a list A extends (`TestPublicNames` with both sets, the import graph with `contractions`); the new tests of
§5.1 that need nothing of R (item 1's J rows and F1's sample rows, items 2 to 6 for the new names alongside today's;
F1's scales rows are D1's words, R's). Nothing that
ran before is refused or changes. **Evidence:** `battery.py inprocess` on A (5,620 cases bitwise); `battery.py save` on
the commit before A and `compare` on A; the suite node by node against the commit before (new nodes only, and the two
pinned-list nodes changed); the module doctests; mutants M1 to M7, M12, M15, M16.

**Part T: the tests, the examples, the pages, on part A's library** (K3's, K4's and K5's practice: a call form changes,
so the tests are converted first, alone, while both names exist). The 93 calls, `test_jax_absent`'s 6 lines,
`_derivative_data.py`, the 15 example calls and the two page doctests (prose §4). **Evidence:** the same nodes and
subtest labels as A (a tally); green; the six examples' output the same but for the seconds; the two pages green.

**Part R: the end state.** The deletions (the five functions, the frontend's `rescale_coordinates`, the private helpers
of the kind); `_prepare_derivative_data` on the new core; the carried items (C1 to C8, D1, D2); the counts of S2 that
touch `t3_unscale_coordinates` and M4 (the counts of the new functions are part A's, with them); the member and the
optimizers (S1); the dead copies; every text of prose §3; the tests of §5.2's R table and §5.1 items 1 (C, D, S1, M4
rows), 7, 8, 10's `t3_unscale_coordinates` lines, 11.
**Evidence:** the full gate at `-n 2` (the suite, the module doctests, the quickstart, the pages one by one, the
examples, Sphinx `-W` and the built pages read for the roles K6 writes: autoapi documents `__all__`, and a role to a
deleted name renders silently, so `k6_sites.py` on the tree must find no reference to a deleted name outside prose that
names the pair); `battery.py compare` against the commit before A; `refusals.py` (the table, every fix); the
`dead_copies.py` record; the surface diff (below); the import graph; mutants M8 to M11, M13, M14, M17, M20, M21 (and
M18, M19 on A); **the slow tier
serially** (plan §8 names the slices on the optimizers' path; the member is on `newton_cg(padded_from=)`'s and the
cone's); the changed test files on the floor environment (`tttt`).

Each part is a set of step scripts in `k6/steps/` that take the tree's root and assert each replacement once
(`k5/steps/` the model), with `remake.sh` rebuilding a part from its base commit; built on a scratch copy, then run on
the working tree; committed to `k6-wip` by the orchestrator and squashed at the end. Part A's steps are
`proto_edit.py`'s `part_A` and its fragments; part R's `proto_edit_R.py`'s seven steps; part T's pages and examples
`partT_pages_examples.py`.

### 7.2 Expected state

- **After A:** green; the suite's nodes those of `533168b7` plus the new ones; two nodes changed (the pinned lists).
- **After T:** green; the same nodes and subtest labels as A.
- **After R:** green; the nodes of §5.2's R table converted or replaced; the old names' tests gone with them.

### 7.3 The end state

**The public surface.** Added: `jets.probe_derivatives_to_taylor`, `apply_derivatives_to_taylor`,
`probe_taylor_to_derivatives`, `apply_taylor_to_derivatives`; `data_preparation.probe_data_block_norms`,
`apply_data_block_norms`, `entries_data_block_norms`, `probe_rescale_direction`, `apply_rescale_direction`,
`probe_rescale_coordinates`, `apply_rescale_coordinates`; `fitting`: the same eleven names (nine re-exported, two its own).
Removed: `jets.derivatives_to_taylor`, `taylor_to_derivatives`; `data_preparation.data_block_norms`, `rescale_direction`,
`rescale_coordinates`; `fitting.derivatives_to_taylor`, `taylor_to_derivatives`, `data_block_norms`, `rescale_direction`,
`rescale_coordinates`. Changed: the geometry members' return (four elements always) and the optimizers' check of it;
`check_coordinate_scales`' exception for a container; `t3_unscale_coordinates` refuses another container, another
count and a uniform `x`; the words and exceptions of C1 to C8.

**The import graph.** `data_preparation` → {`common`, `contractions`, `jets`, `packing`} (gains `contractions`, the jet
shape's one reader); `backend/optimizers` loses `inspect`; nothing else moves (`fitting` already imports `jets` and
`data_preparation`; no ragged module imports a uniform one).

**For P19** (plan §9): the upgrade note, one line: a custom geometry's `aligned_padded_frame` takes the keyword
`timing` and returns `(frame, centers, movements, seconds)`, `seconds` `None` unless `timing=True` (the centers since
P16, the keyword and the fourth element since K6; a member of another arity is refused in the optimizers' words); the
kind-first names of the preparation helpers, which were not released, need no note; `docs/naming_conventions.md` (the kind-first preparation names); the narrative pages
that describe the derivative-data recipe (`fitting_and_optimization.md` §4.6 with the two weights: no K6 name appears
there today, by the scan).

---

## 8. Decisions (mine; each with its reason)

- **D1. `check_coordinate_scales` refuses a wrong container with a `TypeError`, named** (the exception rule, decision 85
  (c); K4's O7). The outer container with `packing._ragged_refusal_end` (so a packed array is told `unpack_vectors`, a
  `PackedVectors` its `.unpack()`); a member that is a tuple, a list or a `PackedVectors` a `TypeError` too (it is a
  container where an array is due); a member that is a number, a length of 1, two axes and a wrong count keep their
  `ValueError`s (a number is a 0-d array, decision 89). One array of scales, `(d,)` or `(d, N)`, is the outer
  container's `TypeError`.
- **D2. `t3_unscale_coordinates` reads the scales' container and count** (`_require_ragged`, `_require_same_count`): it
  is the ragged layer's function of a per-mode object (plan §1.1: no mixing), and today a packed array reaches numpy's
  broadcast error and an empty or short list returns a tensor with fewer Tucker cores. Its widths stay unchecked (the
  checker's).
- **D3. `apply_rescale_coordinates(order, sample, y, scales)` keeps `y` and `order`, and returns `y` as given.** The two
  faces have one signature, so a user's preparation reads the same for both kinds, and the apply face still reads `y`
  (one array, leading with `F`: the call that passes probe data to it is named). Dropping `y` would make the apply face
  "rescale the sample" only, which `probe_rescale_coordinates` also does, and the user would have to know that apply data
  do not change; the docstring says it, the function shows it. `order` is read in both rescalings (J7, and the data
  against `F`); it is not used by the arithmetic, which acts on the last axis, and their docstrings say so (revision 1,
  m3): kept for one signature across the preparation family (ruled, decision 161).
- **D4. The bitwise claim is a battery, not a permanent test** (§2.7).
- **D5. The readers and the core live in `jets`, private** (`_is_packed_vectors`, `_require_ragged`,
  `_require_probe_data`, `_require_one_array`, `_factorial_scaled`), beside K1's `_read_jet_axes` and
  `_read_block_weight`, which they compose; `data_preparation` imports them as it imports `_lowest_precision_dtype`
  today; the frontend calls `jets._require_ragged` as it called `jets._kind_and_order`. Not in `packing`: they state the
  data layer's rule (a probe object of the type of `z`, an apply object), and their words end with `packing`'s.
- **D6. The frontend's two functions read the sample's form first** (§3.3).
- **D7. The carried `PackedVectors` item is closed over the whole of `jets` and `data_preparation`** (prose §0 C1 to
  C8): K5 named `prepare_*` and the probe metric; the measurement (§2.2) shows the same seam in the apply and entries
  metrics, the dual-jet converters, the block weight's reader and `affine_jet`, in the two modules K6 rewrites. The
  apply faces' tuple words gain the probe twin's name (one helper, `_require_one_array`, states both); K1's tests match
  by regex and pass unchanged (measured).
- **D8. The three dead copies are deleted** (§2.6): no behaviour, three statements executed per call, two of them stale
  in their docstrings' indentation.
- **D9. The member's return is checked where the optimizers call it** (§3.4; revision 1, S1, ruled): one private helper,
  `_aligned_padded_frame`, the one call of the member, a `ValueError` for a tuple of another length than four and a
  `TypeError` for anything else (the arc's exception rule), in the library's words. Revision 0 proposed no check; the
  reviewer measured `padded_start` passing a two- or three-element return through silently.
- **D10. The parameter names stay** (`jets`, `y`, `sample`, `length`, `scales`): the messages name the parameter
  (decision 97), and a user converting a call changes the name of the function only.
- **D12. Per-mode arguments paired by index have one count** (§3.2; revision 1, S2, ruled): `jets._require_same_count`,
  in the three functions that pair (listed by the scan of §3.2), the backend's; the frontend's probe face also checks
  `y`'s widths against the sample's (cheap: it reads the widths already). The words name the two that disagree and
  their counts, the first argument the reference.
- **D13. `t3_unscale_coordinates` refuses a uniform `x`, naming `ut3_unscale_coordinates`** (revision 1, m4, ruled): the
  words mirror `ut3_unscale_coordinates`' (K5) and `_require_layout`'s (K3); read off `packing._form(x[0])`, as its
  twin reads it. Not `_require_layout` itself: that reader lives in the engine's module and reads a frame or a point
  through `frame_form`, which `data_preparation` does not import.
- **D11. Three parts, A, T, R** (§7.1): the new functions can be added beside the old (part A refuses nothing that ran),
  so the call forms are converted on a library that has both (T), and R's evidence (the table, the member, the gate) is
  not A's (the battery).

---

## 9. Open points (each with a recommendation; **M** marks the maintainer's)

**Ruled by the orchestrator on revision 0 (`K_ARC_DECISIONS.md` 161):** O1, Python's `TypeError` for a member without
`timing` stands, and the return's length gets the library's words (S1, D9); O2, every added refusal accepted, the
flagged one included (the rescalings refuse data at another jet shape than `order`: `order` says which axes are jet
axes, and data that contradict it are refused where the mistake is made); O3, as designed. The texts below are
revision 0's, kept as the record.

**Recorded, not closable (the reviewer's m5):** a sample with no jet axes, given at a jet shape, has its first `W` axis
scaled as a jet axis by the direction rescalings. The function is not told `len(W)`, and `y` may carry `C`, so neither
the ranks nor the axes can be compared with anything; no row, no check. (The same holds of today's function.)

- **O1 (for the orchestrator; a released behaviour removed). The geometry protocol's member.** A custom geometry's
  `aligned_padded_frame` without `timing`, which 2026.5.0's optimizers supported by reading its signature, stops working
  (Python's `TypeError` at its first call). The plan rules this (§4.3; `PACKING_REFACTOR.md` C5 and §2.9), and the
  member's released return had already changed on this branch (P16's centers), so a 2026.5.0 member breaks today
  anyway. **Recommendation: build as the plan says; P19's upgrade note says what a custom member now takes and
  returns.** Not, I think, the maintainer's: it is his plan's ruling, and the population is the authors of custom
  manifold geometries with a padded start.
- **O2 (for the orchestrator). The refusals K6 adds beyond the plan's one** (the plan: "a single array refused, naming
  `unpack_vectors`"): the data against `F` (J3, J5: a silent broadcast today), an empty probe object, the apply faces'
  tuple and `PackedVectors` (J4), the scales' and the sample's containers (J9, J10, D2), and D7's `PackedVectors` rows
  across K1's functions (whose words change). **Recommendation: accept**: each is the arc's exception rule applied to a
  function K6 rewrites, and each is cheap. One refuses a call that computes a right answer today: the rescalings given
  data of another jet shape than `order` (they scale each array at its own sizes); I recommend the refusal anyway, for
  one rule over every function that takes data (§3.2), and say so here because it is a choice, not a fix.
- **O3. `apply_rescale_coordinates` keeps `y`** (D3). **Recommendation: as designed.**
