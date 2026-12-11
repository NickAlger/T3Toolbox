# K4 design note: the frontend

> **Status: revision 4 (2026-12-02 night, after `K4_DESIGN_REVIEW_r2.md`, NOT YET on S1 and S2; answered in
> `K4_DESIGN_RESPONSE_r2.md`).** Complete: §0 to §9; drafts §7.3 and §10 (the build's `k1/any_table.py` record).
> `k4/prose_edits.md` written in full (§0 to §5). The prototype is `k4/proto_edit.py`, `_r1`, `_r2`, `_r3`, `_r4`; with
> §4 pasted (`prose4_apply.py --proto`) the whole package's module doctests pass (338). Light runs only. Nothing running.

**Revision 4, what changed:** S1 (`pack` at `N=None` reads the ragged members' widths: §3.5, §5.1 item 4); S2
(`allclose` a 0-d boolean with `xnp`, traceable, one verdict for the whole object; its test's oracle the documented norm
test with junk in the padding: §3.1's ruling text, §5.1 item 1, prose §1, §4.7; `corewise_equal` stays a `bool`, as the
tensor's); M1 (part A's interim sentence by kind of method: prose §4's preamble); M2 (B7n in `pack`'s and `unpack`'s
docstrings: prose §3); M3 (the `ValueError` masking rule for part T: §5.2); M4 (T2: §3.10, prose §0); M5 (§5.1 item 9).

**Revision 3, what changed:** the prose's §4 in full (with the text scan `k4/text_scan.py`, record
`k4/text_scan_2b4965ae.txt`); a batch with no per-mode member: `pack` and `unpack` raise B7n (P-1, §3.5); the old
`probe_derivatives` with a packed `ww` and a ragged `pp` recorded and pinned (P-2, §3.12, §5.1 item 9); T1's words carry
the optimizer's name (P-3); the class docstring's per-leaf `vmap` sentence (P-4, prose §2); the uniform entries passage
(P-6, prose §5).

**Revision 2, what changed:** the frontend batch's `unpack()`, the inverse of `pack` (O9, decision 120: §3.5, §5.1
item 4, §7.1 part A; prose §0 B7u and E5, §1, §3); O3 closed as designed (option (a), decision 120: §3.3, §3.11,
§9); F14's scan made (§5.2 MASKED; record `k4/f14_scan_record.txt`).

**Revision 1, what changed:** the translation unpacks an old packed sample (F1, §3.10, §3.12, §5.1 item 9); the texts
promise finite junk only until K5 (F3, §3.1, §3.11); the batch's `data_metric` selects the padding with its mode sizes
(F4, §3.5); a packed batch is checked whole at entry (F5, §3.6); the class reads `array` by its structure, so jax's
abstract values pass (F6, §3.1); conversions by flow (F2) and the masked-subject rule (F14) (§5.2); part T's values
compared on the real modes (F7, §7.1); O1 and O2 ruled (decision 117), O3's options for the maintainer, O9 new (M),
O5 extended to `c` (F9); refusal rows U7 (F8), T1 (F1), P8, P9 (O2); E5's words (F10); the entries passage (F11);
annotations (F12); "unread" (F13).

**Revision 0** (the K4 implementer, plan phase, 2026-12-02, on `graded-messages` at `2b4965ae`; the library is K3's
`13439805`, the tree clean). Nothing under `t3toolbox/`, `tests/`, `docs/`, `examples/` is changed. Texts:
`k4/prose_edits.md` (§0 refusals, §1 signatures, §2 `PackedVectors`, §3 the frontend batch and §5 the uniform entries
passage in full; §4 listed). Working files: `k4/` (the scan `k4_sites.py` and its record `sites_2b4965ae.txt`; the
measuring prototype `proto_edit.py` with `proto_packed_vectors.py.txt` and `proto_batch.py.txt`; `red.py`; the
released-behaviour scripts `released_rows.py`, `released_fits.py` and their records; `drafts/`, the doctests as run).
Sources: `PACKING_PLAN.md` §1, §3, §4 (whole), §5, §7 "K4" and "K5", §8, §11 to §14; `PACKING_PLAN_NOTES.md` §3c, §4,
§5, §7 to §9; `K_ARC_DECISIONS.md` (85 to 115 closely: 85(c) the exception rule, 91, 92, 106, 109, 112);
`K3_partA_HANDOVER.md` §6, §7; `K_IMPLEMENTER_CARRYOVER.md`.

**Library methods traced first** (the maintainer's instruction). `TuckerTensorTrain.probe` (`tucker_tensor_train.py:3704`)
→ `packing.check_vectors` → `probing.t3_probe` → `sampling_variables._require_layout` → the engine
`sampling_variables.sampling_variables` (the ragged entry `:2096-2103`, `_read_setting`, `_check_stacks`); `__add__`
(`:1949`) → `t3_linalg.t3_add` (the block-diagonal TT cores). For K4: `UniformTuckerTensorTrain` whole
(`uniform_tucker_tensor_train.py`: `_check_sample` `:52`, every sampling method `:405-669`, `unscale_coordinates`
`:269`, the pytree registration `:1441`) → `ut3_sampling.*` (`ut3_probe` unpacking a ragged sample on the way out
`:77-79`, the transposes packing `c` with `pack_if_ragged` `:208`, `:265`) → the engine's uniform path
(`_uniform_index` `:1614`, the index's `d` check `:2104-2107`, `pack_if_ragged` of the sample `:2116`, of `y` and the
full weight `:2134-2135`, `_check_stacks`' packed `N` check); `UT3Tangent`'s sampling methods
(`uniform_manifold.py:551-714`) → `utv_sampling.*`; `t3toolbox/fitting.py` whole (`LocalModel` `:311`, `_is_packed`
`:585`, `prepare_batch` `:592`, `local_model` `:650`); `t3toolbox/optimizers.py` (`_setup` `:104`,
`_same_kind_and_order` `:118`, `_frontend_draw` `:132`, the translation `_old_fit` `:193`, `_old_draw` `:254`,
`_translate` `:265`, `newton_cg`'s validation batch `:874-878`); `backend/fitting.py`'s `LeastSquaresBatch` (`:72-368`:
the constructor's checks, `data_metric`, `check`, `_w_axes`, `_W`, `take`, the pytree); `backend/uniform_fitting.py`
(`pack_sample`, `pack_batch`); `backend/packing.py` whole; `data_preparation.ut3_unscale_coordinates` (`:566`);
`common.ExplicitEquality`; the two uniform examples.

---

## 0. Summary

K4 gives the uniform frontend its per-mode object and its batch, and stops the frontend converting forms for the user:

- **`PackedVectors`** (`t3toolbox.uniform_tucker_tensor_train`, exported at the top level): a frozen dataclass of
  `array` (`(d,)+lead+(N,)`, a pytree leaf) and `mode_sizes` (static `aux_data`), made with `PackedVectors.pack(vectors,
  N=None, order=())` and read back with `unpack()`; validated at construction; `==` refused; no arithmetic.
- **Every uniform frontend sampling method** (12 on `UniformTuckerTensorTrain`, 6 on `UT3Tangent`) and
  `UniformTuckerTensorTrain.unscale_coordinates` take a `PackedVectors` where a per-mode object is due (refusing
  anything else, a `TypeError` naming the fix), compare its mode sizes and `N` with the object's (a `ValueError`), pass
  `.array` to the backend twin, and wrap a probe-type result as a `PackedVectors` of the object's `shape`. The entries
  index is one bare array `(d,)+W`; a tuple or a list is refused naming `pack_index`. `_check_sample` and `_as_index`
  are deleted.
- **The frontend `LeastSquaresBatch`** (`t3toolbox.fitting`, and `t3toolbox.LeastSquaresBatch`): the backend's fields,
  its packed per-mode members `PackedVectors`; validated at construction; `pack(N=None)`, `take`, `data_metric`,
  `check`, `n_measurements`, `.data` (the backend batch); a pytree with the kind and the order static.
- **Where a batch enters** (`prepare_batch`: `local_model`, the four optimizers, `newton_cg`'s validation batch, each
  batch a user's draw returns): the frontend batch in the point's form, its mode sizes and `N` the point's on the
  uniform layer, checked on the ragged layer as today; the backend's batch refused; `.data` handed over. `_is_packed`
  goes; `_frontend_draw` is a hand-over.
- **The frontend `LocalModel`**: its `batch` is the frontend batch rebuilt from the backend model's; its `residual` and
  `jacobian` of the probe kind on a uniform point are `PackedVectors`.
- **The translation of the 2026.5.0 call form** builds the frontend batch and, for a uniform `x0`, packs it at `x0.N`
  (the validation batch and each old draw's batch too); an old **packed** sample (one array, either array of `(ww,
  pp)`, a packed `val_sample` or old draw) is unpacked with `x0.shape` first, its width compared with `x0.N`: the old
  form keeps running, with the numbers of 2026.5.0 (§3.12).

**It breaks things on purpose**, measured by a prototype of the central change and the suite on it (§2): **117 test nodes** (49 a ragged sample to a uniform method, 47 a backend batch at a frontend entry, 10 a ragged batch on a uniform point, 3 a tuple index to a uniform method, 3 oracle sweeps through the shared harness, 2 `test_jax_absent` scripts, 2 the class identity and a hand-built packed batch, 1 a prototype error the design corrects), **10 module doctests, no page, no example**; no node red for a numerical reason. The old call form of the optimizers on a uniform start gives the fitted tensors of the tree before K4 to 10 digits, and the two uniform examples print identical lines.

**Where the plan does not fit today's tree, or leaves a seam** (each measured; §8 and §9):

1. **Part T cannot run on the unchanged library**: the new call forms (`PackedVectors`, the frontend batch) do not
   exist before K4. The smallest additive first part (§7.1) adds the two classes and makes the uniform methods and
   `prepare_batch` accept them *beside* today's forms; the tests are converted on that library; the refusals come last.
2. **The backend batch's messages and `repr` do not name their module** (the plan: "each class's `repr`" names it). K4
   gives both classes a structural `repr` and a shared private reader of the kind and the order whose words carry the
   caller's class name (D7).
3. **`PackedVectors.pack` and the frontend `pack` would raise in the words of the backend function they call**
   (`pack_vectors: ...`, `pack_batch: ...`), a function the user never called (decision 88(a)'s concern): the prefix
   is rewritten to the method's own (D4).
4. **The plan's surface of `PackedVectors` stops at `array`, `mode_sizes`, `pack`, `unpack`**; the library's explicit
   equality rule gives every runtime class `allclose` and `corewise_equal` (the mixin's own message names them), and the
   messages and the checks want `N` (open points O1, O2, the maintainer's).

---

## 1. What K4 changes, file by file

| file | what |
|---|---|
| `uniform_tucker_tensor_train.py` | `PackedVectors` (class, pytree, `__all__`); `_require_packed`, `_require_index_array`, `_given_where_packed` (private, replacing `_check_sample`); the 12 sampling methods and `unscale_coordinates` (§3.2); their signatures and docstrings; the module docstring's sentence; imports `numbers`, `contractions` |
| `uniform_manifold.py` | `UT3Tangent.probe`, `apply`, `entries`, `probe_transpose`, `apply_transpose`, `entries_transpose` (§3.2) |
| `tucker_tensor_train.py` | `_as_index` deleted (its last caller gone) |
| `__init__.py` | `PackedVectors` exported; `LeastSquaresBatch` is now the frontend class (the import line does not change) |
| `fitting.py` | the frontend `LeastSquaresBatch` (§3.5); `prepare_batch` rewritten (§3.6), `_is_packed` deleted; `LocalModel.batch`, `residual`, `jacobian` (§3.8); `local_model`'s texts; the import of the backend batch dropped (the oracle stays imported) |
| `optimizers.py` | imports the frontend batch; `_setup`, `_frontend_draw` (a hand-over, §3.7), `newton_cg`'s validation batch through `prepare_batch` with a `who`; the translation packs for a uniform `x0` (§3.10); texts |
| `backend/fitting.py` | `LeastSquaresBatch.__repr__`; the private `_read_kind_and_order(kind, order, who)` (the constructor's checks, moved verbatim, its words parametrized by the class name; the backend's words unchanged); one sentence in the class docstring |
| `backend/uniform_fitting.py`, `backend/packing.py`, the engine, the twins | **nothing** (K5's) |
| `docs/entries_apply_probe.md` | the uniform passage of the ways of asking for entries (prose §5) |
| `docs/sharing.md`, `docs/fitting_and_optimization.md`, other pages | none red on the prototype (their uniform fits use the old form, translated); the prose of `fitting_and_optimization.md` on packing is P19's, its uniform doctests may show the new form at the builder's choice (prose §4 (k)) |
| `examples/` | none (all 14 green; the two uniform examples use the old form, identical output; their packing line is P17's) |
| tests | §5 |

---

## 2. Measured on this tree

### 2.1 The scan (`k4/k4_sites.py`, stdlib `ast` + `doctest` + `re`; record `k4/sites_2b4965ae.txt`)

Every reference in `t3toolbox/`, `tests/`, `examples/` (code and module doctests) and the pages' doctests, by family:

| family | library | library doctests | tests | pages | examples |
|---|---|---|---|---|---|
| REMOVED (`_check_sample` 18, `_as_index` 6 in the two uniform modules; `_is_packed` 1, `prepare_batch` 4, `_frontend_draw` 2; frontend `is_packed` 1, `pack_batch` 1) | 33 | 7 (`pack_batch` 3 + import, `unscale_coordinates` 3) | 55 (`pack_batch` 31 + imports, `pack_if_ragged` 5, `is_packed` 3, `unscale_coordinates` 9, `prepare_batch` 2) | 0 | 0 |
| BATCH (`LeastSquaresBatch(...)` constructions) | 4 (+ 23 backend doctests, 8 frontend doctests) | | 116 (BACK name 99, FRONT name 17) | 4 (FRONT) | 5 (FRONT) |
| XREF (Sphinx roles naming `LeastSquaresBatch`) | 19: 14 qualified, **5 short** (`fitting.py:8`; `backend/fitting.py:4`, `:527`, `:539`, `:543`) | | | 0 | |
| UMETHOD (uniform methods with a per-mode parameter) | 20 (18 sampling methods, `unscale_coordinates`, and `UT3Tangent.unit(index)`, which is not a sample) | | | | |

**The plan's three measurements** (the MIX section of the record; then the run, §2.2, says which actually break):

1. *The frontend's batch name with backend calls*: `tests/test_fitting.py`, `tests/test_optimizers_frontend.py`,
   `tests/test_aligned_padded_frame_frontend.py` (and the library's own `fitting.py`, `optimizers.py`). Not
   `tests/test_least_squares_oracle.py` and not `tests/oracle_sweeps/*` (the plan's guesses): they import the backend
   class; the sweeps make their batches through `tests/_fits.py`.
2. *Backend batches into frontend entries*: `tests/_fits.py` (the shared harness: `from t3toolbox.backend.fitting
   import LeastSquaresOracle, LeastSquaresBatch`, then `fitting.local_model`), `tests/test_dispatch.py`,
   `tests/test_ragged_sequences.py` (K3's), and the translation (`optimizers.py:58`); `tests/test_jax_absent.py`'s
   subprocess scripts are strings, outside the `ast` scan: the run shows them.
3. *Short cross-references*: 5 (above). Each sits in its own module's docstrings, where Sphinx resolves a short name in
   the module first; the per-object pages' type references are given their module by `docs/conf.py:156-178` (written
   for the `LocalModel` twin pair). Measured by a Sphinx build on the prototype: §2.5.

### 2.2 The run (`k4/proto_edit.py` on a `git archive 2b4965ae` copy; the suite `-v -n 2`, 31:53)

Log `k4/proto_suite_v.log.gz`; red list by node with its cause read off its failure text `k4/red_proto.txt`
(`k4/red.py`). **1,894 passed, 117 red nodes** (the tree before: 1,946 passed, 91,809 subtests,
`k3/partA_after_review_suite_v.log.gz`). By cause:

| cause (the first failure text of the node) | nodes | files |
|---|---|---|
| a ragged sample (or scales) given to a uniform method (U1) | 49 | `test_uniform_probing` 30, `test_dispatch` 5, `test_frontend_sampling` 4, `backend/test_uniform_fitting` 3, `test_data_preparation` 2, `test_sampling_typed` 2, `test_transposes_typed` 2, `test_uniform_tucker_tensor_train` 1 |
| a backend batch at a frontend entry (E1) | 47 | `test_fitting` 22 (through `tests/_fits.py`), `test_optimizers_frontend` 13, `test_dispatch` 10, `test_ragged_sequences` 2 |
| a ragged frontend batch on a uniform point (E2) | 10 | `test_optimizers_frontend` 5, `test_fitting` 3, `test_aligned_padded_frame_frontend` 1, `test_sharing` 1 |
| a tuple or list index to a uniform method (I1) | 3 | `test_frontend_sampling`, `test_ragged_sequences`, `test_uniform_tucker_tensor_train` |
| the oracle sweeps (their models through `tests/_fits.py`: E1 inside a sweep) | 3 | `test_oracle_sweep` (O1 uniform 8,904 failed subtests; O2; the exact sweep) |
| `test_jax_absent`'s subprocess scripts (a uniform call or a backend batch at an entry) | 2 | |
| the frontend batch refusing a bare packed sample (B1) | 1 | `test_optimizers_frontend::TestReview4aChecks::test_the_batch_is_checked_unless_packed_for_a_uniform_point` |
| `fitting.LeastSquaresBatch is backend.fitting.LeastSquaresBatch` asserted | 1 | `test_least_squares_oracle::TestTheOracle::test_reachable_from_the_frontend` |
| a user's batch type no longer `check`ed at entry (read so at revision 0; **corrected by part A's build, decision 126**: the test makes "a user's own type" by subclassing the batch's *name*, so with the frontend name the stub is a frontend batch, handed over as `.data`, and never reaches the backend's "has no take"; red under the final design too, not only the prototype's error. Part A gives the stub the backend class as base, what it subclassed before; **part R** (E1 refuses a backend batch, subclasses included) must make it a type of its own) | 1 | `test_optimizers_frontend::TestFrontendOnlyAndUserOracles::test_a_user_batch_without_a_draw` |

No node is red for a numerical reason; every one is a call form or a type the design changes on purpose, or the one
prototype error. **The uniform frontend's sampling results are otherwise right**: the tests that already passed packed
operands (and the `.array` path) stay green.

### 2.3 Against the plan's numbers

The plan: "135 tests, 13 module doctests and `docs/sharing.md` reach an automatic conversion today" (measured before K0
by another method, frontend and backend together; the backend ones are K5's). On today's tree, for K4's frontend
change: **117 test nodes, 10 module doctests, no page, no example** (§2.4). `docs/sharing.md`'s uniform example uses the
optimizers' 2026.5.0 form, which the translation keeps running: green. K0 to K3 changed the suite (K0 deleted 98
tests; the entries tests were converted to tuples in K3), so the counts are not comparable term by term; the run, not
the old count, is the list the conversion works from.

### 2.4 Outside the suite: module doctests, pages, examples (`k4/proto_outside.sh`, status `k4/proto_outside_status.txt`)

- **Module doctests: 10 failed, 327 passed**: `UniformTuckerTensorTrain.apply`, `.apply_corewise_transpose`,
  `.entries`, `.probe`; `UT3Tangent.apply`, `.entries`, `.probe`, `.probe_transpose`; `fitting.LocalModel` (its
  uniform example: a ragged batch on a uniform point); `optimizers.newton_cg` (likewise). Each is a docstring K4
  rewrites (prose §4). The prototype's `PackedVectors` doctest passes.
- **Pages: 48 run one by one, none red** (`docs/sharing.md` and `docs/fitting_and_optimization.md` use the old form on
  uniform points, translated).
- **Examples: 14 run, none red**; the two uniform examples print exactly the lines of the tree before K4 (their output
  on `2b4965ae` and on the prototype compared line by line, timing lines aside: identical; the translation, and
  §3.12's fits agree to 10 digits).

### 2.5 Sphinx

`python -m sphinx -W --keep-going -b html` on the prototype's `docs/` (log kept only in scratch, deleted): **one
warning, an artifact of the scratch copy** (`release_notes.md:306` includes `CHANGELOG.md`, which the archive did not
carry); **none from the two classes of one name**. The built pages: `autoapi/t3toolbox/fitting/LeastSquaresBatch.html`
and its methods, `autoapi/t3toolbox/uniform_tucker_tensor_train/PackedVectors.html` and its methods; the frontend
module page's short `:py:class:`LeastSquaresBatch`` (`fitting.py:8`) resolves to `#t3toolbox.fitting.LeastSquaresBatch`
(the module's own); the backend's short references stay in the backend module. So the plan's third concern does not
materialize on the prototype; the build reruns Sphinx with the final texts (which add qualified references both ways)
and reads the built pages of the two classes (`docs/conf.py` has no `nitpicky`: an unresolved short name would render
silently, so the reading, not `-W`, is the check).

---

## 3. The design

### 3.1 `PackedVectors`

**The mathematics.** A per-mode object is an element of a direct sum `⊕_i (lead ⊗ ℝ^{N_i})`. The packed array is its
image under the zero-padding embedding into `ℝ^d ⊗ lead ⊗ ℝ^N`, which is injective but not surjective, and whose
left inverse (the restriction to the real slots) needs the `N_i`. So the packed array alone does not determine the
element (a zero of the padding is a zero of the data), and the pair `(array, mode_sizes)` is the faithful object; the
padding is a complement on which every uniform function is constant (G2). Hence: `mode_sizes` is part of the value
(compared wherever data meet a tensor), the padding is not (never validated on input, zero on output), and there is no
arithmetic on the class (elementwise operations on the array preserve the embedding's image only if they map zero to
zero; a user's `loss_gradient(z.array, y.array)` may not, which is harmless because the padding is never read, but the
class should not pretend to be a vector space).

**The surface** (the plan's §4.1, fixed): `PackedVectors(array, mode_sizes)`; `PackedVectors.pack(vectors, N=None,
order=())`; `unpack()`; the fields `array` (a leaf) and `mode_sizes` (static, normalized to a tuple of Python ints);
`validate()` run at construction (the library's other classes' practice); `common.ExplicitEquality` (`==` a
`TypeError`, unhashable); a structural `__repr__` (never the values). **Ruled by the maintainer (decision 117):** the
read-only properties `d` and `N`; `allclose(other, rtol=None, atol=None)` (what the objects represent: the real parts,
norm-relative as the library's other `allclose`, the padding and `N` not read; different mode sizes, or arrays of other
shapes but in `N`, **raise**, structural, as `UniformTuckerTensorTrain.allclose` does for shapes; **a boolean of
shape `()` computed with `xnp`, numpy or jax as the arrays are, running under `jax.jit`**, as the tensor's (ruled on
round 2's S2); one verdict for the whole object, its stacks included, since the class cannot tell its stack axes from
its sample or jet axes) and `corewise_equal(other)` (bitwise, padding included, a Python `bool`, `False` on any
mismatch, never raises, as `UniformTuckerTensorTrain.corewise_equal`, which also returns a `bool` and reads values).
Rows P8, P9.

**Static and data; the compilation key.** Registered with `jax.tree_util.register_pytree_node`: children `(array,)`,
aux `mode_sizes` (a tuple of Python ints, hashed by value). Two `PackedVectors` of the same mode sizes and array
shapes and dtypes are one compilation key; of other mode sizes, another (measured on the prototype: a jitted
`lambda u, v: u.probe(v).array` has cache size 1 after a second object of the same sizes, §5.1's test pins it). The
mode sizes being static is what lets the frontend compare them under `jit` (two tuples).

**Validation** (prose §0, rows P1 to P7): `mode_sizes` a tuple or a list of integers (not `bool`; an array refused:
static structure), then `array` read by its structure, an object with `shape`, `ndim` and `dtype` that is not a tuple or
a list (numpy, jax, a tracer and a `jax.ShapeDtypeStruct` pass: F6), with `ndim >= 2`, `d >= 1`, `len(mode_sizes) == d`, each `0 <= N_i <= N`.
Not validated: the padding (liberal in), the dtype (a `PackedVectors` of integers is not refused: nothing in the
library makes one, and refusing a dtype would be a check no use needs). **Which precedent (F6):** the uniform T3's,
shapes checked when jax rebuilds the object, not K1's backend batch (static fields only), because the class's whole
reason is its structure, and a structure check on shapes runs on every abstract value jax builds (tracers,
`ShapeDtypeStruct`: `jax.eval_shape(lambda u, q: u.probe(q), ux, pv)` and the same through a packed batch and
`local_model` run on the revised prototype). What still fails is what fails for a uniform T3: `tree_map` to `None` and
an unflatten with sentinels (refused by P1). `jax.vmap` over the mode axis is not supported, **and not always refused**:
when `W == d` the mapped tracer passes the validation and the engine reads `W` as the modes (the reviewer's
measurement); the sample stack `W` is the batch axis.

**Junk in the padding, until K5 (F3).** The engine masks the sample and a held `c` by a product until K5, so K4's texts
promise **finite** junk only: with `inf` or `nan` in a packed operand's padding, 14 of the 20 methods give non-finite
real values (the reviewer's run); a relative misfit `(z - y) / y**2` writes `0/0` into the padding of a custom loss's
`c`; `unscale_coordinates` with `inf` in the scales' padding writes `nan` into the core padding. The stronger promise
("anything, `inf` and `nan` included") is written in K5 with the masking by selection that makes it true. The
mathematics above (the padding a complement on which the uniform functions are constant) holds for finite values.

**`pack`** (decision 91): refuses anything but a tuple or a list in its own words (K1 to K3), reads `order` with
`contractions._read_order` (K4), calls `packing.pack_vectors(vectors, N, len(order))` (every member check is there; its
refusals re-raised with the prefix `PackedVectors.pack: `, K5, D4), and **then** reads the widths,
`tuple(int(np.shape(v)[-1]) for v in vectors)`, from the members `pack_vectors` has accepted. `order` (not `len_P`)
because the jet shape is the user's concept (notes §5); it matters only for input jets whose jet sizes differ by mode,
and the docstring says so.

**`unpack`**: `packing.unpack_vectors(self.array, self.mode_sizes)`; numpy views, as the backend's.

**Where a `PackedVectors` is due, and nothing else** (the plan's §4.1 list, measured against the tree): the sample of
probe and apply on the 12 `ww` parameters of the two classes; `probe`, `probe_corewise_tangent` and `UT3Tangent.probe`
return one; `c` of `probe_corewise_transpose`, `probe_corewise_hessian`, `UT3Tangent.probe_transpose`; the frontend
batch's packed sample (probe, apply), probe `y` and full weight; `LocalModel.residual` and `jacobian` (probe, uniform);
the batch's `data_metric` (probe, packed); `scales` of `UniformTuckerTensorTrain.unscale_coordinates`. Bare arrays: the
entries index, apply's and entries' `y`, `c` and full weight, the block weight.

### 3.2 The uniform frontend methods

Each method below: the per-mode argument through `_require_packed(value, name, who, noun, shape, N, order)` (U1 to U5)
or the index through `_require_index_array(index, who)` (I1 to I3), then **one call of its backend twin on `.array`**
(the twin unchanged, K5's), then a probe-type result wrapped `PackedVectors(result, self.shape)`.

| method | takes (after K4) | returns | twin | checked here | checked by the engine |
|---|---|---|---|---|---|
| `ux.entries(index)` | one array `(d,)+W` | `W+C` | `ut3_entries` | container (I) | `d`, dtype (not bool), range (numpy) |
| `ux.apply(ww, order)` | `PackedVectors` | `F+W+C` | `ut3_apply` | container, mode sizes, `N` (U) | the jets' count, `W`, `C` |
| `ux.probe(ww, order)` | `PackedVectors` | `PackedVectors` `(d,)+F+W+C+(N,)`, `mode_sizes = ux.shape` | `ut3_probe` | U | as `apply` |
| `ux.apply_corewise_transpose(ww, c, order, sum_over_samples)` | `PackedVectors`, `c` an array | the supercore pair | `ut3_apply_corewise_transpose` | U on `ww` | `c`'s shape |
| `ux.entries_corewise_transpose(index, c, ...)` | one array | the pair | `ut3_entries_corewise_transpose` | I | |
| `ux.probe_corewise_transpose(ww, c, ...)` | two `PackedVectors` | the pair | `ut3_probe_corewise_transpose` | U on both | `c`'s shape |
| `ux.probe_corewise_tangent(ww, core_directions, order)` | `PackedVectors` | `PackedVectors` `(d,)+F+W+K+C+(N,)` | `ut3_probe_corewise_tangent` | U; the directions by `t3._check_core_directions` (as today) | |
| `ux.probe_corewise_hessian(ww, c, core_directions, ...)` | two `PackedVectors` | the pair | `ut3_probe_corewise_hessian` | U on both | |
| `ux.apply_corewise_tangent` / `_hessian` | `PackedVectors` (`c` an array) | `F+W+K+C` / the pair | the twins | U | |
| `ux.entries_corewise_tangent` / `_hessian` | one array | `W+K+C` / the pair | the twins | I | |
| `ux.unscale_coordinates(scales)` | `PackedVectors` `(d, N)` | a `UniformTuckerTensorTrain` | `ut3_unscale_coordinates` | U, and `ndim == 2` (U6) | none (the backend does not check packed scales) |
| `v.probe(ww, order)` (`UT3Tangent`) | `PackedVectors` | `PackedVectors` `(d,)+F+W+K+C+(N,)`, `mode_sizes = v.shape` | `utv_probe` | U (noun "this tangent", `N` the frame's) | |
| `v.apply`, `v.entries` | `PackedVectors` / one array | `F+W+K+C` / `W+K+C` | `utv_apply`, `utv_entries` | U / I | |
| `UT3Tangent.probe_transpose(frame, ww, c, ...)` | two `PackedVectors` | a `UT3Tangent` | `utv_probe_transpose` | U on both (noun "the frame") | |
| `UT3Tangent.apply_transpose`, `entries_transpose` | `PackedVectors` / one array; `c` an array | a `UT3Tangent` | the twins | U / I | |

**No check twice, none missing.** The frontend checks what only it can: the container (a `PackedVectors` carries
widths, a tuple or a bare array does not) and the mode sizes (no backend function can know them). Everything that
survives packing stays the engine's (`d` of an index, the jets' count, `W`, `K`, `C`, `y`'s and the weights' shapes,
the index's dtype and range), as the plan's §1.2 assigns it. **One deliberate overlap:** `N`. The plan's §4.1 has the
frontend compare it, and the engine compares the packed sample's last axis with the frame's too
(`_check_stacks`, the uniform branch). Both are kept: the frontend's names the fix in the user's terms
(`PackedVectors.pack(ww.unpack(), N=6)`) and makes the engine's unreachable from the frontend; the engine's remains the
only one a backend user meets. (D2; a two-tuple comparison.)

**What replaces `_check_sample`** (it called `packing.check_index(tuple(index), shape)` for an index and
`packing.check_vectors` for a ragged sample, and nothing for a packed one): for a `PackedVectors`, the mode-size and
`N` comparison (stronger than `check_vectors` on the dimension that packing destroys; the rest the engine's); for an
index, `check_index`'s count, dtype and shape checks are the engine's `d` check and `_uniform_index`'s dtype check
(one array has one shape, so "one `W`" holds by construction), and its range check is `_uniform_index`'s (numpy; a jax
index is unchecked, as today on the uniform layer). **What replaces `_as_index`**: nothing; a nested list is refused (I1).

### 3.3 The entries index on the uniform frontend; the bool (decisions 106, 112)

One integer array `(d,)+W` (notes §4, the plan's §4.2): `ux.entries(np.array([9, 4, 7]))`; `ux.entries((9, 4, 7))`
and every tuple or list raise I1, naming `t3toolbox.backend.packing.pack_index` (the plan's ruled word and the maintainer's,
decision 120: "Backend packing function"; `np.stack` gives the same array and the page says so; notes §3c rules no free
packing function in the frontend, so the fix is the backend's function by its full path). **The plan's "a uniform fit
names no backend module" is about fits**: a fit's batch packs its own index (`batch.pack()`); a direct `ux.entries`
call on numpy's multi-index is the one place a frontend user names `packing` (or uses `np.stack`). **The bool beside integers is closed at the frontend by construction:** `(True,
0, 1)` is a tuple, refused by its container; a numpy array cannot mix a bool with integers (numpy's `np.array([True, 0,
1])` is `int64`: the user's own conversion, read as 1, documented as numpy's reading), and an array of dtype bool is
refused by the engine's dtype check (`ValueError`, measured: page passage). The backend twins (`ut3_entries(ux.data,
(True, 0, 1))`) still read a sequence until K5, which refuses it; the ragged layer's `[True, 0]` member stays numpy's
reading (decision 112, for P19). A traced list index under `jit` (K3's leftover) is refused by its container before it
is read. `UT3Tangent.unit(index)` is a mode-index, not a sample: untouched.

### 3.4 What a ragged object meets on the uniform frontend, and the reverse

- uniform method, ragged argument: U1 (`TypeError`, "pack it once with `PackedVectors.pack(ww, N=6)`"); bare array: U2
  ("wrap ... `PackedVectors(array, (4, 5, 6))`"); a tuple index: I1. The plan's rulings (§4.2 "Refusals").
- ragged method, `PackedVectors`: K3's refusal stands (`TypeError` from `packing.check_vectors`, "got a
  PackedVectors"; `x.entries(pv)` names `tuple(index)`). Its fix names `packing.unpack_vectors(packed, mode_sizes)`,
  one step from `pv.unpack()` (open point O5).

### 3.5 The frontend batch (the plan's §4.3)

**A second class named `LeastSquaresBatch`, in `t3toolbox.fitting`** (the maintainer's design F and §14.1), exported
as `t3toolbox.LeastSquaresBatch` (the top-level import line is unchanged and now reaches it). Its fields are the
backend's, in the backend's order, with the same keyword-only rule after `y`; its types (prose §1) add `PackedVectors`
to the per-mode members.

**Validated at construction** (structural, always; when jax rebuilds it too): the kind and the order by the backend's
own checks (B0: one private reader, `backend/fitting._read_kind_and_order(kind, order, who)`, the constructor's lines
moved verbatim with the class name a parameter); each member in a form its field has (B1 to B3: per-mode members a
tuple, a list or a `PackedVectors`; the entries index a tuple, a list or one array; members with no mode axis not a
tuple, a list or a `PackedVectors`); the per-mode members in one form (B4); packed members agreeing in their mode sizes
and in `N` (B5, B6). Ragged members' mode sizes are not compared at construction (the plan's list): `pack` refuses
members that disagree (B8, `pack_batch`'s check), and a ragged point's entry checks the batch whole (`check`).

**The form of a batch** is its per-mode members' (private `_form()`: `'ragged'`, `'packed'` or `None` when no per-mode
member is given, as in `LeastSquaresBatch('apply', (2,), None, y, ...)` for `data_metric` alone); **its mode sizes and
`N`** those of its first `PackedVectors` member (private `_mode_sizes()`; `None` for a ragged batch and for a packed
entries batch, whose index has no edge: there is nothing to compare, and the engine checks the index's `d` and range).

**Methods, each thin over the backend's on `.data`** (prose §3 has their texts):

- `data` (property): `fitting.LeastSquaresBatch` of the backend with each `PackedVectors` as its `.array`. A plain
  property, rebuilt on each read (the backend constructor's checks are a few comparisons; a cached copy would be one
  more thing for jax to rebuild).
- `pack(N=None)`: refuses a packed batch (B7, `TypeError`: a wrong container); `uniform_fitting.pack_batch(self.data,
  N)` (B8: its refusals in the method's words); the packed per-mode members wrapped with the widths of the ragged
  members `pack_batch` has accepted. An entries batch's index becomes one array.
- `unpack()` (decision 120): the inverse of `pack`, with no argument (each packed probe-type member is a
  `PackedVectors` and carries its mode sizes; the entries index carries none and needs none). Each `PackedVectors`
  member becomes its `.unpack()`, a tuple of `d` arrays of the real widths; the entries index, one array `(d,) + W`,
  becomes `packing.unpack_index(index)`, a tuple of `d` integer arrays, numpy's multi-index; every member with no edge
  (apply's and entries' `y` and full weight, the block weight) and `minibatch_scale`, `drawn_indices` is the same
  object (a drawn batch stays a draw, its scale and indices as they were). **On a ragged batch it raises a
  `TypeError`** (B7u), as `pack` does on a packed one (B7): by G3 one operation, one form in and the other out, and a
  function that returned its argument for one form and converted the other would make the form of its result depend
  on its input's, the mirror the arc removes. A new batch object; the dataclass is frozen, and on numpy its unpacked
  members are views of the packed arrays (shared memory, as `PackedVectors.unpack` and `unpack_vectors` say: copy one
  before writing into it); the members passed through are shared. Traceable (static slices; measured: a jitted
  `lambda b: b.unpack()` returns the ragged batch, its scale and drawn indices unchanged). It is what E5 names: a
  ragged point given a packed batch is told "`batch.unpack()` is the ragged batch". Input jets packed with jet sizes
  that differed by mode come back with the largest, the extra coefficients zero.
- **A batch with no per-mode member** (no sample; for probe no `y` or full weight either: one made for
  `data_metric` alone) has no form: `pack` and `unpack` both raise a `ValueError` (B7n: "this batch has no per-mode
  member (no sample): there is nothing to pack / unpack"), checked before anything is called (on the prototype `pack`
  leaked the backend's raw `IndexError` from `pack_batch` with `N=None`, and `unpack` said "ragged already", untrue: the
  second reviewer's P-1). The backend `pack_batch`'s own `IndexError` on such a batch is **K5's** (the uniform backend's
  refusals), listed there. **The frontend never reaches it** (S1, round 2): a legal probe batch of a `y` or a full weight
  only, with no sample, reached it too with `N=None` (`pack_batch` reads `N` off the sample); the frontend `pack`
  already reads the ragged members' widths, so with `N=None` it passes `N = max` of them (the sample's, or `y`'s or the
  full weight's), and `pack_batch` always receives an `N`. Measured on the prototype (`proto_edit_r4.py`): both batches
  pack at `N=None` and `unpack()` gives them back.
- `take(indices)`: the backend `take` on `.data`, the result wrapped with this batch's mode sizes; the scale and the
  drawn indices as the backend makes them. Traceable. The drawn members' padding is the batch's own, as given (a
  gather; a batch from `pack` has zeros there): said in its docstring.
- `data_metric(r)`: a packed probe batch takes and returns a `PackedVectors` of its mode sizes and `N` (B9, B10: the
  same `_require_packed`, noun "the batch"), **its padding selected to zero with the mode sizes** (`where`, the zero of
  the array's dtype; F4: the backend metric states zero padding in and multiplies, so a junk-padded `r` gave a
  non-canonical result; the frontend has the widths, so "every `PackedVectors` the library returns has zero padding"
  holds, and `x.probe_corewise_transpose(ww, batch.data_metric(r))` is canonical end to end); a ragged batch a tuple or a list; apply and entries one array; a
  `PackedVectors` given to a ragged or apply/entries batch is refused (B11). The plan's §4.3 example
  (`batch.data_metric(dataclasses.replace(z, array=z.array - batch.y.array))`) runs on the prototype.
- `check(shape, stack_shape=())`: on a ragged batch the backend `check` on `.data`; on a packed batch, the mode sizes
  against `shape` (B12), then the backend `check` on the members unpacked with them (`PackedVectors.unpack`,
  `packing.unpack_index`). **One verdict for a batch and its packed form** (D5; the alternative, the backend's
  `TypeError` "check before packing", would tell a frontend user to do what the class has made unnecessary: it keeps
  the widths).
- `n_measurements` (property): the backend's on `.data`.
- `__repr__`: `t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), packed, mode_sizes=(4, 5, 6), N=6)`; the
  backend class gains `t3toolbox.backend.fitting.LeastSquaresBatch(kind='apply', order=(), ragged)` (today the dataclass
  default, which prints every array). Structure only; never raises.
- `==`: a `TypeError` (B13), `__hash__ = None`, as the backend's.

**The pytree:** children the six members (a `PackedVectors` is itself a node, its mode sizes in the treedef), aux
`(kind, order)`. A second batch of the same kind, order, mode sizes and array shapes is the same compilation key
(measured on the prototype: a jitted `b.data_metric(b.y)`, `b.take(i)` and `local_model(UNIFORM_COREWISE, oracle, b,
ux).objective_value` each have cache size 1 after a second packed batch of the same sizes; a batch packed to another
`N` is refused by E4 under `jit` too, the comparison being of static tuples; §5.1 pins it).

**The two names.** `isinstance(b, t3toolbox.fitting.LeastSquaresBatch)` is the frontend's; each message of the frontend
batch is prefixed `t3toolbox.fitting.LeastSquaresBatch`, each refusal of a backend batch at an entry names both modules
(E1), and both `repr`s name their module (§2.5 measures the docs).

### 3.6 `prepare_batch`

`prepare_batch(batch, x, who, what='the batch', check=True)` (private; prose §1, §3): `None` passes; a backend
`LeastSquaresBatch` raises E1; any other type that is not the frontend batch (a user's own batch with a user's own
oracle) passes through with its own `check(x.shape, stack_shape=x.stack_shape)` called when it has one and `check` is
true, as today on both layers (the `Oracle` protocol's O-29: "which the frontend calls, always with the model's
`stack_shape`, where a batch enters"; the plan's "passes through unread" is about its arrays); the frontend batch: on a uniform point, ragged raises E2, packed of other
mode sizes or `N` raises E3, E4 (skipped for a packed entries batch, which has none); on a ragged point, packed raises
E5; then **on both layers** the batch is checked whole, `batch.check(x.shape, stack_shape=x.stack_shape)` (on a
packed batch D5's unpacked check, numpy views), unless `check=False` (the draws). It returns `batch.data`. F5: without
the check on a packed batch, a structural error (a `y` of `W = (9,)` against a sample of `W = (10,)`) surfaced only from
the engine, after `_setup`'s reduction and geometry; with it, "structural, before any work" holds on the uniform layer
as on the ragged (`test_a_bad_batch_raises_before_any_work`). The engine's checks remain, the backend user's. (A
deliberate second check on the uniform path, of the same kind as D2's: cheap, and it is what the entry promises.) `_is_packed` goes (a batch's form is now read by
its class). `who` and `what` come from the entry, so a message says which call and which batch.

### 3.7 `_frontend_draw`

`_frontend_draw(draw, batch, x0, who)`: each batch a user's draw returns goes through `prepare_batch(drawn, x0, who,
'the batch a draw returned', check=False)` (an attribute read and, on the uniform layer, two tuple comparisons), then
`_same_kind_and_order(batch, drawn, ...)` (as today). The type first, then the kind (a backend batch of the same kind is
told E1, not passed). Its `.data` is what the backend optimizer receives. No packing.

### 3.8 The frontend `LocalModel`

It still holds `(geometry, backend)`; its pytree does not change. Derived on request:

- `batch`: the frontend batch rebuilt from the backend model's (`LeastSquaresBatch._from_data(b, mode_sizes)`, private:
  the per-mode members of a packed backend batch wrapped with the frame's `shape`); a batch of a user's own type is
  returned as the backend model holds it.
- `residual`, `jacobian(p)`: for the probe kind on a uniform frame (the backend batch a library batch of kind `'probe'`,
  the value one array), `PackedVectors(value, frame.shape)`; otherwise as the backend returns them.

So the first thing a user does after a fit, the model at the batch's points, has one type per object: `model.residual`
and `batch.y` are both `PackedVectors`, `batch.data_metric(model.residual)` composes, and `x.probe_corewise_transpose(
batch.sample, ...)` takes `batch.sample` as it is (measured on the prototype).

### 3.9 `unscale_coordinates`

`UniformTuckerTensorTrain.unscale_coordinates(scales)`: `scales` a `PackedVectors` of the tensor's mode sizes and `N`
(U1 to U5), its array `(d, N)` (U6), passed as `.array` to `data_preparation.ut3_unscale_coordinates`, which takes a
packed `(d, N)` today and sets the padding of the scales to zero from `shape` itself. The ragged-form check
`check_coordinate_scales` leaves the uniform method (it reads a ragged sequence; the mode sizes replace it). Not
released (added on this branch), so no released call changes. The ragged method is untouched (its `ValueError` for a
wrong container is K6's, with `check_coordinate_scales`: §9 O7).

### 3.10 The translation of the 2026.5.0 call form (the plan's §4.4, K4's row)

`_old_fit` builds the frontend `LeastSquaresBatch` (ragged, as its arguments are); `_translate`, for a uniform `x0`,
packs it with `batch.pack(N=x0.N)` (so a start padded wider than its largest mode works), the validation batch
likewise, and passes `N` to `_old_draw`, whose batches are packed the same way. It is the one frontend entry that packs
for the user (the old form had no packed batch). It calls none of K6's renamed helpers. **Measured** (§3.12): every old
form on a uniform `x0` gives the fitted tensor of the tree before K4 to 10 digits (`k4/released_fits_records.txt`, the
three trees side by side). The old probe data given as one packed array (2026.5.0's uniform layer took it) is unpacked
by `_old_fit` as today.

**On a ragged start (M4, round 2)** an old packed sample is refused by the translation itself (row T2, a `TypeError`:
"the old call form takes a ragged sample on a TuckerTensorTrain, a tuple or a list of d arrays; got one array
(packed)"), in place of the frontend batch's B1, which named a batch the user never built (2026.5.0 raised a raw
broadcast error there). Measured on the prototype.

**An old packed sample (F1, the review's blocking finding).** 2026.5.0 and the tree before K4 also take a **packed
sample** in the old form on a uniform start (one input-jet array; either array of `(ww, pp)` for a derivative kind; a
packed `val_sample`; an old draw returning packed arrays); revision 0's prototype refused them with B1. `_old_fit` now
reads them first (`_old_sample_ragged(kind, sample, shape, N)`, private): an array whose last axis is the point's `N` is
unpacked with `x0.shape` (`unpack_vectors`), then everything proceeds as for a ragged sample; **an array of another
width is refused** (row T1, a `ValueError`), as 2026.5.0 and today refuse it through the engine (D15: the old form is
kept exactly, not made more liberal; an array narrower than a mode size is the same row). The draw and the validation
sample go through the same function. Measured on the three trees (`k4/released_fits_records_r1.txt`, the revised
prototype `proto_edit.py` + `proto_edit_r1.py`): probe with a packed sample and ragged data, both packed, apply packed
with a packed `val_sample`, `probe_derivatives` with a packed `(ww, pp)`, `mc_sgd` with an old draw returning packed
arrays: the same fitted tensor on all three to 10 digits; a sample packed to `N + 2`: refused on all three (the
engine's broadcast error in 2026.5.0, the engine's `ValueError` before K4, T1 after).

### 3.11 The custom-loss walk; a uniform fit that names no backend module

The plan's §4.1 walk runs on the prototype as written (`ww_p = PackedVectors.pack(ww)`, `y_p = PackedVectors.pack(y)`,
`z = ux.probe(ww_p)`, `c = dataclasses.replace(z, array=loss_gradient(z.array, y_p.array))`, `g =
ux.probe_corewise_transpose(ww_p, c)`; `loss_gradient` must leave the padding finite until K5, F3: a relative misfit
that divides by `y` is written with `np.where` on the real slots, and the test and the docs say so), and its `g` equals the ragged `x.probe_corewise_transpose(ww, c.unpack())`
(§5.1's test). A uniform fit with only top-level names: `t3t.LeastSquaresBatch('probe', (), ww, y).pack()`,
`t3t.newton_cg(t3t.UNIFORM_MANIFOLD, t3t.LeastSquaresOracle(), batch, ux0)`, `t3t.PackedVectors` for the model's
residual: no `t3toolbox.backend` import (the test reads its own source for the word `backend`). The entries kind
too (the batch packs the index). The test is about fits, as the plan's words are (decision 120): a direct `ux.entries`
call on numpy's multi-index is the one place a frontend user names `packing` (`pack_index`), or uses `np.stack` (§3.3).

### 3.12 What a user of 2026.5.0 meets

From runs on `git archive v2026.5.0`, on the tree before K4 and on the prototype (`k4/released_rows.py` and
`k4/released_fits.py`; records `k4/released_rows_records.txt`, `k4/released_fits_records.txt`). The transposes' argument
orders changed on this branch before K4 (the P arc: `c` first in 2026.5.0); the rows call each tree in its own order.

| released call | 2026.5.0 | before K4 | after K4 (prototype) |
|---|---|---|---|
| `ux.probe(ww)`, `ww` a list or tuple of `d` arrays | a tuple of `d` arrays (ragged out) | the same | `TypeError` U1, naming `PackedVectors.pack(ww, N=6)` |
| `ux.probe(packed)`, one array `(d,)+W+(N,)` | the packed array | the same | `TypeError` U2, naming `PackedVectors(array, (4, 5, 6))` |
| `ux.apply(ww)` / `ux.apply(packed)` | runs | runs | U1 / U2 |
| `ux.entries((3, 1, 2))`, `[3, 1, 2]`, a nested list, a tuple of arrays | runs (`_as_index`: `np.asarray`) | runs | `TypeError` I1, naming `pack_index` |
| `ux.entries(np.array([3, 1, 2]))`, `ux.entries(rows)` `(d,)+W` | runs | runs | **runs, the same numbers** (the dense check: `True`) |
| `ux.entries((True, 0, 1))` | runs, the bool read as 1 | runs, likewise (decision 106) | `TypeError` I1 (closed by its container) |
| `ux.entries(np.array([True, 0, 1]))` | `int64` by numpy: `X[1, 0, 1]` | likewise | likewise (numpy's conversion, before the library) |
| `ux.apply_corewise_transpose`, `probe_corewise_transpose`, `entries_corewise_transpose` | `(c, ww)` order; `sum_over_probes=False` default | `(ww, c)`; runs on ragged, packed and **mixed** `ww` and `c` | `ww`, `c` `PackedVectors` (U1/U2 otherwise); the index an array |
| `v.probe(ww)`, `v.probe(packed)` (`UT3Tangent`) | ragged out / packed out | the same | U1 / U2 |
| `v.entries(rows)`, `v.entries((3, 1, 2))` | runs / runs | runs / runs | runs / I1 |
| `UT3Tangent.probe_transpose`, `apply_transpose`, `entries_transpose` | `(c, ww, frame)` | `(frame, ww, c)`, ragged or packed | `PackedVectors` (U), an index array |
| the optimizers' old form on a uniform `x0` (`newton_cg` probe with ragged or packed data, apply with `val_sample`, entries with a `(d,)+W` index, `probe_derivatives`; `gradient_descent`; `mc_sgd` with an old draw; `adam` corewise) | runs | runs, **the same fitted tensor** (10 digits; the corewise `adam` row to a relative 4e-10 after 10 steps) | runs, **the same fitted tensor** (the translation packs at `x0.N`) |
| `adam` on a manifold geometry, old form | runs | runs; 3e-4 to 8e-4 from 2026.5.0 after 2 to 4 steps (the second reviewer) | runs, as the base. Not a regression (decision 123): 2026.5.0's own iterate moves by 3.5e-4 under a 1e-14 change of the data (the frame's gauge, chosen by rounding at repeated singular values, enters adam's elementwise moments); checked for descent, not pinned |
| the same with a **packed sample** (probe, with ragged or packed data; apply with a packed `val_sample`; `probe_derivatives` with a packed `(ww, pp)`; `mc_sgd` with an old draw returning packed arrays) | runs | runs, the same | revision 0: `TypeError` B1 (F1); **revision 1: runs, the same fitted tensor (10 digits)** |
| the same with a sample packed wider than `x0.N` | engine's broadcast `ValueError` | engine's `ValueError` | `ValueError` T1 |
| `probe_derivatives` with a packed `ww` and a ragged `pp` (P-2, the second reviewer's rows) | runs | refused (`affine_jet` refuses mixed forms since it became parametric) | runs, 2026.5.0's fitted tensor (each array of `(ww, pp)` read on its own) |

**No silent reinterpretation found.** Every released form that changes meaning is refused loudly; every one that
keeps running gives the same numbers. Looked for and not found: a packed array read as a ragged one (a bare array is
refused by its container, whatever its shape, so a `(d,)+W` sample cannot be read as `d` vectors of width `W`); an
index array of `d = W` (the index is one array on both sides of K4, read the same way); the old form's packed probe data
(unpacked by the translation as before); an old packed sample (F1:
revision 0 refused it; it was not silent, but it dropped a released form; revision 1 runs it). Not released, so no user: `PackedVectors`, `LeastSquaresBatch` (both tiers),
`local_model`'s batch form, `ux.unscale_coordinates`.

### 3.13 User-written oracles; the `Oracle` protocol

Unchanged in substance (the plan's §4.3 last bullets): a frontend `LeastSquaresBatch` reaches any oracle as its
`.data`, a batch of another type passes unread, and the default draw calls the backend batch's `take` and
`n_measurements`. K4 only makes the hand-over explicit (§3.6); the protocol's text is read at the build for a sentence
that says the frontend packs (prose §4 (h)).

---

## 4. The texts

`k4/prose_edits.md`. In full: §0 (every refusal, 40 rows: P1 to P7, K1 to K5, U1 to U6, I1 to I3, B0 to B13, E1 to
E5), §1 (every signature K4 writes or changes, as it will stand: the exact types written out, no alias, no `typ.Any`
written by K4), §2 (`PackedVectors`: the class, `validate`, `pack`, `unpack`, the pytree's comment; its doctests run on
the prototype), §3 (the frontend batch: the class, `data`, `pack`, `take`, `data_metric`, `check`, `n_measurements`,
the `repr`s, `prepare_batch`), §5 (the uniform passage of the ways of asking for entries, decision 109's uniform half:
27 examples, run). **Listed, to be written in full and reviewed before the library changes** (§4 of the prose, (a) to
(k)): the 18 uniform methods' docstrings, `unscale_coordinates`, the fitting and optimizers modules' texts, the
`LocalModel`'s, the backend batch's sentence, the top-level and uniform module docstrings, the pages. No text names a
slice or a part.

---

## 5. The tests

### 5.1 New tests, and what each is checked against (never a uniform method against the same engine call)

One new file, `tests/test_packed_frontend.py` (K3's practice: one table read in one place, no existing class touched):

1. **`TestPackedVectors`**: P1 to P7 and K1 to K5, exact words (the regex before the first `;`); `pack` against
   hand-padded arrays (`np.zeros` and slice assignment: the real block equal to each ragged member, the padding exactly
   zero), with `N` above the widths and with `order=(1,)` and jet sizes 2 and 1 (the zero coefficient written out);
   `unpack(pack(v))` equal to `v` member by member; `mode_sizes` given as numpy integers normalized to Python ints;
   `dataclasses.replace(v, array=...)` keeps the sizes; `==` and `hash` refused; the `repr`; jax: a jitted identity
   returns a `PackedVectors` of the same sizes, a second object of the same sizes does not recompile
   (`jitted._cache_size()` unchanged), another size does; **`jax.eval_shape`** of `ux.probe(pv)` and of a
   `local_model` objective on a packed batch returns the abstract result (F6); `d`, `N`, and `allclose` /
   `corewise_equal` (P8, P9; S2 of round 2: `allclose`'s oracle is its own documented test written out, one
   norm-relative check over the real modes of all modes together, `sqrt(sum ||a_i - b_i||^2) <= atol + rtol *
   max(||a||, ||b||)` with `np.linalg.norm` on the unpacked modes, not `np.allclose`, which is elementwise; true for the
   same vectors with **junk written into one object's padding** and for another `N`; one verdict for a stacked object;
   a 0-d boolean, numpy for numpy and jax for jax, and `jax.jit(lambda a, b: a.allclose(b))` running; raising on other
   mode sizes; `corewise_equal` a Python `bool`, `False` for padding that differs, as `UniformTuckerTensorTrain`'s); `jax.vmap` with `in_axes=1` for the whole object maps the sample axis, and a per-leaf
   `in_axes=(PackedVectors(1, sizes),)` is refused by P1 (P-4).
2. **`TestEveryUniformMethod`**: the 18 methods and `unscale_coordinates`, each given `PackedVectors` (made by
   `PackedVectors.pack` from ragged operands, then **junk written in the padding**, finite `1e3`; `inf` and `nan` are
   K5's, the engine masks by a product until then), against **the ragged layer on the unpacked operands**
   (`ux.to_t3()`'s method, `v.to_t3tangent()`'s; a ragged transpose's tangent compared through `to_dense()`), and the
   values of `probe`, `apply`, `entries` also against `np.einsum` on `to_dense()`. Over: jets `()` and `(1,)` (jet
   sizes differing by mode), `W` of 0, 1 and 2 axes, a stack `C = (2,)`, a tensor padded wider (`from_t3(x, N=8)`)
   with `PackedVectors.pack(..., N=8)`. Every returned `PackedVectors`: `mode_sizes == shape`, padding exactly zero.
3. **`TestTheRefusals`**: every row of prose §0 by function, with each wrong form (tuple, list, bare array, a dict, a
   `PackedVectors` of other sizes, of another `N`; for the index a tuple, a list, `(True, 0, 1)`, a `PackedVectors`),
   exception type and words; the bool array's `ValueError` (the engine's); U7 (a `PackedVectors` where an object of no
   edge is due: the apply and entries `c`, F8).
4. **`TestTheFrontendBatch`**: B0 to B13; `pack` against hand-packed members and the widths; `take` against the ragged
   batch's `take` on the same indices, unpacked (and the scale `n / b` written out); `n_measurements` against
   `prod(W)`; `data_metric` against `gamma * block**2 * full**2 * r` written out with `np.einsum` on the ragged members;
   `data_metric` of an `r` with junk in its padding returns zero padding (F4);
   **`unpack`** (decision 120): the round-trip laws, each against written-out members, not against `pack` alone:
   `b.pack(N).unpack()` equals `b` member by member on the real modes (the ragged members as given; an entries index as
   the tuple of its rows), for every kind, with and without `y`, a block weight, a full weight (with `W` axes of 1),
   jets (`order=(1,)`, jet sizes differing by mode: the unpacked sample has the largest jet sizes, the extra slot zero,
   written out) and a stack `C`; `p.unpack().pack(N)` equals `p` on the real slots and has zero padding where `p`'s
   held junk; `minibatch_scale` and `drawn_indices` passed through (a drawn batch `p.take(i).unpack()` against
   `b.take(i)`); a new object, its non-edge members the same objects; B7u's refusal of a ragged batch; under
   `jax.jit` (`jax.jit(lambda b: b.unpack())(p)`); B7n for `pack` and `unpack` on a batch with no per-mode member (P-1); a probe batch of `y` only, and of a full weight
   only, packed at `N=None` and round-tripped (S1); E5's words at `local_model` and `newton_cg` with a packed batch on a
   ragged point;
   `check`: the backend's rejection table (`tests/test_least_squares_oracle.py`'s rows) run on a batch and on its
   packed form, the same verdict (type and words) for each; the pytree: `jax.jit` of a function of a packed batch, a
   second batch of the same sizes not recompiling; both `repr`s.
5. **`TestWhereABatchEnters`**: E1 to E5 at `local_model`, `newton_cg` (the batch and `val_batch`), `mc_sgd` (a draw
   returning the backend batch; a draw of other mode sizes), `gradient_descent`; a user's own batch type passing
   unread to a user's oracle (a stub oracle recording what it received: the same object).
6. **`TestTheLocalModel`**: on a uniform probe model, `residual` and `jacobian(p)` `PackedVectors` whose `unpack()`
   equals the ragged model's at the same point and batch (`ux.to_t3()`, the batch unpacked); `model.batch` the frontend
   batch, packed, `mode_sizes == ux.shape`; apply and entries models return arrays as today.
7. **`TestTheCustomLossWalk`**: the plan's §4.1 lines verbatim, `g` against the ragged `x.probe_corewise_transpose(ww,
   c.unpack())`.
8. **`TestAUniformFitNamesNoBackendModule`**: the probe and entries fits with top-level names only; its own source has
   no `backend`; the fit's loss decreases and the result is a `UniformTuckerTensorTrain` (what the fit promises, not a
   gauge).
9. **The translation** (existing `TestTheTranslation`, its pre-P16 numbers) gains: an old form on a uniform `x0`
   padded wider than its largest mode (`from_t3(x, N=8)`), against the ragged fit's fitted tensor (the mutant "pack at
   `N=None`" fails it); and **the old packed-sample forms of F1, pinned to the 2026.5.0 numbers** (the fitted tensor's
   relative error and norm on `v2026.5.0`, `k4/released_fits_records_r1.txt` and the reviewer's `released_v265.txt`):
   probe with a packed sample and ragged data, both packed, apply packed, `probe_derivatives` with a packed `(ww, pp)`,
   a packed `val_sample` with packed `val_data`, `mc_sgd` with an old draw returning packed arrays, `probe_derivatives`
   with a packed `ww` and a ragged `pp` (P-2: it ran in 2026.5.0, the branch refused it before K4, the translation runs it
   again); and T1 (a sample packed to `N + 2`) refused with its words. **Not pinned to 2026.5.0's numbers (decision
   123): `adam` on a manifold geometry.** Its rows are checked for running, for the returned type and for descent (the
   loss after the steps below the loss at the start), the test saying why in the mathematics: "adam's iterates on a
   manifold geometry depend on the frame's gauge, which rounding chooses at repeated singular values; the corewise
   geometry is the reproducible one". **K4 pins no number of 2026.5.0 for `adam` on a manifold geometry** (M5; the
   suite's existing `adam` pins are on `UNIFORM_COREWISE`, where the branch agrees with 2026.5.0 to 2e-11, the second
   reviewer's measurement). The corewise `adam` rows and every other optimizer's rows stay pinned. (This
   note's own record, `k4/released_fits_records*.txt`, has one `adam` row, on `UNIFORM_COREWISE`, 10 steps: its norm
   1.6116830379 on `v2026.5.0` and 1.6116830372 on the base and the prototype, a relative 4e-10, so a corewise pin
   after 10 steps is set at 1e-9, or taken after fewer steps, as the reviewer's 2e-11 rows are.)

### 5.2 The tests that break, and how each is converted

The 117 nodes of §2.2, by the conversion each needs (by hand, file by file; the conversion idioms below; K3's lesson:
a mechanical rewrite breaks wherever the same object also serves another use):

- **CALL-U (49 nodes):** a uniform method given ragged `ww` / `c` / `scales` or a bare packed array: wrap at the call,
  `PackedVectors.pack(ww, N=ux.N[, order=order])` (or `PackedVectors(arr, ux.shape)` where the test built the packed
  array itself), and read a probe-type result with `.unpack()` where the test compared it with ragged values, or
  `.array` where it compared packed arrays. The tests whose subject *is* the mirroring
  (`backend/test_uniform_fitting::TestUniformSamplingMirror::test_probe_mirrors_and_agrees`, `test_apply_accepts_both`,
  `test_probe_derivatives_mirrors_and_agrees`; `test_frontend_sampling::TestTheChecks::test_entries_takes_no_order_and_converts_a_nested_list`;
  `test_ragged_sequences::TestTheUniformLayer::test_the_frontend_takes_either_form`; the two of `test_data_preparation`
  that pass ragged scales and assert their refusals' words) become tests of the new behaviour: the packed form agrees
  with the ragged layer, and the ragged form is refused (U1, I1), in part R (they assert that today's forms run, which
  part A keeps true).
- **CALL-B (47 nodes):** a backend batch at a frontend entry. **Converted by flow, not by import (F2): the batch's
  class follows the entry it reaches.** `tests/_fits.py` is a backend harness (`Fit` calls `backend.optimizers` with its
  batch; `uniform()` packs with `pack_batch`): it keeps the backend class, and only `old_model` (`:239`), which hands its
  batch to `fitting.local_model`, builds the frontend batch from the same members (packed for a uniform `x` with
  `pack()`), which covers the 22 of `test_fitting` and the three sweeps; the backend's own batch tests
  (`test_least_squares_oracle`, `test_oracle_data_space`, `test_block_sums`) stay on the backend class; `test_dispatch` (10), `test_optimizers_frontend` (13), `test_ragged_sequences` (2) likewise at their
  construction sites. Where the same batch also goes to a backend function (`pack_batch`, `oracle.query`,
  `bopt.local_model`), that call takes `batch.data` (the plan's first measurement: on the ragged layer the frontend
  batch works there by duck typing, on the packed one it does not).
- **PACK (10 nodes):** a ragged frontend batch on a uniform point: `batch.pack()` (or `pack(N=ux.N)`) at the call.
- **EXPECT (5 nodes):** tests whose assertion is about what K4 changes: `test_least_squares_oracle::...::test_reachable_from_the_frontend`
  (the identity of the two classes: becomes "each tier has its class, the frontend's `.data` is the backend's"),
  `test_optimizers_frontend::TestReview4aChecks::test_the_batch_is_checked_unless_packed_for_a_uniform_point` (a
  packed batch built by hand from bare arrays: built from `PackedVectors`, and the refusal of bare arrays a row of B1),
  `test_jax_absent`'s two scripts (their uniform calls and batches converted in the script strings), and the user-batch
  test (corrected by part A's build, §2.2's row: its stub subclasses the batch's name; part A bases it on the backend
  class, part R makes it a type of its own, since E1 refuses backend batches and their subclasses).

- **MASKED by a `ValueError` (M3, round 2): a rule for part T.** A converted test whose subject is the **engine's**
  structural check of a packed operand (its `d`, its `N`) meets the frontend's U4 or U5 first, a `ValueError` too, so
  the F14 scan (`TypeError` only) cannot see it. Such a test keeps its subject by matching the engine's words (an
  `assertRaisesRegex` on `sampling_variables: ...`), or by calling the backend twin on `.array`, where the engine's check
  is the only one. Part T's review checks every `assertRaises(ValueError)` site it converts (the reviewer's
  `r2_masked_scan.py --all` lists them), and part T's handover lists them.
- **MASKED (F14):** a test that stays green after K4 while no longer reaching its subject, because K4's container
  refusal raises the same exception type first: `test_frontend_sampling.py:193`,
  `test_an_integer_order_raises_a_type_error` (`self.xu.probe(ww, 2)` with a ragged `ww` and `assertRaises(TypeError)`:
  U1 answers before the order is read). Converted to a `PackedVectors` so the subject is reached. **The scan, made
  (revision 2; record `k4/f14_scan_record.txt`):** `k4/f14_select.py --all` selects every test method with an
  `assertRaises`/`assertRaisesRegex`/`pytest.raises` that may expect a `TypeError` (`TypeError`, `Exception`, or a
  tuple naming them): 69 nodes; they were run on the prototype with a shim (`proto_edit_r2.py --shim`) recording, by
  node, every `TypeError` the uniform refusers (`_require_packed`, `_require_index_array`), `prepare_batch` and the
  batch's member reader raise. Four nodes meet a K4 container refusal: `test_frontend_sampling::TestTheChecks::
  test_a_malformed_sample_raises` (12 times) and `::test_a_direction_is_a_pair_of_core_sequences` (5) and
  `test_ragged_sequences::TestTheUniformLayer::test_the_frontend_takes_either_form` (3) are **red** on the prototype
  (already in §2.2's list: their expectation is another exception, or none); **`test_an_integer_order_raises_a_type_error`
  is the one green node: the only masked test.** Its uniform calls get a `PackedVectors` `ww` in part T. (Not
  covered by the scan: a test that catches a `TypeError` with `try`/`except`; a grep finds none around a uniform
  call.)

**Which part converts which** (§7.1): with part A's library (both forms accepted), CALL-U, CALL-B and PACK are
converted in part T and stay green before and after; the EXPECT nodes and the mirroring tests named above change with
part R. Part A itself turns red only what the export switch and the new class touch directly (here: the identity test
and the hand-built packed batch, two nodes), measured again by a run on part A's library before part T starts.

### 5.3 Mutations (in a scratch copy, `python -B`), each with the test that must kill it

The mode-size comparison removed (U4; 2, 5); the `N` comparison removed (U5; 3); a probe output wrapped with `None` or
the wrong sizes (2); `_require_index_array` accepting a tuple (3); `PackedVectors.pack` reading the widths from the
packed array (`N` for every mode) (1); `validate`'s range check removed (1); the batch's agreement check removed (B5;
4); `prepare_batch` passing a backend batch (E1; 5), skipping the mode sizes (E3; 5), packing a ragged batch for the
user (E2; 5); `take` rewrapping with no sizes (4); `data_metric` not comparing sizes (B10; 4); `check` on a packed
batch skipping the unpacked check (4); `LocalModel.residual` not wrapping (6); the translation packing at `N=None` (9);
the pytree's aux carrying the object's identity (`id(v)` beside the mode sizes: every new object a new compilation
key; 1's and 4's no-recompile rows); the mode sizes made a child instead of aux (the comparison then fails under
`jit`; 2's jitted rows).

---

## 6. Pages and examples

- `docs/entries_apply_probe.md`: the uniform passage (prose §5), replacing the last sentence of `:141-144`.
- No page's doctest breaks (48 run one by one on the prototype; §2.4).
- The two uniform examples call the optimizers in the 2026.5.0 form, kept running by the translation; their packing
  line is P17's (the plan). Measured: their output is identical line by line (timing aside) on the prototype.

---

## 7. The order of the work, the parts, the evidence

### 7.1 Parts

Can the tests be converted first on the unchanged library? **No**: the new call forms do not exist before K4. **The
smallest additive first part makes them exist beside the old ones.** So three parts, on a side branch `k4-wip`, each
reviewed and committed there, squashed at the end:

- **Part A (additive library).** `PackedVectors` complete with its texts; the frontend `LeastSquaresBatch` complete
  with its texts (`pack` and `unpack` among its methods), exported under its final names; the uniform methods **accepting** a `PackedVectors` (and returning one
  for a `PackedVectors` given) beside today's forms; `prepare_batch` **accepting** the frontend batch (to `.data`) beside
  the backend one; the backend batch's `repr` and `_read_kind_and_order`; the new tests of §5.1 items 1, 2, 4, 7 (what
  the additive library already supports). Expected red: the tests that break by the export switch alone (a test that
  imports the batch from `t3toolbox.fitting` and hands it to a backend function that rebuilds it with a packed member,
  `pack_batch`/`dc.replace`), measured by a run and converted in part A (on the full prototype two such nodes show, §5.2 EXPECT: the class identity and the hand-built packed batch; others may hide behind part R's refusals, so part A's own run is the list).
- **Part T (the tests, on part A's library).** Every test, doctest, page and example whose call form changes is
  converted to the new form, which part A's library accepts, so the suite is green before and after each file's
  conversion; reviewed by the values each test computes, node by node, **on the real modes** (F7): K3's
  `r2_witness.py` hashes per-mode objects as given, so a converted node (a tuple before, a `PackedVectors` after)
  would always show "differ"; part T's witness hashes a uniform frame's sample and probe-type outputs unpacked with the
  frame's `shape` (and an index as one `(d,)+W` array, as `r2_witness` does), so a converted node and its base compare.
  The reviewer's `k4/reviewer_tools/k4_witness.py` (its chokepoints) with that normalization, or
  `k4_values_record.py` (105 of 105 arrays bitwise between the caller packing and the engine packing, on today's
  tree); the nodes whose call is refused only in part R compare as unchanged. And by mutants on the identical library. Left to part R: the refusal rows that
  today assert an old form runs, the `LocalModel` residual/jacobian readers (their type changes in R), measured by a run.
- **Part R (the removals).** The refusals (U, I, E rows), adam's warning and texts (D18, prose §6), `_check_sample`, `_as_index`, `_is_packed` deleted, the
  `LocalModel` wrapping, the translation's packing, `_frontend_draw` the hand-over, the texts of prose §4, the page
  passage, the remaining new tests (§5.1 items 3, 5, 6, 8, 9). Ends green.

Each part is built as **step scripts** that take the tree's root and assert each replacement exactly once (`k3/steps/`
and its `_edit.py` are the model; `remake.sh` rebuilds a part from its base commit), proven on a scratch copy and
rerun on the tree. Each part's expected state by node is recorded by a run, never predicted.

### 7.2 The gate and the evidence at the end

The full gate (`run_gate.sh --detach -n 2`): the suite, module doctests, the quickstart, the pages, the examples,
Sphinx with `-W`; **the slow tier serially** (K4 touches the optimizers' path, the plan's §8). Tallies by node and by
subtest label against K3's `k3/partA_after_review_suite_v.log.gz` (`k1/tally.py`); **values node by node** on every test
unchanged by the slice (the witness plugin); the public surface diff (the `__all__`s and the public signatures); the
import graph (no new edge but `fitting → uniform_tucker_tensor_train`'s `PackedVectors` use, already an edge); the
mutants of §5.3; the floor (CI, after the push; `tttt` only to reproduce); Sphinx `-W` with a reading of the built
pages of the two `LeastSquaresBatch` classes (`docs/conf.py` has no `nitpicky`: an unresolved short name renders
silently); the examples printing the lines of the tree before K4; `k1/any_table.py` on the touched signatures.

### 7.3 The `typ.Any`s

K4 writes none. **Removed** with the signatures it rewrites: [list from `k1/any_table.py` at the build: the frontend
`prepare_batch`'s, `LocalModel.jacobian`'s return, `_canonical_weight`'s are untouched]. `typ.Union[LeastSquaresBatch, object]` (`prepare_batch`'s `batch` and return, `LocalModel.batch`) is `object`, a
`typ.Any` in all but name (F12): listed for the audit after K7 (the alternative, a `Protocol` of what a batch must have,
is the audit's question). **Left** in what it touches:
`LocalModel.geometry` (`typ.Any`: a frontend geometry of four types and a wrapper; not a form question), `local_model`'s
`regularizer` and `frame` (unchanged signatures, not rewritten: the scope rule of decision 92).

---

## 8. Decisions (mine; each with its reason)

- **D1. `PackedVectors.pack` reads the widths after `pack_vectors`** (decision 91), from the members it accepted.
- **D2. The frontend compares `N` as well as the mode sizes** (the plan's §4.1), although the engine compares `N` too:
  the frontend's message names the fix in the user's terms; the overlap is two integers.
- **D3. The entries refusal names `t3toolbox.backend.packing.pack_index(index)` by its full path** (the plan's word;
  notes §3c: no free packing function in the frontend); the page shows `np.stack` beside it.
- **D4. Refusals of a backend function called by a frontend method are re-raised in the method's words**:
  `PackedVectors.pack` (from `pack_vectors`) and `LeastSquaresBatch.pack` (from `pack_batch`) replace the leading
  `pack_vectors: ` / `pack_batch: ` with their own name; the exception type and the rest of the words are kept (the
  parameters have the same names). Re-raised `from e`, so the backend frame stays in the traceback (the reviewer's point). A guard: a message that does not start with the expected prefix is re-raised as it
  is (and a test pins that every refusal of the two backend functions has the prefix).
- **D5. `check` on a packed frontend batch unpacks with its mode sizes and runs the backend `check`**, after comparing
  the mode sizes with `shape`: one verdict for a batch and its packed form.
- **D6. `data` is a plain property, rebuilt on each read.**
- **D7. The kind and the order are read by one private function of `backend/fitting.py`**, `_read_kind_and_order(kind,
  order, who)`, the backend constructor's lines moved verbatim with the class name a parameter (the backend's words
  unchanged), so the frontend's say `t3toolbox.fitting.LeastSquaresBatch`.
- **D8. Both batch classes get a structural `repr`** naming their module (the plan's §4.3); the backend's replaces the
  dataclass default (not released).
- **D9. `prepare_batch` takes `who` and `what`**, so E1 to E5 name the entry and the batch; the type is checked before
  the kind and the order (§3.7).
- **D10. `LocalModel.residual`/`jacobian` wrap only for a library batch of kind `'probe'` on a uniform frame**; a user's
  batch type gets the backend's value as it is (the model cannot know its form).
- **D11. One new test file** (`tests/test_packed_frontend.py`), K3's practice.
- **D12. `UT3Tangent.unit(index)` is not a sample** and is untouched.
- **D14. A batch of a user's own type keeps its own `check` called at entry** (today's behaviour and the `Oracle`
  protocol's O-29), on both layers; only its arrays pass unread. The prototype first skipped it and turned one test red
  (§2.2); the design follows the protocol.
- **D15. An old packed sample of another width than `x0.N` is refused** (T1), as 2026.5.0 and today refuse it
  through the engine: the old form is kept, not widened, until P17 removes it (F1).
- **D16. The class's validation follows the uniform T3's precedent** (shapes, read by structure, so jax's abstract
  values pass), not K1's backend batch's (static fields only): F6.
- **D17. The frontend `data_metric` selects the padding to zero with its mode sizes** (F4), so every `PackedVectors`
  the library returns is canonical; `take` returns the batch's own padding, as given, and says so.
- **D18. `adam` on a manifold geometry: allowed, ill-advised and unsupported** (decision 125; the maintainer: "I
  recommend we allow the user to use adam on the manifold if they want to (for whatever reason, perhaps
  experimentation), but warn them that it is ill-advised and un-supported"). Part R: the frontend's `RuntimeWarning`
  (one per call, `stacklevel=3` as today) says so with the reason in the mathematics and no figure that will go stale;
  `adam`'s frontend and backend docstrings, the page and the glossary say it in brief; the test matches "ill-advised and
  unsupported". The backend's `adam` gets a sentence, no warning (it cannot tell the geometry's kind without a
  T3-specific import or a new protocol member). Texts: prose §6. **For P19:** adam on a manifold geometry is
  unsupported; its iterates differ from 2026.5.0's at about 1e-3 after a few steps, as its 2026.5.0 warning allowed.
- **D13. A packed entries batch has no mode sizes**: nothing to compare at entry; the engine checks the index's `d`,
  dtype and range (an index has no edge).

## 9. Open points (each with a recommendation; **M** marks the maintainer's: a public name or behaviour the plan does not settle)

- **O1 (M), ruled yes (decision 117):** `PackedVectors.d` and `N`.
- **O2 (M), ruled yes (decision 117):** `allclose` and `corewise_equal`; `allclose` on different mode sizes raises (the
  reviewer's detail, accepted).
- **O3 (M), ruled (decision 120): option (a)**, "Backend packing function": the refusal I1 names
  `packing.pack_index`, the page shows `np.stack` beside it; the plan's "a uniform fit names no backend module" is about
  fits (§3.3, §3.11). Closed.
- **O4. Whether to accept the plan's measurement guess list as corrected** (§2.1: `test_least_squares_oracle.py` and
  the sweeps do not use the frontend name): informational.
- **O5. The ragged frontend given a `PackedVectors`** says "use `packing.unpack_vectors(packed, mode_sizes)`" (K3's
  words, from the backend). Recommend: `packing._given` names `.unpack()` for an object whose type is named
  `PackedVectors` (a text the backend can write without importing the frontend), so the ragged methods' refusal says
  "got a PackedVectors: its .unpack() is the ragged form". Small; in part R. (Alternative: leave it.) **Extended to the ragged `c` (F9):** `x.probe_corewise_transpose(ww,
c=pv)` raises a raw `TypeError: 'PackedVectors' object is not subscriptable`; the ragged methods taking a probe `c`
(and `T3Tangent.probe_transpose`'s) get the same refusal through the reader of `c`, worded like the sample's.
- **O6. A backend function for a uniform frame's padded width** (decision 91's leftover, "for K4 or K5"): K4 does not
  touch the backend; recommend **K5**, where the backend's packed-only refusals name the packer and its `N`.
- **O7. `check_coordinate_scales` raises a `ValueError` for a wrong container** (`x.unscale_coordinates(pv)` on the
  ragged layer), against the exception rule of decision 85(c). Not K4's function; recommend **K6** (it goes with the
  helpers of `data_preparation`).
- **O8. The parts** (§7.1): three, A (additive), T (tests), R (removals). Recommend as designed (the reviewer
  agrees; its caution taken: part A's texts say what part A's tree does, its accepting a `PackedVectors` beside today's
  forms, and part R's review checks that no mirroring sentence survives).
- **O9 (M), ruled toward adding (decision 120; the maintainer leans to it, the orchestrator recommends it): designed
  as added**, `LeastSquaresBatch.unpack()` on the frontend batch (§3.5; prose §0 B7u, §1, §3; E5 names it). If the
  maintainer changes his mind it comes out as one method, one row (B7u) and E5's words (back to the per-member route).

## 10. The `typ.Any`s on the signatures K4 touches

Planned: none written. The build's `k1/any_table.py --base 2b4965ae` gives the record (§7.3).
