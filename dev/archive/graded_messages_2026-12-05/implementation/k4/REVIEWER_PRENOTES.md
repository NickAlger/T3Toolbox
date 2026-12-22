# K4 reviewer's prenotes: my own first look, before the design note

Reviewer (Claude), 2026-12-02, 07:20 to 08:30 CT, on `graded-messages` at `2b4965ae` (the library is `13439805`'s, K3;
the tree clean but for the maintainer's untracked files). Written before the implementer's `K4_DESIGN_NOTE.md`
exists, so that the review is not anchored on it. The implementer's working files appeared in `k4/` while I worked
(`k4_sites.py`, `prose_edits.md`, `proto_*`, `released_rows*`); I did not open them. Every `file:line` is at
`2b4965ae`. Nothing in the repository changed but this file and `k4/reviewer_tools/`.

**Read.** `K_BRIEF.md`, `BRIEF.md`; `CLAUDE.md`; `PACKING_PLAN.md` whole, closely §1, §3, §4, §5, §7 K4 and K5, §8,
§11 to §14; `PACKING_PLAN_NOTES.md` §4, §7 to §9; `K_ORCHESTRATOR_HANDOFF.md` §0; `LOG.md` from "The packing sub-arc
starts"; `K_ARC_DECISIONS.md` whole; `K_REVIEWER_CARRYOVER.md` (the K2 and K3 sections twice); `K3_partA_HANDOVER.md`
§1, §4 to §7 and its after-review section; `k3/REVIEWER_PRENOTES.md` (the form); `k3/reviewer_tools/r2_witness.py`
(whose skeleton my witness reuses); `docs/conf.py` (autoapi, the module-context post-transform). The design pages the
brief lists I know from `CLAUDE.md`'s summaries and read only where K4 touches them (the explicit-equality mixin,
`common.py:539`; the pytree composition of the uniform masks).

**Traced** (down to the engine):
- `TuckerTensorTrain.probe` (`tucker_tensor_train.py:3704`) -> `packing.check_vectors` -> `probing.t3_probe`
  (`probing.py:53`, `_require_layout`) -> `sampling_variables` (`:1888`: `_closure_facts`, the ragged entry rule
  `_require_ragged_engine_sample` `:1860`, `_read_setting`, `_check_stacks`, the casts, the masks, `_run`).
  `__add__` (`:1952`) for the style; `_as_index` (`:64`), `_sample_shape` (`:72`).
- The uniform frontend: `UniformTuckerTensorTrain.probe`, `apply`, `entries`, the nine corewise tangents, transposes
  and Hessians, `unscale_coordinates` (`uniform_tucker_tensor_train.py:269-669`), each through `_check_sample`
  (`:52`) or `t3._as_index`, into `ut3_sampling` (`ut3_probe` `:68`: `is_packed`, the engine, the mirror's
  `unpack_vectors`; `ut3_probe_corewise_transpose` `:194`: `pack_if_ragged(c)`), then the engine's uniform path
  (`sampling_variables.py:2104-2135`: the entries index's `d`, `_uniform_index` `:1614`, `pack_if_ragged` of the
  sample, of a probe `y` and full weight, the masks `:2160-2170`). `UT3Tangent.probe` ... `entries_transpose`
  (`uniform_manifold.py:551-714`) into `utv_sampling` (`utv_apply` `:56`).
- Fitting: `fitting.local_model` (`fitting.py:650`) -> `prepare_batch` (`:592`, `_is_packed` `:585`, the backend
  `check`, `ufit.pack_batch` `:64`) -> `bopt.local_model`; `LocalModel.batch`, `residual`, `jacobian` (`:416-465`);
  `optimizers._setup` (`:104`), `_frontend_draw` (`:132`), `_old_fit` / `_old_draw` / `_translate` (`:193-298`),
  `newton_cg`'s validation batch (`:874-877`); `backend/fitting.LeastSquaresBatch` (`:71-368`: its constructor's
  static checks, `check`, `_w_axes`, `_W`, `take`, the pytree); `LeastSquaresOracle.query` (`:617`) and
  `_y_metric_y_terms` (`:393`); `packing.pack_vectors`, `unpack_vectors`, `pack_index`, `_form`, `_given`.
- 2026.5.0 (`git archive v2026.5.0 t3toolbox`): its `UniformTuckerTensorTrain` sampling methods, `UT3Tangent`'s, the
  old `ut3_sampling` (`pack_if_ragged` and the mirror, as today), the optimizers' uniform path.

---

## 1. My measurement of what K4 touches (by scan; `reviewer_tools/k4_scan.py`, record `records_2b4965ae/scan_head.txt`)

`python3 k4_scan.py ROOT [--detail]`: an `ast` scan of `t3toolbox/`, `tests/`, `examples/`, the doctest code of every
string literal and the `>>>` lines of `docs/`; 7 s. Plus a witness (`k4_witness.py`, §3) run on the module doctests and
the pages; the test suite's count needs a suite run (§3, R0).

**A. The names K4 removes or reduces, with every caller.**
- `_is_packed`: 1 caller, `prepare_batch` (`fitting.py:606`).
- `_check_sample` (`uniform_tucker_tensor_train.py:52`): 18 callers, all in the uniform frontend: 12 in
  `UniformTuckerTensorTrain` (`:426` to `:666`), 6 in `UT3Tangent` (`uniform_manifold.py:581` to `:712`).
- `_as_index` (`tucker_tensor_train.py:64`): 6 callers, the uniform frontend's six entries methods (ragged callers: 0
  since K3). No test references it.
- `prepare_batch`: 4 library callers (`local_model` `:702`; `_setup` `:109`; `_frontend_draw.checked` `:143`;
  `newton_cg`'s validation batch `:877`), 2 test references (`test_optimizers_frontend.py`).
- `_frontend_draw`: 2 callers (`mc_sgd` `:381`, `adam` `:409`).
- `unscale_coordinates`: the two methods, 9 test references (`test_data_preparation` 6, `test_dispatch` 3).
- `pack_if_ragged` 13 library callers, `is_packed` 6 (K5's, except `_check_sample`'s one use, `:65`); `pack_batch`
  5 library and 32 test references; `_old_fit` 3 library, 8 test.
- **Form readers in the frontend modules (section B):** `_check_sample`'s `is_packed` (`:65`), the six `_as_index`
  calls, `_is_packed`'s `isinstance(batch.sample, (tuple, list))` (`fitting.py:589`), `_old_fit`'s two
  `isinstance(data, (tuple, list))` + `unpack_vectors` (`optimizers.py:223-224`, `:246-247`), `_sample_shape`
  (`tucker_tensor_train.py:78`, the ragged frontend). Nothing else in the frontend reads a per-mode object's form.

**B. What reaches an automatic conversion today** (the witness: `auto-pack` is `pack_if_ragged` given a sequence; its
tier is the library function the user code called, FRONT for `t3toolbox/<frontend>.py`, BACK for `backend/`):
- **Module doctests: 13 reach one, as the plan measured; 9 through the frontend (K4's), 4 through the backend
  (K5's).** K4's: `LocalModel` (the uniform example, `fitting.py:386-396`), `optimizers.newton_cg`,
  `UniformTuckerTensorTrain.probe`, `.apply`, `.apply_corewise_transpose`, `.unscale_coordinates`,
  `UT3Tangent.probe`, `.apply`, `.probe_transpose`. K5's: `ut3_unscale_coordinates`, `pack_batch`, `pack_sample`,
  `ut3_probe_corewise_hessian`. **Two more K4 doctests break without a conversion the witness counts as one:**
  `UniformTuckerTensorTrain.entries` and `UT3Tangent.entries` give a tuple index, `(3, 5, 7)` (the `_as_index`
  route). So **K4 owns 11 module doctests**, K5 4.
- **Pages: `docs/sharing.md` alone** (a ragged batch packed by `prepare_batch` for a uniform point), as the plan says.
  The other 47 pages reach no conversion. 319 docstrings and 48 pages ran, none failing under the wrappers.
- **Tests: not measured yet** (the witness needs a suite run; command in §3, R0). The static proxy, section D of the
  scan: 44 uniform-frontend sampling calls in tests on receivers named `u*` or on `UT3Tangent`'s static transposes
  (a hint list; the helpers' calls are not in it).

**C. Makers and takers of the batch, and the plan's three measurements.**
- Constructions by the name's tier (the import the file uses): **tests 93 backend-name, 34 frontend-name**; examples 6
  frontend-name; module doctests 42 (`backend/fitting` 20, `optimizers` 9, `fitting` 4, `backend/optimizers` 4, ...);
  pages `fitting_and_optimization.md` 3, `numerical_contracts.md` 1.
- **(1) A frontend-name batch with backend calls in one function: 3** (`test_aligned_padded_frame_frontend.py:139`
  with `bopt.newton_cg` and `pack_batch`; `test_optimizers_frontend.py:514` with `bopt.newton_cg`; `:1225` with
  `pack_batch`). **The plan's list is wrong for today's tree:** `tests/test_least_squares_oracle.py` and `tests/_fits.py`
  import the *backend's* name (`test_least_squares_oracle.py` 21 constructions, `_fits.py:41`), and
  `tests/oracle_sweeps/*` construct none (they call `_fits`' helpers). So the duck-typing case is small.
- **(2) A backend-name batch reaching a frontend entry is the large one, and it is mostly in one helper:**
  `tests/_fits.py:239`, `old_model(...)` -> `fitting.local_model(geometry, oracle, shared.batch, x)` with the backend
  class (used by `test_curvature`, `test_uniform_curvature`, `test_optimizers`, `test_padded_start`,
  `test_zero_reference`, `sweep_models`, ... : 11 files import `_fits`). Also, by the scan: `test_ragged_sequences.py:660`,
  `:698` (`newton_cg`), `test_curvature.py:1906` (through a problem object), `test_jax_absent.py:83`
  (`fitting.local_model` with `bfit.LeastSquaresBatch`), and `test_dispatch.py`'s helper (`:59`) fed from both. The
  flow through helpers is the witness's `front-batch tier=back` class.
- **(3) Sphinx.** Roles naming the class: 13 qualified to the backend class
  (`~t3toolbox.backend.fitting.LeastSquaresBatch[.check]`, in `jets`, `backend/optimizers`, `packing`,
  `uniform_fitting`), 5 bare in their own module (`fitting.py:8`; `backend/fitting.py:4`, `:527`, `:539`, `:543`), and
  **one that resolves to nothing today and will resolve after K4**: `optimizers.py:9`, `~t3toolbox.fitting.LeastSquaresBatch` (autoapi
  documents no re-export; `nitpicky` is off, so today it renders silently as text). No refspecific (`.LeastSquaresBatch`)
  role exists. **Annotations:** only `_old_fit`'s return (private, not rendered) and `pack_batch`'s
  `'bfit.LeastSquaresBatch'` (an alias autoapi cannot resolve: silent today). **The trap is in what K4 writes:** a
  public signature outside `t3toolbox/fitting.py` annotated with the bare name `LeastSquaresBatch` becomes a fuzzy
  (refspecific) reference on its per-object page; `docs/conf.py`'s post-transform gives it the page's module
  (`t3toolbox.optimizers`), which has no such class, so Sphinx falls back to the fuzzy search, finds two classes and
  warns ("more than one target found"), which `-W` makes an error. Write `fitting.LeastSquaresBatch` or the qualified
  string there.

---

## 2. What the plan's K4 gets wrong or leaves open, for today's tree

### 2.1 `PackedVectors` as an object (prototype: `records_2b4965ae/proto_pv_jax_behaviour.py`, its run `.txt`)

A prototype of the plan's class (array a leaf, `mode_sizes` the aux, validation in `__post_init__`), only to see
what jax does with it:
- **The cache key is right.** A second object of the same sizes: no new trace. Other mode sizes with the same array
  shape: a new trace. The frontend's comparison (two static tuples) runs at trace time. A jitted method returns a
  `PackedVectors`; `jax.grad` through one returns a `PackedVectors` whose padding gradient is zero (the engine masks
  the sample). `device_put` works. `==` raises and the object is unhashable (the mixin), which costs nothing: the key
  is the aux tuple, never the object.
- **Validation that reads the leaf breaks jax's rebuilds with non-arrays:** `jax.tree_util.tree_map(lambda a: None,
  pv)` and `tree_unflatten(treedef, [object()])` raise `AttributeError: 'NoneType' object has no attribute 'ndim'`.
  K1 met exactly this for the backend batch and ruled its constructor checks "on the static fields only, so they are
  safe when jax rebuilds the object" (plan §2.4). The uniform T3 validates its leaves (precedent the other way). **The
  design must choose, and the frontend batch's "packed members agreeing in N" reads leaves too.** My lean: validate a
  leaf only when it has a shape (an array or a tracer), as K1 did for the batch.
- **`vmap` over the mode axis passes the validation by coincidence when `W == d`** (the mapped tracer has shape
  `W + (N,)`, and `W[0] == len(mode_sizes)`): the plan's "not supported" is guarded only by that check. Minor; worth
  a sentence.
- `np.asarray(pv)` is a 0-d object array and `np.shape(pv)` is `()`: a `PackedVectors` that leaks into the backend is
  read as a shapeless scalar. So the backend's refusals must read the form first (K2's `_form` returns nothing for it;
  check that the message then names `.array` or `.unpack()`, not "got a PackedVectors" alone).
- **Equality.** The mixin's own text says the user chooses `allclose` or `corewise_equal`; the plan gives the class
  neither (the backend batch has neither either, "compare the fields you mean"). The design should say which.
- **What its padding may hold, in K4.** The plan's "liberal in" lands in K5. Between K4 and K5 the engine masks the
  sample and `c` by a product, so `inf` or `nan` in the padding reaches the real values (measured, §2.3). The class's
  docstring, written in K4, must promise only what K4's tree keeps (finite junk), or the design states that the
  promise is K5's and the text is written there.
- **Widths of 0, `d = 1`, `N` above every width, jet axes:** the plan's validation (`0 <= Ni <= N`, `ndim >= 2`,
  `shape[0] == len(mode_sizes)`) covers them; the jet axes are not recorded (no `len_P`), which is right: the method
  takes `order` and the unpacked jets keep zero coefficients ("up to zero coefficients", §1.1). A width of 0 passes the
  class and is then compared with the point's shape (a point with a mode of size 0: not tried).
- **Of the type of `z`: `PackedVectors` exactly where there is an edge** (a probe `y`, full weight, `r`, `Jp`, `c`, the
  scales), bare arrays where there is none (apply and entries data, the entries index, the block weight). I agree with
  the plan: the widths exist only on an edge, so only an edge needs them carried.

### 2.2 What a 2026.5.0 user meets on the uniform layer (`k4_released_rows.py`; records `released_v265.txt`, `released_head.txt`)

73 rows each, every released entry point given each form, values checked against a dense einsum, a dense difference
quotient (corewise transposes) or the adjoint identity (tangent transposes); the old-form fits against the ragged
call's losses. **Today's tree and 2026.5.0 agree on all 73 rows but two** (the old-form entries index as a tuple or
nested list: refused by 2026.5.0, accepted since K3). **Both have the same 8 silent wrong answers:** a packed array
whose widths are another shape's at the same `N` (`(6, 5, 4)` against `(4, 5, 6)`, `N = 6`) is accepted by `probe`,
`apply`, the two corewise transposes and the three tangent maps, and gives the probe of truncated or zero-extended
vectors. This is the case G1 exists for, released in 2026.5.0 and on the branch; K4 closes it by refusing bare arrays.

The table I hold the design to (R = refused, naming the fix; A = accepted, same numbers; today/2026.5.0 in brackets):

| entry point | tuple / list sample | bare packed array | packed, other widths | `PackedVectors` | entries tuple / list / `(True,0,1)` | entries `(d,)+W` array |
|---|---|---|---|---|---|---|
| `UT3.probe`, `apply`, the six corewise maps of probe and apply | R `TypeError` [A] | R `TypeError` [A] | R [**silent**] | A, checked | R `TypeError` [A; bool read as 1] | A [A] |
| `UT3Tangent.probe`, `apply`, `probe_transpose`, `apply_transpose` | R [A] | R [A] | R [**silent**] | A, checked | R [A] | A [A] |
| `UT3.unscale_coordinates` (not in 2026.5.0) | R `TypeError` [A] | R [R, a `ValueError` today] | R | A | | |
| old `newton_cg` etc., uniform `x0`, probe/apply | **A** [A] | **A** [A] | (not checkable) | n/a | **A** [A since K3; R in 2026.5.0] | **A** [A] |
| old form, packed `y` / `val_data`, packed `val_sample` | **A** [A] | | | | | |

A probe-type output: a `PackedVectors` always (today: a tuple for a ragged sample, an array for a packed one; the
mirror goes from the frontend in K4). **The bolded rows are the risk:** the old call form's packed sample (and packed
`val_sample`, packed `(ww, pp)`) ran in 2026.5.0 and runs today because `_old_fit` hands it to a batch that
`prepare_batch` passes through unchecked. After K4 the frontend batch refuses a bare-array sample, so the translation
must unpack an old packed sample with `x0.shape` (as it already unpacks old packed data, `optimizers.py:223-224`,
`:246-247`) before `affine_jet` and `batch.pack(N=x0.N)`. **The plan's §4.4 K4 row does not say so**, and decision 73
recorded that the 19 pins of the old form never use packed data, which is how the last regression of this kind went
unseen. K4 should add pins with the released numbers (my tool records them on `v2026.5.0`: rows "old newton_cg ...").

**No other silent reinterpretation found on today's tree** at the released entry points: a `(d, N)` array on a
point of equal mode sizes is the packed form and is read so; a ragged sample whose members share one size is read as
ragged; `packedN+2` is refused by the engine (`d` and `N` checked); the bool beside integers is read as 1 (known, decision
106; closed by construction in K4 only if the fix the refusal names is `pack_index`, which refuses the bool; a user's own
`np.array((True, 0, 1))` still reads it as 1).

### 2.3 The seam with K5

After K4 the frontend hands the twins `.array`; the twins still accept either form until K5. What crosses:
- **The methods into `ut3_*` / `utv_*`:** a packed array in gives a packed array out (the mirror), which the frontend
  wraps with its own `shape`. Holds now and after K5. **K4's tests must not use the twins on a ragged sample as an
  oracle** (K5 refuses it): the oracles are the ragged layer on `pv.unpack()` and a dense reference, the twin on `.array`
  only as a "thin wrapper" check.
- **`prepare_batch` -> the backend:** the packed backend batch (`.data`); `pack_batch` is reached only through the
  frontend batch's `pack()` on ragged members. Holds after K5 (`pack_batch` stays).
- **The oracle's own sums** (`_y_metric_y_terms`) still call `pack_if_ragged` (`backend/fitting.py:458-459`): given
  packed members after K4, it is the identity. K5's.
- **`ut3_unscale_coordinates`** gets packed scales from K4 on; it does not mask its output until K5. **Measured:** with
  `inf` in the scales' padding the Tucker supercore's padding becomes `nan`, and a later `.norm()` fails in the SVD
  (`LinAlgError`). With the frontend inviting user-computed packed arrays (`dataclasses.replace(s, array=1 / s.array)`
  puts `inf` there), K4's text must not promise junk-robustness for the scales.
- **The custom-loss walk of the plan's §4.1, with a relative misfit** (`c = (z - y) / y**2`, padding `0/0 = nan`), gives
  a non-finite gradient on today's backend (measured with bare arrays, `ux.probe_corewise_transpose(P, c)`), since the
  held `c` is masked by a product. So between K4 and K5 the plan's own example is wrong for the commonest custom loss.
  K4's example and test of the walk must use a loss with finite padding, or wait for K5's masking; the design should
  say which.
- **What K4 would do that K5 undoes:** nothing, if K4 touches no twin; but any K4 test that hands a twin a ragged
  sample, and any K4 text that calls the twins "mirroring", is rewritten in K5. **`k4_frontend_check.py`** shows the
  window: with finite junk (1e3) in every data padding and in the cores' padding, all 20 methods equal the ragged layer
  and the dense reference today (bare arrays); with `inf` or `nan`, 14 of 20 give `nan` (K5's).

### 2.4 Two classes of one name

- **What breaks when the frontend name becomes its own class:** (1) the 3 functions above that hand a frontend-name
  batch to the backend: on the ragged layer they keep working by duck typing only if the frontend class keeps the
  backend's field names and methods (`take` returning a frontend batch into `flat_draw` and the oracle); on the packed
  layer `batch.sample` is a `PackedVectors`, which the engine reads as a shapeless scalar (`np.shape` gives `()`). They need `.data`. (2) Every
  backend-name batch at a frontend entry is refused, **on the ragged layer too** (the plan: type discipline there).
  The harness `old_model` (`_fits.py:239`) carries most of it; converting it there is one line, and the design should
  say whether `old_model` converts with `.data`'s inverse (the frontend class built from the backend's fields) or by
  constructing the frontend class. (3) `t3toolbox.LeastSquaresBatch` (`__init__.py:43`, re-exported from `fitting`)
  becomes the frontend class; a test pins the identity (`test_optimizers_frontend.py:503`).
- **`dc.replace` on the frontend class** re-runs its validation: a test that does `dc.replace(batch, sample=packed_array)`
  (several build packed batches by hand today) is refused, as it should be.
- **`repr`:** the backend class's dataclass `repr` says `LeastSquaresBatch(kind=...)` with no module; the plan wants
  both to name their module, so K4 edits the backend class too (in scope by the plan; say so in the design).
- **Sphinx:** §1 C (3).

### 2.5 The checks: where each happens

| object | frontend user (uniform) | frontend user (ragged) | backend user |
|---|---|---|---|
| sample of probe / apply | container (`TypeError`); `mode_sizes == x.shape`, `N == x.N` (`ValueError`); then the engine: `d`, `N`, `W`, `K`, `C`, the jets' count | `check_vectors` (form, `d`, each `N_i`, the jets, `W`) | the engine on packed (`d`, `N`, stacks); widths: the user's, with `check_vectors` before packing |
| `c` of probe | as the sample, against the same point | the engine (the held `Jp` / `r` shape) | the engine |
| entries index | container (array, not tuple / list / `PackedVectors`); then the engine: `d` rows, integer not bool (dtype only, under jit too), range (numpy only) | `check_index` | engine |
| batch | construction: kind, order, one form, members' sizes and `N` agree; at the entry: sizes and `N` against the point; then the engine and the oracle's sums | `check(shape, stack_shape)` on `.data` at the entry | `check` (ragged) / engine |

- **Doubled:** the frontend's `N` comparison and the engine's (`sampling_variables.py:2104-2116` reads `N` too). A
  deliberate double, for a message that names `PackedVectors.pack(..., N=x.N)`; fine if the design says so.
- **Missing, in the plan as written:** (a) **the structural check of a packed batch before any work.** Today a ragged
  batch for a uniform point is `check`ed at the entry (`prepare_batch` `:607`), so a `y` of the wrong `W` raises before
  `_setup`'s minimal reduction and geometry. After K4 the uniform path checks only sizes and `N` at the entry, and `y`'s
  shape first at the engine's first query. Not silent, but "structural, before any work" (`_setup`'s docstring, the
  test `test_a_bad_batch_raises_before_any_work`) no longer holds on the uniform layer. **Cheap fix:** the frontend
  batch's `check(shape, stack_shape)` on a packed batch compares the sizes and `N` and then runs the backend `check` on
  its unpacked views (`unpack_vectors` gives views on numpy). (b) **A drawn batch's sizes and `N`** (`_frontend_draw`):
  the plan compares the kind and the order per draw; a draw returning data of other widths is G1's case again; two more
  tuples per draw. (c) **The frontend `data_metric(r)`** on a `PackedVectors` with junk in its padding returns junk
  padding (`probe_data_metric`'s precondition is zero padding in), against the plan's "every `PackedVectors` the
  library returns is canonical"; the frontend holds the widths and can select.
- **The entries index and a bool beside integers (decisions 106, 112):** on the uniform frontend a tuple, a list and
  `(True, 0, 1)` are refused by their container; a bool array by the engine's dtype check. The fix the message names
  decides whether the bool case is closed: `pack_index` refuses a bool member; `np.stack` / `np.array` do not.
  **But `pack_index` is a backend function, and the plan's K4 tests include "a uniform fit that names no backend
  module".** The frontend needs a name for it (a re-export, or `np.stack` with the bool left to the user): a public name
  the plan does not have, so for the orchestrator.

### 2.6 The tests that change, and whether a part T is possible

**Today's library accepts none of K4's call forms** (no `PackedVectors`, no frontend batch, no `pack()`), so K3's
part T (tests converted alone on the unchanged library) is not possible as such. **The smallest additive first part**
that makes it possible: `PackedVectors` and the frontend batch class added, the uniform methods and the frontend
entries **accepting the new forms beside the old** (a `PackedVectors` unwrapped and checked; a packed frontend batch
handed over; the old forms still converted; the backend's batch still accepted at the entries; `t3toolbox.fitting.
LeastSquaresBatch` already the new class, which accepts everything the old one did on the ragged layer). Then the tests
are converted on that tree and compared node by node on values with today's run (the K3 witness `r2_witness.py` hashes
the engine's inputs and outputs per node; my `k4_values_record.py` already shows the caller-packed form bitwise equal to
today's on 105 arrays, §3), and the mutants compared on the identical library. Then the refusals, the removal of the
mirror from the frontend, of `_is_packed`, `_check_sample`, `_as_index`, and the translation's packing. The tests that
break in the last step are then exactly the refusal tests, which is what part T's evidence wants.

---

## 3. My tools (`k4/reviewer_tools/`), each run on today's tree in the mode that works there

Run with `PYTHONPATH=<tree> /home/nick/miniconda3/envs/t3toolbox/bin/python -B <tool>`; records in
`reviewer_tools/records_2b4965ae/`.

| tool | what it shows | on `2b4965ae` |
|---|---|---|
| `k4_scan.py ROOT [--detail]` | §1: the names K4 removes and their callers; the frontend's form readers; the batch's makers and takers by tier, MIX-A / MIX-B; Sphinx roles and annotations | `scan_head.txt` |
| `k4_witness.py` (pytest plugin `-p k4_witness`, `K4W=<prefix>`; `doctest PREFIX mod... page...`; `summarize PREFIX [--nodes]`) | per node: `pack_if_ragged` given a sequence, by the entry's tier (K4's vs K5's); the mirror's unpacking; the forms handed to every uniform method; `prepare_batch` packing; the batch's tier (read off the line that made it) at frontend and backend entries | module doctests 13 (9 FRONT, 4 BACK) + 2 entries; pages: `sharing.md` (`witness_*.txt`). **The suite run is still owed (R0)** |
| `k4_released_rows.py LABEL [--json]` | §2.2's 73 rows, any tree, by keyword (both argument orders) | `released_v265.txt`, `released_head.txt`: 71 equal, 8 silent in both |
| `k4_refusals.py [-v]` | 219 rows: every refusal I expect, type and words, the acceptances beside them; the old call form accepted | today: 33 pass, 67 fail (not built), 119 N/A (need the class) |
| `k4_frontend_check.py --mode today\|k4 --junk finite\|inf\|nan` | the 20 uniform methods plus `unscale_coordinates` against the ragged layer on unpacked operands and against dense, junk in every data padding and finite junk in the cores'; output padding zero | finite: 20/20 (unscale refuses packed today); inf, nan: 14 fail (K5's window) |
| `k4_jit_cache.py --mode today\|k4` | traces counted: same sizes no recompile; other sizes recompile; wrong size refused under jit; jitted output a `PackedVectors`; the frontend batch and a jitted local model one key; grad's padding | today: the counter validated (bare arrays, 1 trace) |
| `k4_values_record.py record OUT --form today\|bare\|k4`, `diff A B` | 105 arrays K4 claims not to change: the 20 methods (jets, `C`), local models of four kinds (f, g, H, exact H, `r`, `Jp`), four optimizers new form, the old form (packed and ragged), a ragged fit | **`today` vs `bare` (the caller packs, today's tree): 105 BITWISE.** Recorded: `values_2b4965ae_today.npz` |

**R0, owed when the machine is mine:** the suite on `2b4965ae` with the witness, at `-n 2` (about 35 min):
`K4W=<scratch>/wit/R0 PYTHONPATH=$PWD:$PWD/dev/graded_messages/implementation/k4/reviewer_tools python -B -m pytest
tests/ -n 2 -p k4_witness -p no:cacheprovider -q`, then `summarize --nodes`. It gives the tests that reach K4's
conversions (to compare with the note's count and the plan's "135"), the backend-name batches at frontend entries
through the helpers, and the frontend-name batches at backend entries. A separate run from the implementer's `-v`
baseline (the wrappers could disturb an identity pin).

---

## 4. Risks, ranked

1. **The translation loses a released call form**: the old form's packed sample, packed `val_sample` and packed
   `(ww, pp)` on a uniform start ran in 2026.5.0 and run today; after K4 the frontend batch refuses a bare-array sample
   unless `_old_fit` unpacks it first. No pin covers packed inputs (decision 73). Pins with the released numbers.
2. **The blast radius of refusing the backend's batch at frontend entries on both layers**, concentrated in
   `tests/_fits.py:239` and spread through 11 harness users, `test_jax_absent`, `test_dispatch`, `test_ragged_sequences`,
   `test_curvature`. A conversion by import line instead of by flow would turn the backend tests of the batch
   (`test_least_squares_oracle`, `test_oracle_data_space`: backend entries, backend name, correct today) into
   frontend tests.
3. **The K4/K5 junk window**: the frontend starts inviting user-computed packed arrays while the backend still masks by
   a product; `inf` / `nan` padding gives `nan` (14 of 20 methods; the custom-loss walk with a relative misfit;
   `unscale_coordinates` corrupting the core's padding). K4's texts must promise only finite junk, or the promise moves
   to K5.
4. **Checks moved later on the uniform path** (§2.5 (a)): structural errors of a packed batch surface after the setup
   work, and the uniform half of "raises before any work" is lost unless the frontend batch's `check` covers packed.
5. **Validation reading leaves under jax rebuilds** (§2.1): `tree_map` to `None`, sentinel unflattens. K1 chose
   static-only checks for the batch for this reason; the frontend classes should match one precedent, stated.
6. **G1 holes left by the plan's text:** drawn batches (sizes and `N` unchecked per draw); `data_metric`'s padding;
   the frontend batch with no `unpack()` (a packed batch handed to a ragged point has no named way back).
7. **Sphinx under `-W`** with a bare `LeastSquaresBatch` annotation outside `fitting.py`; the newly resolving
   `optimizers.py:9` role.
8. **The entries refusal's named fix** (`pack_index`, a backend function) against "a uniform fit names no backend
   module", and the bool-beside-integers case that only `pack_index` closes.
9. Doctests: 11 module doctests and `docs/sharing.md` change in K4; the 4 backend ones are K5's and must stay green
   (they go through `pack_if_ragged`, untouched).

## 5. Questions I want the design note to answer

1. `PackedVectors`: its validation on a non-array leaf (jax rebuilds); `allclose` / `corewise_equal` or neither; what
   its docstring promises about the padding in K4; does it define anything numpy might read (`shape`, `__array__`,
   `__len__`, `__iter__`)? (It should not.)
2. The exact refusal table, exception type and words, row by row (compare with `k4_refusals.py`): the uniform frontend
   given a tuple, a list, a bare array, wrong widths, wrong `N`, wrong `d`; `c` likewise; an apply `c` given as a
   `PackedVectors`; the entries index given a tuple, a list, a `PackedVectors`; the ragged frontend given a
   `PackedVectors` (does the message name `.unpack()`?); the batch's construction rows; the frontend entries given the
   backend's batch, a ragged batch for a uniform point, a packed batch for a ragged point, other sizes, other `N`.
3. How `_old_fit` handles an old packed sample, `val_sample` and `(ww, pp)`, and `_old_draw`'s batches; the pins added.
4. Where a packed batch's structural check happens before any work (§2.5 (a)); whether a drawn batch's sizes and `N`
   are compared.
5. The frontend batch's methods: `pack`, `take`, `data_metric` (padding of its output), `check` on a packed batch,
   `n_measurements`, `.data` (cached or rebuilt), `unpack` (absent from the plan); its pytree (children
   `PackedVectors`; aux kind and order); its `repr`; and the backend class's `repr` edit.
6. `LocalModel.batch`, `.residual`, `.jacobian` on a uniform probe model: built from the frame's shape; under jit.
7. The entries refusal's named fix (a frontend name for `pack_index`?), and "a uniform fit that names no backend module".
8. The parts, with what each tree accepts (§2.6), and the evidence: values node by node against R0, mutants on the
   identical library, the released rows (my table) on the built tree, the slow tier (the plan's §8: K4 touches the
   optimizers' path).
9. The `typ.Any`s on the signatures K4 writes (the frontend batch's members are exact: `PackedVectors`, a sequence, an
   array; `prepare_batch`'s and the optimizers' `batch` are unannotated today).
10. Sphinx: the annotations K4 writes outside `fitting.py`, and the `optimizers.py:9` role.

## 6. What I ran, and the state

Quick scripts and my tools only (no suite run): the scan; the witness on 319 module docstrings and 48 pages (about
1.5 min); single test file `tests/test_frontend_sampling.py` once with the witness (12 passed) to validate it; the
released rows on today's tree and on `v2026.5.0` (`git archive` in scratch); the refusal table; the frontend check at
three junk levels; the jit counter; the values record three times (`today` twice, bitwise; `bare`). Scratch:
`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k4_reviewer/` (`v265/`,
`out/`, `wit/`, `scripts/`). Nothing is left running.
