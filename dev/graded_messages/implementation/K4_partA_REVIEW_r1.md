NOT YET

# K4 part A: build review, round 1

Third reviewer of K4 (Claude), 2026-12-03. The build is the uncommitted working tree on `k4-wip` (base `HEAD`, library
and tests = K3's `13439805`). My plan: `k4/REVIEWER3_PLAN.md`. Scratch: `scratchpad/k4_reviewer3/` (`base/` = `git
archive HEAD`; `remade/` = the steps on `git archive HEAD`; `narrow/` = the build with the narrow rebuild rule of §3;
`out/` = every record below).

## 0. The build is the scripts

`git archive HEAD` + `k4/steps/step{A1,A2,A3,A3_tests,A4}.py` gives `t3toolbox/`, `tests/`, `docs/`, `examples/`
identical to the working tree (`diff -r`; only `docs/make.bat`'s line ends differ, CRLF in the checkout, as in K3). So
every check below reads one tree.

## 1. Findings

No blocking finding. Two should-fix findings, both small (1: the rebuild rule, for the orchestrator's ruling; 2: one
missing test row); minors 3 to 6 and 8. Everything that part A promises not to move did not move (§2).

**1. (should fix; the rule is for the orchestrator's ruling) `_rebuilt`'s broad rule hands a malformed object back to
the user.** Place: `t3toolbox/uniform_tucker_tensor_train.py`, `_rebuilt` (`:382-397`), called by both unflattens
(`:1865`; `fitting.py:1120`). Evidence (§3, both environments): `jax.tree_util.tree_map(lambda a: a.shape, pv)`
returns a `PackedVectors` whose `array` is the tuple `(3, 3, 6)`; a `tree_map` returning a list or a string likewise
(and a string on the packed batch); on the batch, a shape or a list surfaces as a raw `AttributeError` inside the
constructor. That is a structural problem that does not error, which the house rule forbids; the narrow rule refuses
every one of them with P1's words, and runs every placeholder path of both jax generations (the 24 new tests pass on
both environments with it). Resolve: the narrow rule (`type(leaf) is object`, plus jax 0.10's named `PytreeLeaf`, so
that jax keeps its own message on a bad `in_axes`); the docstring's sentence "a number, `None`" adjusted; one row per
class in `test_vmap_reads_the_structure_and_a_real_rebuild_is_checked`: `tree_map(lambda a: a.shape, ...)` refused
(today no test tells the two rules apart). My recommendation, with the measurements, is §3.

**2. (should fix) No test pins that a packed batch is checked at entry, before any work (F5, D5).** Place:
`fitting.py:990-991` (`if check: batch.check(...)` on a packed frontend batch in `prepare_batch`). Evidence: the
mutant that deletes those two lines **survives** `tests/test_packed_frontend.py` and also `test_optimizers_frontend.py`
and `test_fitting.py` (134 passed, 616 subtests; scratch run). The engine still refuses the bad batch later, so the
mutant changes only where and in whose words the error comes, which is exactly what F5 (decision 118 (d)) is about:
"structural, before any work" on the uniform layer as on the ragged. The handover's "check skipping the unpacked check"
mutant is the batch's own `check` method (my `B-CHECK-PACKED-SKIPPED`, killed), not this call. My own row (`r3_partA.py`
section E: a packed batch whose `y` has another `W`, at `local_model`, raised by the batch's `check` and not by
`sampling_variables`) passes on the build and catches the mutant. Resolve: one row in `test_where_it_enters_packed`:
such a batch at `local_model` (and `newton_cg`) raises the backend `check`'s `ValueError` words
(`LeastSquaresBatch.check: ...`), not the engine's.

**3. (minor) `_rebuilt`'s home.** It lives in `uniform_tucker_tensor_train.py`; `fitting.py` reaches it as
`ut3._rebuilt`. The later repair of the old classes (decision 129) cannot share it from there: `tucker_tensor_train.py`
and `manifold.py` are ragged modules and must not import a uniform one. Resolve: move it to `backend/common.py`
(beside `ExplicitEquality`, `ValueHashedFields`); it depends on nothing of the frontend.

**4. (minor, form) Signature columns.** `prepare_batch` (`fitting.py:955-962`): comments at columns 45, 70 and 81 in one
group (`r3_scope.py`'s alignment check; `signature_style.md`: groups of similar types, each aligned). In
`_require_packed` / `_accept_packed` (N-3's fix) the `value` line's comment starts one column right of its own
continuation `#` (76 against 75). Resolve: split `prepare_batch`'s long-typed lines into their own group(s); move the
continuation one column.

**5. (minor, records) The converted nodes: 6 is right.** The edits fall in six test functions and one helper
(`test_optimizers_frontend._batch_subclass`, which `test_a_user_batch_without_a_draw` uses), so six node ids; the build
notes' 7 counted edit sites. Every one is SAME by label in my tally. No action, but the build notes should say 6.

**6. (minor, for the orchestrator) Four short Sphinx references unlinked** (the handover's §3): `:py:class:
\`UniformTuckerTensorTrain\`` and `:py:meth:\`UniformTuckerTensorTrain.unscale_coordinates\`` on `PackedVectors`' page,
`:py:func:\`local_model\`` and `:py:meth:\`pack\`` on the batch's. The same short style is in released texts of the
same module (`uniform_tucker_tensor_train.py:425`, `:1463`), so it is the library's habit, not part A's slip; and these
texts are part A's final ones (they stay through part R). Acceptable in part A; cheapest fixed now with `~full.path`,
or with the docs pass (P19). Not blocking either way.

**8. (minor; latent in part A, live in part R) `_require_packed` crashes while wording its refusal when `order` is
not a tuple** (part T's implementer's report). Place: `uniform_tucker_tensor_train.py`, `_require_packed`'s
`TypeError` branch: `jets = ', order=%r' % (tuple(order),) if order else ''`. Evidence on part A's tree:
`ut3._require_packed(ragged_ww, 'ww', ..., order=2)` raises `TypeError: 'int' object is not iterable`. **Part A's public
methods cannot reach it:** `_accept_packed` calls `_require_packed` only for a `PackedVectors`, whose branches (U4, U5)
do not read `order`; and the batch's `data_metric` passes no `order`. Measured: `ux.probe(PV of sizes (4, 5, 5), 2)`
gives U4, `ux.probe(PV packed to N = 8, 2)` gives U5 (structural refusals first: right), `ux.probe(PV, 2)` the
engine's `sampling_variables: order is the jet shape, ...`, `ux.probe(ragged, 2)` `check_vectors`' same words. It
becomes live in part R, when every non-`PackedVectors` reaches that branch. Resolve: format the order without
iterating it (`%r` of the value as given, or read it with `contractions._read_order` first so that an integer order is
refused in the reader's own words, which is the refusal the user should see). The function is part A's final refuser,
so the one-line fix belongs in part A; if left, part R must make it and test `probe(ragged, 2)`.

**Checked, no finding:**
- `prepare_batch` is not exported (`fitting.__all__` lacks it; not at the top level); its docstring is true of part A
  (it describes the backend batch and a ragged batch on a uniform point still taken and packed). The `who`/`what`
  change is to a name that 2026.5.0 did not have.
- The frontend batch's interim paragraph (N-1) is true of part A's tree, read against `prepare_batch`'s branches.
- The two `typ.Any`s part A writes (`_member_form`'s and `_given_where_packed`'s `value`, readers of whatever the user
  passed) are listed in the handover for the audit: acceptable.
- `test_dispatch.py` does not list the new forms; `test_packed_frontend` (`test_jax`, `test_pytree`, the `vmap` test)
  and my `r3_partA.py` J section cover them under `jit`, `grad`, `vmap`, `eval_shape`: acceptable in part A.
- The `vmap` test's axes (no default-axes row): the reasoning holds (§3, last paragraph).

## 2. What I ran, and what it shows

Environment `t3toolbox` (Python 3.11, numpy 2.4, jax 0.10.2) unless named; the floor `tttt` (jax 0.4.30) for §3.

| check | result |
|---|---|
| **the suite on the working tree**, `pytest tests/ -v -n 2 -p no:cacheprovider` (my own run; log `k4/reviewer_tools/r3_partA_suite_v.log.gz`) | **1,970 passed, 5 skipped, 1 xfailed, 92,034 subtests, 0 failed** (38:36): the closer's numbers |
| **the tally by node and subtest label** (`k3/reviewer_tools/r2_tally.py` against `k3/partA_after_review_suite_v.log.gz`, 13439805's own run) | **SAME 1,952; NEW 24, all `test_packed_frontend.py`**; OUTCOME, FEWER, CASES-DIFFER, RELABELLED, MORE, GONE: 0. The 6 converted nodes SAME by label. No red node |
| the values K4 claims not to change (`k4_values_record.py`, 105 arrays) | today's call forms on part A vs the base: **105 BITWISE**; part A's new forms (`PackedVectors.pack`, `batch.pack()`) vs the base's: **105 BITWISE** |
| the released rows (`k4_released_rows.py`, `r3_reldiff.py`) | base vs part A: **same 73, changed 0**; 16 rows only in A (the `PackedVectors` forms: 8 OK, the 8 of other widths RAISE U4). The 8 WRONG rows of the base (a packed array of other widths at the same `N`) are unchanged: released, part R's |
| the old call form (`r2_old_pins.py`, 35 rows) | part A vs the base: every row SAME or both raising with the same words; 0 rows needing a look |
| the public surface (`r3_surface.py`) | added `PackedVectors` (top level, `uniform_tucker_tensor_train`); `LeastSquaresBatch` at the top level and in `fitting` now the frontend class (home `t3toolbox.fitting`; members `data`, `pack`, `unpack` added; annotations written out); nothing else. Privates: `_read_kind_and_order`, `_require_packed`, `_given_where_packed`, `_accept_packed` added; `_check_sample`, `_as_index`, `_is_packed` kept |
| the import graph (`r3_surface.py imports`) | 2 edges added, both downward: `fitting → backend.packing`, `uniform_tucker_tensor_train → backend.contractions`; no new backend→frontend or ragged→uniform edge |
| the scope, line by line (`r3_scope.py`, the allowlist written before the build) | **NAMED 61, MAYBE 6, UNNAMED 0, MISSING 0.** MAYBE read: `_is_packed` (the backend class named, as the frontend name is now the other class), `_member_form`, `_unwrapped`, `_real_slots`, `_rebuilt`, `backend/fitting`'s module-level lines (the reader's banner). Untouched: the entries methods, `LocalModel`, the translation, `tucker_tensor_train.py`, `manifold.py`, the backend but `fitting.py`. Alignment: finding 4 |
| the texts (`r3_texts.py`) | every part-A block of the prose (§2, §3, §4.5 to §4.7, §4.3's import pair) found word for word, but §3's class block, whose final paragraph is the interim one (as the handover says), and §4.1's module-docstring OLD (changed by part A's sentence: part R's PAIR must start from it). **The 13 interim sentences: each present once, the noun right, the rest of the docstring the base's.** The entries methods, `LocalModel.batch` / `residual` / `jacobian`, `_old_fit`, `_old_draw`, `_translate`, `_check_sample`, `_as_index`, `_is_packed`: docstrings unchanged |
| my own checks of the new code (`r3_partA.py`, written from the design before the build) | **141 rows, 0 failed**: the edges of `PackedVectors` (P1 to P7, K1 to K5 words; widths 0; `d = 1`; `N` above every width; jets with the zero coefficient written out; numpy / jax / mixed members; numpy-integer sizes; views on `unpack`, a new array on `pack`), its pytree (`jit` keys, `grad`, `vmap` whole object, `eval_shape`, pickle, copy), equality (`allclose` against the written-out norm test either side of the threshold with junk and another `N`, 0-d numpy and jax, under `jit`; `corewise_equal`), the batch (B0 to B13, `pack` with and without `N`, S1's batches, `unpack`'s laws, `check` one verdict, `take`, `n_measurements`, `data_metric` against the formula with junk), the uniform methods (today's types for today's forms; mixed `ww` / `c`; `N = 8`; the tangent's four), the entries of a batch (`f` written out; E3, E4, E5; F5) |
| `k4_frontend_check.py --mode k4 --junk finite` / `k4_jit_cache.py --mode k4` | 21 / 21; 7 / 7 |
| `r2_fresh.py` | as designed: its §F (`LocalModel` wrapping) is part R's (4 rows); the per-leaf `in_axes` refused (documented) |
| `k4_refusals.py` | 136 PASS; the 83 FAIL are part R's rows (U1 to U3, U7, I, E1, E2, `LocalModel`, the ragged layer given a `PackedVectors`), none of part A's |
| **mutants** (`r3_mutants.py`, K3's runner counting `SUBFAILED`; targets `tests/test_packed_frontend.py`) | **24 of 25 killed, each by the named class**; **`E-PACKED-UNCHECKED` survives** (finding 2), also against `test_optimizers_frontend.py` and `test_fitting.py` |
| the rebuild rule (§3) | measured on both jax generations, broad vs narrow |
| the gate without its suite (`run_gate.sh`: module doctests, quickstart, pages, examples, Sphinx `-W`) | module doctests **342 passed**; quickstart PASS; **47 pages, 0 failed**; **14 examples, 0 failed**; **Sphinx `-W`: 0 warning/error lines** (17:21). The frontend batch's page links the backend class correctly (`../backend/fitting/LeastSquaresBatch.html#t3toolbox.backend.fitting.LeastSquaresBatch`); the backend page's only links to the frontend's pages are the site's navigation sidebar (the `fitting` module's members) and its new sentence's intended link (checked in a second build, 13:06) |

## 3. The rebuild rule (decisions 127 to 129): broad as built, or narrow

Measured on the built tree (broad: anything with `shape`/`ndim`/`dtype`, a number or `None` is real and checked;
everything else skips the constructor) and on a copy whose `_rebuilt` uses the narrow rule (`type(leaf) is object`
skips; everything else goes to the constructor), on both environments (`t3toolbox`: jax 0.10.2; `tttt`: jax 0.4.30).
Scripts: `scratchpad/k4_reviewer3/rebuild_probe.py` (a spy on `_rebuilt` records every unchecked rebuild by operation
and leaf type), `errpath.py`.

**Which leaves jax hands an unflatten.** jax 0.4.30: `object()` exactly, and only on `vmap` (`vmap(None, 0)` over a
`PackedVectors` and over a packed batch, `vmap(in_axes=1)`); `jit`, `grad`, `eval_shape`, a `lax.scan` carry rebuild
with real leaves (arrays, tracers, `ShapeDtypeStruct`). jax 0.10.2: no placeholder on any of those paths; on its error
path (`vmap` with an `in_axes` that is not a tree prefix) it uses `jax._src.api_util.PytreeLeaf()`, a class of its own.

| what is rebuilt | broad (built) | narrow (`type(leaf) is object`) |
|---|---|---|
| `vmap` placeholders, jax 0.4.30 (`object()`), both classes, nested batch | skipped: runs | skipped: runs |
| `jit`, `grad`, `eval_shape`, `scan` (real leaves) | checked | checked |
| `tree_map(lambda a: a[..., :2], pv)` (a real wrong shape) | P7 `ValueError` | P7 `ValueError` |
| `tree_map(lambda a: None, pv)`, `lambda a: 1.5` | P1 `TypeError` | P1 `TypeError` |
| **`tree_map(lambda a: a.shape, pv)`** | **a `PackedVectors` whose `array` is the tuple `(3, 3, 6)`, returned to the user** | P1 `TypeError` |
| **`tree_map(lambda a: [1, 2], pv)`, `lambda a: 'x'`** | **returned, `array` a list / a string** | P1 `TypeError` |
| the same on the packed batch | `a.shape`, a list: a raw `AttributeError` from inside the batch's constructor (the inner `PackedVectors` was built unchecked, the outer sees its tuple's ints as real); a string: **returned** | P1 `TypeError`, the library's words |
| `tree_map(lambda a: object(), pv)` | returned | returned (the one hole left; no one writes it) |
| jax 0.10's error path (`in_axes` not a tree prefix) | jax's own `ValueError` (the in_axes mismatch, clear) | **our P1 `TypeError` "got a PytreeLeaf"**: still loud, but it replaces jax's better message |
| nested: the batch's members rebuilt first from placeholders | the outer `tree_leaves(children)` reaches the inner placeholders: skipped | the same: skipped (the inner objects' leaves are the `object()`s) |
| the 24 new tests, both environments | pass | pass (`narrow/`: 24 passed, 225 subtests; `tttt` 24 passed) |

**My recommendation: K4 ships the narrow rule, with jax's named placeholder added: a leaf skips the constructor only
when `type(leaf) is object` or it is jax's `PytreeLeaf` (`type(leaf).__name__ == 'PytreeLeaf'` and its module
`jax._src.api_util`, or the class imported under a guard).** The reasons:
- The broad rule fails open. Whatever is not an array becomes "a placeholder", so a user's `tree_map` that returns
  shapes, lists or strings gets a malformed object back with no error, the case `CLAUDE.md`'s house rule forbids
  ("structural problems always error"); on the batch the failure surfaces later as a raw `AttributeError` in the
  library's own code. The narrow rule fails safe: should a future jax use another placeholder, the result is a loud
  refusal in the library's words (as measured on jax 0.10's error path), never a silent object.
- It costs nothing on any path that works: both rules skip exactly jax 0.4.30's placeholders and check every real
  rebuild. Adding `PytreeLeaf` keeps jax 0.10's own, clearer error on a bad `in_axes` (without it the narrow rule is
  still correct, only its message there is ours).
- It is the rule the maintainer's backlog sketches for the old classes (decision 129), so one rule serves both.
- The test should gain the rows that tell the rules apart: `tree_map(lambda a: a.shape, ...)` refused on each class
  (the broad rule passes every current row; no test kills a mutant that widens the rule).

**Placement.** `_rebuilt` lives in `uniform_tucker_tensor_train.py` and `fitting.py` reaches it as `ut3._rebuilt`. A
later repair of the old classes cannot share it from there: `tucker_tensor_train.py` and `manifold.py` are ragged
modules, which must not import a uniform one. Its natural home is `backend/common.py`, beside `ValueHashedFields`
and `ExplicitEquality` (the frontend classes' mixins already live there; the helper has no frontend dependency: it
takes `cls` and a dict). Moving it now is a two-line change and saves the later part a move; recommended, minor.

**The `vmap` test's choice of axes** (no default-axes row): I agree with the reasoning. The default `in_axes=0` maps
each leaf's axis 0, which for a `PackedVectors` is the mode axis, unsupported and documented as such (and it "runs"
when `W == d`, the known coincidence: measured again, `vmap(in_axes=0)` over a `W = d = 3` object runs). The
placeholder rebuild jax 0.4.30 makes happens in `flatten_axes` for any `in_axes`, so `(None, 0)` and `1` exercise the
same door, and they are the uses the docstring offers.

## 4. For round 2

Short: the rule of finding 1 as ruled, with its `tree_map(lambda a: a.shape, ...)` rows (and, if moved, `_rebuilt` in
`backend/common.py`: rerun `r3_surface.py imports`); finding 2's row, then `r3_mutants.py run ... --only
E-PACKED-UNCHECKED` must be KILLED; finding 8 if fixed in part A (`ut3._require_packed(ragged, ..., order=2)` refused
in the reader's words); then `tests/test_packed_frontend.py` on both environments and the touched modules' doctests. A
change confined to these needs no new full suite unless it touches a shared path; the tally and the values above stand
for everything else.

Nothing is left running. Scratch: `scratchpad/k4_reviewer3/out/` (the tally, the records, the mutant results,
`A_suite_v.log`), `gate/`, `gate2/` (logs only), `narrow/` (the narrow-rule library copy).
