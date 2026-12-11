NOT YET

# K4 design review, round 1

Reviewer (Claude), 2026-12-02, 09:05 to 09:50 CT, on `graded-messages` at `2b4965ae`. Reviewed: `K4_DESIGN_NOTE.md`
(revision 0), `k4/prose_edits.md` §0 to §3 and §5 (and §4's list), the prototype `k4/proto_edit.py` (rebuilt in my
scratch on `git archive 2b4965ae`), the implementer's records named in the note. Held against my own first look,
written before I saw the note (`k4/REVIEWER_PRENOTES.md`), and my tools (`k4/reviewer_tools/`) run on the prototype.
Records of this round: `k4/reviewer_tools/records_2b4965ae/` (`*_proto*`).

**Verdict: NOT YET, on one blocking finding** (F1: the translation drops released call forms of 2026.5.0) and seven
should-fix ones (F2 to F7, F14). The design is otherwise sound and close to the plan; most of my pre-notes' questions are answered in
it, several better than I would have (D5's one verdict for a batch and its packed form; D14; the draws compared on
sizes and `N` through `prepare_batch`; the test oracles being the ragged layer and dense, not the twins).

---

## 1. What I ran (on the prototype unless said)

| check | result |
|---|---|
| `k4_released_rows.py` (73 rows of 2026.5.0, plus 16 `PackedVectors` rows) on `v2026.5.0`, today and the prototype | released rows: 9 OK on both, 44 OK -> refused (call forms changed on purpose, each naming its fix), 8 **silent -> refused** (a packed array of other widths: G1's case, closed), 10 refused on both, 2 refused -> OK (K3's tuple index in the old form). **4 OK -> refused on the old call form: F1.** `PackedVectors` rows: 8 accepted with the right values, 8 refused (other widths) with U4 |
| `k4_refusals.py` (219 rows: types and words I expected, written before the note) | 210 pass, 9 differ: F1 (3 rows), F8, F9, a prototype gap (the backend `repr`, D8 designs it), `mode_sizes` given as an ndarray (P4 refuses it; I expected normalization: I accept the design's reason), `t3.unscale_coordinates(pv)` (O7, K6's), one row of mine with a bad fixture |
| `k4_frontend_check.py --mode k4` (20 methods and `unscale_coordinates` against the ragged layer on unpacked operands and dense; junk in every data padding, finite junk in the cores' padding) | finite junk: **21 / 21**, every output's padding zero; `inf`: 15 fail (K5's window; F3) |
| `k4_jit_cache.py --mode k4` | **7 / 7**: same sizes one trace; other sizes a new one; a wrong size refused under jit; the jitted output a `PackedVectors`; two packed batches one key; a jitted `gn_hessian` over two models one key; grad's padding zero |
| scripts on the prototype (`scratchpad/k4_reviewer/scripts/proto_*.py`) | F3, F4, F5, F6 below, each measured |
| R0: the suite on `2b4965ae` with my witness (`-n 2`, detached, 33 min) | §4: 111 nodes through the frontend, 89 of them in the note's red list; F14 |

## 2. Findings

### F1 (blocking). The translation drops released call forms: an old packed sample on a uniform start

- **Place:** note §3.10, §3.12's last row ("runs, the same fitted tensor"); `_old_fit` / `_translate` / `_old_draw`.
- **Evidence:** 2026.5.0 and today run the old form with a **packed sample** on a uniform `x0`: `newton_cg(UNIFORM_MANIFOLD,
  'probe', packed_ww, y, ux0)`, the same with packed `y`, `'apply'` with a packed `ww`, and `'probe_derivatives'` with a
  packed `(ww, pp)` (rows "old newton_cg ..." in `released_v265.txt`: OK; `released_head.txt`: OK). On the prototype
  each raises `TypeError: t3toolbox.fitting.LeastSquaresBatch: the sample of the probe kind is a tuple or a list of d
  arrays (ragged) ...` (`released_proto.txt`), and so does a packed `val_sample` (`refusals_proto.txt`, "old newton_cg
  probe uniform ACCEPT packed val_sample"). The note's claim rests on `k4/released_fits_records.txt`, which has no
  packed sample. Decision 73 recorded that the old form's 19 pins use no packed data, which is how the last regression
  of this kind went unseen.
- **Resolve:** `_old_fit` unpacks an old packed sample (and each array of `(ww, pp)`, and a packed `val_sample`) with
  `unpack_vectors(sample, shape)`, as it already unpacks old packed data (`optimizers.py:223-224`, `:246-247`), before
  `affine_jet` and `batch.pack(N=x0.N)`; the old draw's batches go through the same function, so they follow. **Pins with
  the released numbers** (the losses of the 2026.5.0 run, my rows give them on `v2026.5.0`) for: probe with a packed
  sample and ragged data, both packed, apply packed, `probe_derivatives` with a packed `(ww, pp)`, a packed `val_sample`
  with packed `val_data`, and `mc_sgd` with an old draw returning packed arrays. Decide and state one more row: an old
  packed sample wider than `x0.N` (`N + 2`) is refused today and in 2026.5.0 by the engine; unpacking would accept it
  (more liberal; either is defensible, it should be a choice).

### F2 (should fix). `tests/_fits.py` converted by its import line would turn backend tests into frontend ones

- **Place:** note §5.2 CALL-B ("`tests/_fits.py` ... imports the batch from `t3toolbox.fitting` instead and wraps packed
  members where it packs").
- **Evidence:** `_fits.py` is a *backend* harness: `import t3toolbox.backend.optimizers as opt` (`:37`), `Fit.local_model`,
  `.newton_cg`, `.objective` call `opt.*` with `self.batch` (`:50-60`), and `uniform()` calls `uf.pack_batch(ragged.batch,
  ux.N)` (`:175`). Only `old_model` (`:239`) hands a batch to the frontend. With the import switched, every backend
  harness user would run the frontend class through the backend by duck typing, and `uniform()`'s `pack_batch` would
  `dc.replace` a frontend batch with bare packed arrays, which its validation refuses (B1). My pre-notes' risk 2.
- **Resolve:** convert by flow, not by import: `_fits.py` keeps the backend class for `Fit`; `old_model` builds the
  frontend batch (or converts at `fitting.local_model`), packing it for a uniform `x`. State the rule in §5.2 for every
  CALL-B site (`test_dispatch`, `test_optimizers_frontend`, `test_ragged_sequences`): the batch's class follows the
  entry it reaches; the backend's own batch tests (`test_least_squares_oracle`, `test_oracle_data_space`, `test_block_sums`)
  stay on the backend class. The audit of part T should list each changed construction with the entry it feeds.

### F3 (should fix). The texts promise junk-robustness that K4's tree does not have

- **Place:** prose §2, the class docstring: "The padding is not checked (whatever it holds, the uniform functions do not
  read it)"; the note §3.1 ("a complement on which every uniform function is constant (G2)"), §3.11 (the custom-loss
  walk).
- **Evidence (prototype):** with `inf` or `nan` in the padding of the data, 14 of the 20 methods give non-finite real
  values (the engine masks the sample and a held `c` by a product until K5); the custom-loss walk with a relative misfit,
  `c = (z - y) / y**2` (padding `0/0`), gives a non-finite gradient; `unscale_coordinates` with `inf` in the scales'
  padding writes `nan` into the Tucker supercore's padding, after which `.norm()` fails in the SVD (`LinAlgError`,
  measured on today's backend). Decision 45's rule: a docstring describes the tree of its own part.
- **Resolve:** K4's texts say "the padding may hold any finite value" (and the custom-loss example uses a loss with a
  finite padding, or zeroes it with `where`); the stronger sentence is written in K5, with the masking that makes it
  true. One line in the note's §3.1 saying so.

### F4 (should fix). "Every `PackedVectors` the library returns has zeros there" is false for `data_metric`

- **Place:** prose §2 (class docstring), the plan's §4.1; prose §3, `LeastSquaresBatch.data_metric`.
- **Evidence:** on the prototype, a packed probe batch's `data_metric(r)` with `r`'s padding junk (finite 1e3) returns a
  `PackedVectors` whose padding is not zero (`proto_checks.py`): `probe_data_metric` states zero padding in as its
  precondition (the plan's §1.3) and multiplies.
- **Resolve:** the frontend `data_metric` selects the padding with its mode sizes (`where`, the zero of the array's
  dtype: the frontend holds the widths, which the backend metric does not), so the sentence holds; or the sentence is
  narrowed to the methods that compute. I recommend the selection: it is one `where` and makes the composition
  `x.probe_corewise_transpose(ww, batch.data_metric(r))` canonical end to end. (`take` of a batch returns the user's own
  padding as given: say so, or select there too.)

### F5 (should fix). On the uniform path a packed batch's structural errors surface after the setup work

- **Place:** note §3.6 (`prepare_batch`: on a uniform point, the form, the sizes and `N` only; `check` on the ragged
  point only).
- **Evidence:** a packed batch whose `y` has `W = (9,)` against a sample of `W = (10,)`: `newton_cg` raises the engine's
  `ValueError` after `_setup`'s minimal reduction and geometry have run (`proto_late.py`); the batch's own `check`
  refuses it at once. Today a ragged batch for a uniform point is `check`ed at the entry (`fitting.py:607`), and
  `_setup`'s docstring and `test_a_bad_batch_raises_before_any_work` hold "structural, before any work".
- **Resolve:** `prepare_batch` calls `batch.check(x.shape, stack_shape=x.stack_shape)` on a packed batch too (D5
  makes it the same verdict as the ragged one; unpacking gives numpy views), unless `check=False` (the draws). Then the
  uniform half of "before any work" holds, and the engine's checks remain as the backend user's.

### F6 (should fix). The class refuses jax's abstract leaves: `jax.eval_shape` and AOT lowering fail

- **Place:** prose §0 P1 ("`array` not a numpy or jax array": `TypeError`), §2 `validate`, "also when jax rebuilds it".
- **Evidence (prototype, `proto_eval_shape.py`):** `jax.eval_shape(lambda u, q: u.probe(q), ux, p)` raises `TypeError:
  PackedVectors: array is one array (numpy or jax) ...; got a ShapeDtypeStruct`, and so does `jax.jit(f).lower(...)` with
  `ShapeDtypeStruct` arguments; `jax.eval_shape` of a `UniformTuckerTensorTrain` method works (the precedent the note
  cites passes here). `tree_map(lambda a: None, pv)` and `tree_unflatten(treedef, [object()])` raise the same `TypeError`
  (acceptable). `jax.vmap` over the mode axis passes the validation when `W == d` by coincidence (the mapped tracer's
  shape is `W + (N,)`), and reaches the engine with `W` read as the modes.
- **Resolve:** P1 accepts any object with `shape`, `ndim` and `dtype` (numpy, jax, a tracer, a `ShapeDtypeStruct`) and
  validates its shape; the precedent chosen stated in the note (K1 chose static-only checks for the backend batch,
  "safe when jax rebuilds"; the uniform T3 checks shapes). Add `eval_shape` of `ux.probe` and of a batch to §5.1's jax
  rows. One sentence for `vmap` ("over the mode axis: not supported, and not always refused").

### F7 (should fix). Part T's evidence, "values node by node" with K3's witness, cannot see through a change of form

- **Place:** note §7.1 part T ("reviewed by the values each test computes, node by node
  (`k3/reviewer_tools/r2_witness.py`'s value hashing at the sampling chokepoints)").
- **Evidence:** `r2_witness.py` hashes the engine's inputs and outputs as given: a ragged sample (a tuple of `d` arrays)
  and the same sample packed hash differently, and `ut3_probe` returns the form it was given (the mirror), so every node
  part T converts would show "differ", and every node it did not convert "same": the comparison says nothing about the
  conversions, which are what part T changes. The values do agree: my `k4_values_record.py` on today's tree, the caller
  packing (`--form bare`) against the engine packing (`--form today`): **105 of 105 arrays bitwise**, but only after
  reading each probe-type output as its `d` real modes.
- **Resolve:** part T's witness hashes per-mode objects by their real parts (a uniform frame's sample and probe-type
  outputs unpacked with the frame's `shape`; an index as one `(d,)+W` array, as `r2_witness` already does), so a
  converted node and its base compare. I can supply it (my `k4_witness.py` has the chokepoints; the normalization is a
  few lines). Also say what part T compares for the nodes whose call is refused only in part R (they compare as
  unchanged).

### F8 (minor). A `PackedVectors` where a bare array is due on the uniform methods reaches the engine

- `ux.apply_corewise_transpose(pv_ww, c=pv)` raises `ValueError: sampling_variables: the held Jp has shape (); expected
  (3,)` (`np.shape(pv)` is `()`). Same for the apply and entries `c` of the Hessians and `UT3Tangent.apply_transpose`,
  `entries_transpose`. **Resolve:** a row like B3 on the methods: an object with no edge given as a `PackedVectors`, a
  `TypeError` naming `.array` (the prose §0 has no such row).

### F9 (minor). The ragged frontend's `c` given a `PackedVectors`: a raw Python error

- `x.probe_corewise_transpose(ww, c=pv)` raises `TypeError: 'PackedVectors' object is not subscriptable`. O5 covers the
  sample (`packing._given` naming `.unpack()`); extend it to the ragged `c` (and check `T3Tangent.probe_transpose`'s `c`).

### F10 (minor). No way back from a packed frontend batch

- E5 tells a ragged point's caller to "make it from the ragged members"; the class has no `unpack()` (the plan lists
  none either), and a packed batch's members are `PackedVectors`, each with `.unpack()`. Either a public `unpack()` (a name
  the plan does not have: for the orchestrator) or E5 names the per-member route.

### F11 (minor). The uniform entries passage (prose §5)

True as written: I ran it. Missing beside the ragged passage's forms: a **list** of integers (`ux.entries([3, 1, 2])`,
which the ragged layer accepts and the uniform refuses: the commonest slip, one row); `np.unravel_index` (the ragged
passage has it); and the one caveat of decisions 106 / 112 on this layer: `np.array((True, 0, 1))` is the user's own
conversion, `int64`, the bool read as 1. The order teaches (one entry, many, the check, the grid, numpy's makers, the
negative index, the two refusals, a stack, a tangent, the batch).

### F12 (minor). Annotations

`fb.LeastSquaresBatch` (prose §1, `data`, `prepare_batch`'s return) renders as an unresolved alias (silent:
`nitpicky` is off); write `'t3toolbox.backend.fitting.LeastSquaresBatch'`. `typ.Union[LeastSquaresBatch, object]`
(`prepare_batch`, `LocalModel.batch`) is `object`, a `typ.Any` in other words, for the audit after K7: say so in §7.3,
or annotate the user's batch type with the protocol it must have.

### F13 (minor). "A batch of a user's own type passes unread"

Prose §3's class docstring says so; D14 (rightly) calls its own `check` at the entry. Say "its arrays pass unread; its
`check`, if it has one, is called where it enters" (the protocol's O-29 words).

## 3. The decisions and the open points

- **D1, D2, D6, D9, D10, D12, D13, D14: agree.** D2's double `N` check is right (the engine's is the backend user's;
  the frontend's names the fix). D14 follows the protocol's O-29 and fixes the prototype's one red node.
- **D4: agree,** with the guard and test the note gives; re-raise with `from e` so the backend frame stays in the
  traceback.
- **D5: agree**, and use it at the entry (F5).
- **D7, D8: agree**; both edit the backend class (in the plan's scope: "each class's `repr`"); not for the orchestrator.
- **D3 / O3 (for the orchestrator; the maintainer's if a name is added).** The real options: (a) as designed, the
  message names `t3toolbox.backend.packing.pack_index(index)` and the page shows `np.stack` beside it; every *fit* names
  no backend module (the batch packs its index), only a direct `ux.entries` with numpy's multi-index does; (b) a
  frontend name for `pack_index` (a re-export beside `index_to_one_hot`), which notes §3c rules out ("no free packing
  functions in the frontend"); (c) name only `np.stack`, which leaves the bool-beside-integers case to the user.
  **Recommend (a)**, with the plan's test "a uniform fit names no backend module" read as written, about fits (the note's
  §3.11 does exactly that); (b) only if the maintainer wants the direct call backend-free, since it reverses 3c.
- **O1 (maintainer): recommend `d` and `N`.** **O2 (maintainer): recommend both**; `allclose` with different mode sizes
  should raise (structural, as `UniformTuckerTensorTrain.allclose` does for shapes), not return `False`.
- **O4: informational; my scan agrees** (the plan's list of measurement (1) is wrong for today's tree).
- **O5: agree**, extended to `c` (F9). **O6 to K5, O7 to K6: agree.**
- **O8 (the parts): agree with the three parts**, with F7 resolved for T. Part A is reviewable alone: it is additive
  but for the export switch, and its own run is its list (as the note says). One caution for A: the methods "returning
  a `PackedVectors` for a `PackedVectors` given" is a mirror by type that part R removes; A's texts must say what A's
  tree does, and part R's review checks that no mirror sentence survives.

## 4. R0 and the plan's counts

R0: the suite on `2b4965ae` with `k4_witness.py` (`-n 2`, 33:07): 1,945 passed, 1 failed, the identity pin of the
packers' re-export (`test_packing::TestTheModule::test_the_re_exports_are_the_same_functions`), which the plugin's
wrappers break: an artifact, as expected. Records: `records_2b4965ae/witness_R0_suite_nodes.txt`.
- **Through the frontend (K4's), 111 nodes** reach a conversion or a form K4 changes: `pack_if_ragged` given a sequence
  through a frontend entry 100; a uniform method given a sequence 54, a bare array 34 (the entries index among them: an
  index array stays legal, so 3 of these are false positives of my class); `prepare_batch` packing a ragged batch for a
  uniform point 53, or passing a packed one unchecked 5. **Through the backend (K5's), 140 nodes.** The plan's 135 was
  both together, before K0 to K3.
- **Against the note's 117 red nodes:** 89 in both. 28 red nodes are not in my union: the backend's batch at a frontend
  entry, which my plugin's tier reader missed (a frame off by one, fixed in the tool for a rerun; the note's E1 class, 47,
  stands on its run). **22 nodes in my union stay green on the prototype:** 18 old-form fits (the translation packs:
  right), 3 entries calls with an index array (right), and **one that stays green for the wrong reason: F14.**

### F14 (should fix). A test that stays green on the prototype while no longer testing its subject

`test_frontend_sampling.py:193`, `test_an_integer_order_raises_a_type_error`: `self.xu.probe(ww, 2)` with a ragged `ww`
and `assertRaises(TypeError)`; after K4 the container refusal (U1, a `TypeError`) answers before the order is read, so
the uniform half of the test passes and checks nothing about the order. The conversion list (§5.2) should include the
nodes whose call is refused earlier by K4 under the same exception type (scan: an `assertRaises` around a uniform call
given a ragged or bare per-mode argument), converted to `PackedVectors` so the subject is reached; this is the one my
witness finds among the suite's nodes (K3 part T's finding 1 was of this kind).

## 5. What must be written in full before sign-off, and what before the build

Before sign-off: the texts whose words F1, F3 and F4 change: the class docstring's padding sentence (prose §2), the
translation's docstring (§4 (g), the packed sample), `data_metric`'s (§3), and the new rows F8 (and F10 if a name is
ruled). The rest of §4 (a) to (k) before the build, reviewed as text before any library line changes (K1's and K3's
practice), with these points for whoever writes them: (b), (c), (e) replace every "mirrors" sentence and say the
padding of a returned `PackedVectors` is zero; (d) the scales' padding finite (F3); (f) `LocalModel.residual`'s type by
kind and layer; (g) the old form's packed inputs accepted (F1).

## 6. State

Nothing of mine is running (R0 ended 09:38 CT; no test or script left). Scratch:
`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k4_reviewer/` (`proto/` the
prototype tree, `out/`, `wit/R0/`, `scripts/`).
