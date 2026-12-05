# K4, second reviewer: plan for round 2 of the design review (and the first built part)

Reviewer 2 of K4 (Claude), 2026-12-02, from about 23:00 CT, on `graded-messages` at `3d1f534e` (the library is K3's).
Oriented on `K_BRIEF.md`, `BRIEF.md` (rules, the reviewer's job), `CLAUDE.md`, `PACKING_PLAN.md` §1, §3, §4, §7 K4/K5,
§8, `PACKING_PLAN_NOTES.md` §3c, §7 to §9, decisions 116 to 120, `K_REVIEWER_CARRYOVER.md` (K3, K4), the prenotes, round
1's review and response, the note and the prose at revision 1 (§0, §3, §5, §7.1 of the note; §0, §5 of the prose
closely, the rest skimmed), and the prototype `proto_edit.py` + `_r1.py` + `_r2.py` (the batch's `unpack()`).

**Traced:** `TuckerTensorTrain.probe` (`tucker_tensor_train.py:3704`) -> `packing.check_vectors` -> `probing.t3_probe`
(`_require_layout`, one engine call); `.entries` (`:3461`) -> `packing.check_index` -> `entries.t3_entries`; `__add__`
(`:1952`) -> `t3_linalg`. The uniform frontend: `_check_sample` (`uniform_tucker_tensor_train.py:52`), the twelve
sampling methods (`:405-669`, each `_check_sample` / `t3._as_index` then one `ut3_sampling` twin), `unscale_coordinates`
(`:269`, ragged scales today). `fitting.py`: `_is_packed`, `prepare_batch` (`:585-610`), `LocalModel.batch`,
`residual`, `jacobian`; `optimizers.py`: `_setup`, `_same_kind_and_order`, `_frontend_draw`, `_old_fit`, `_old_draw`,
`_translate` (`:104-298`); `backend/uniform_fitting.pack_batch` (its `N=None` read); the backend batch's `take`. On the
prototype: `PackedVectors`, the frontend batch (`fitting.py:159-310`), `_require_packed`, `unpack()`.

## 1. What the tools show (my scratch `scratchpad/k4_reviewer2/`: `proto/` = HEAD + the three prototype scripts, `base/`, `v265/`, `out/`)

| tool | result on the prototype (revision 1 + `proto_edit_r2.py`) |
|---|---|
| `r2_old_pins.py` (mine: 35 old-form rows, fitted dense tensors recorded per tree, diffed) | **every row that ran in 2026.5.0 gives its tensor** (rel. < 1e-10), but adam (below); base vs prototype **bitwise** on every running row; the four `N`-mismatch rows refused by T1 (refused on 2026.5.0 by the engine's broadcast); a ragged start given a packed sample refused, as in 2026.5.0 |
| `k4_released_rows.py` | 0 WRONG; every "old newton_cg ... packed" row OK (F1 closed on the prototype) |
| `k4_refusals.py` | 213 / 219 PASS; the 6 are prototype gaps for designed rows (U7, O5's ragged `c`, the backend `repr`), P4's design choice, and round 1's bad fixture |
| `k4_frontend_check.py --mode k4 --junk finite` | 21 / 21 |
| `k4_jit_cache.py --mode k4` | 7 / 7 |
| `k4_values_record.py --form k4` vs `records_2b4965ae/values_2b4965ae_today.npz` | 105 / 105 BITWISE |
| `r2_fresh.py` (mine: the points round 1 did not look at) | numpy-integer mode sizes normalized, one jit key with Python ints; pickle, copy, deepcopy; `repr` structural; no `__len__`/`__iter__`/`__array__`/`shape`; grad gives a `PackedVectors` with zero padding gradient; `eval_shape` of probe, apply, entries and of a local model on each kind's packed batch; numpy and jax mixed: jax out, the same values; `unpack()`: 20 / 20 round-trip laws (below); `LocalModel` 4 / 4. Two findings (P-1, P-4) |
| `r2_masked_scan.py` (mine: static F14 cross-check) | base: 58 candidate sites (15 direct, 43 through a lambda or helper, read by hand), to hold against the implementer's shim list |

## 2. Round 2: what I check, in order

1. **F1** (blocking in round 1): the translation on every released call form, by `r2_old_pins.py` diffed against my
   `v2026.5.0` record (`reviewer_tools/r2_pins_v265.npz`, its printout `r2_pins_v265.txt`), on the revision's prototype and later on the build. The note's pins must be
   2026.5.0's numbers (not the base's), and §3.12 must have every row of my table, including the two I found (P-2,
   and the `N = 8` start given a sample packed to `6`, which T1 refuses as 2026.5.0 did).
2. **The batch's `unpack()`** (decision 120), its contract as written: on a packed batch the ragged batch, the index by
   `unpack_index`; `minibatch_scale`, `drawn_indices`, the block weight carried; **the laws** `b.pack(N).unpack() == b`
   (up to zero coefficients on the jet axes of the leaves, the plan's §1.1, when jet sizes differ by mode) and
   `p.unpack().pack(N=p.N) == p` on real parts with zero padding; `unpack` and `take` commute; under `jit`; on a ragged
   batch (refused, in which words, and is a refusal right where `pack()` on a packed batch is refused: symmetric, so
   yes); on a batch with no per-mode member (P-1); E5 naming it; its test rows; its doctest run, not written.
3. **Decision 117's surface** (`d`, `N`, `allclose`, `corewise_equal`): `allclose` on real parts only (junk in the
   padding must not change it; test it with junk), raising on other mode sizes; `corewise_equal` bitwise, `False`, never
   raising; both against `UniformTuckerTensorTrain.allclose`'s conventions (rtol/atol defaults, the norm).
4. **F3** in every text: no sentence promises more than finite junk until K5 (class docstring, batch, `data_metric`,
   `take`, the custom-loss walk, `unscale_coordinates`); grep the revised prose for "anything", "whatever", "inf".
5. **F6**: the validation reads `array` by structure; `eval_shape` rows in §5.1; the `vmap` sentence; P-4.
6. **F4, F5**: `data_metric` selects with the widths (tested with junk `r`); `prepare_batch` checks a packed batch
   before any work (the uniform half of `test_a_bad_batch_raises_before_any_work`).
7. **F2, F14**: the conversion rule by flow in §5.2, and the shim's list held against `r2_masked_scan.py`'s 58
   candidates; each shim node converted so that its subject is reached.
8. **F7**: part T's comparison on real modes (round 1's `k4_witness.py` / `k4_values_record.py`), and what part T's
   expected state is node by node.
9. **The minors F8 to F13** and the uniform entries passage (P-7), read beside K3's ragged passage.
10. **The parts**: part A alone is additive; its expected red is recorded by a run; the texts of part A say what A's
    tree does (round 1's O8 caution: no "mirrors" sentence survives part R).

For the first built part: the diff against the approved note (scope by unit), my tools on the build (all of §1, plus
`k4_witness.py` as part T's value witness if part T is first), the mutants by hand where the note's §5.3 has none,
`SUBFAILED` counted in any mutant runner (K3's lesson), values on real modes (not bytes).

## 3. Found while preparing (for round 2; each measured on the prototype)

- **P-1 (minor).** A frontend batch with no per-mode member (the note's §3.5 names one: `LeastSquaresBatch('apply',
  (), None, y)`, "for `data_metric` alone") meets `pack()` as a raw `IndexError: tuple index out of range` (from
  `uniform_fitting.pack_batch` with `N=None`, which reads `batch.sample`'s last axis: on base too, the backend's), and
  `unpack()` as "this batch is ragged already" (it is neither). Resolve: say what both do on such a batch (identity, or
  a refusal in true words) and add the row; the backend's `IndexError` is K5's (or name it for K5).
- **P-2 (minor, the record of released behaviour).** The old form `newton_cg(G, 'probe_derivatives', (packed ww,
  ragged pp), y, ux0, order=1)` ran in 2026.5.0; the branch refuses it since `affine_jet` refused mixed forms
  (`TypeError: affine_jet: direction 0 must be packed like ww`); the prototype runs it again, with 2026.5.0's tensor
  (rel. < 1e-10), because `_old_fit` unpacks each array of `(ww, pp)` on its own. K4 restores a released form: §3.12
  should say so, and a pin should hold it (or the design refuses it in T1's words: either is defensible; a choice).
- **P-3 (minor).** T1's words on the prototype ("the old call form: the packed sample has the width 8, ...") lack
  `<who>`; the prose's row has it.
- **P-4 (minor).** `jax.vmap(f, in_axes=(PackedVectors(1, sizes),))`, jax's way of giving a custom pytree a per-leaf
  axis, is refused by P1 (an `int` leaf); `in_axes=1` on the whole object works (verified equal to the unmapped call).
  The uniform T3 has the same cost. One sentence beside the class's `vmap` sentence ("over `W`: `in_axes=1`").
- **P-5 (for the orchestrator; outside K4).** `adam` on the manifold geometries differs from 2026.5.0 by 3e-4 to 8e-4
  relative after 2 to 4 steps, ragged and uniform alike (corewise: 2e-11), on base as on the prototype (bitwise equal):
  `reviewer_tools/r2_adam_check.py` (`PYTHONPATH=<tree> python -B r2_adam_check.py OUT.npz` on two trees). `LOG.md` (P16 part 4a) recorded "Adam 9e-8 by its eps" against the
  pre-P16 library. The step formula is unchanged (`backend/optimizers.py:827` vs 2026.5.0's `:662`); whether the
  difference is an intended change of the manifold Adam since P16 I have not looked.
- **P-6 (minor).** The uniform entries passage (prose §5): "and so is a bool array" follows "naming `pack_index`", but
  the bool array is the engine's `ValueError`, which names no fix; the stacked row checks the shape only (the ragged
  passage checks the values); the open grid has no row (`np.stack(np.ix_(...))` fails; `pack_index` refuses it naming
  `np.broadcast_arrays`).
- **Checked, no finding:** the frontend batch is a frozen dataclass (`dc.replace` re-validates; `setattr` refused);
  pickle and deepcopy of both classes; a numpy `PackedVectors` on a jax point and the reverse (jax out, the same values);
  `ux.shape` is Python ints, and numpy-integer mode sizes are normalized, so the jit key is one.

## 4. State

No suite run. Quick scripts and the tools only; nothing left running.
