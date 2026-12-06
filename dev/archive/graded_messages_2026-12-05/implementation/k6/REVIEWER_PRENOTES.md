# K6 reviewer's prenotes: my own first look, before the design note

Reviewer (Claude), 2026-12-04, 10:40 to 11:20 CST, on `graded-messages` at `533168b7` (the library is `9bf45937`'s, K5;
the tree clean but for the maintainer's untracked files, the other sessions' `dev/validator/`, `dev/howdoi/`,
`docs/howdoi/`, and the implementer's working files in `k6/`, which I have not opened). Written before
`K6_DESIGN_NOTE.md` exists, so that the review is not led by it. Every `file:line` is at `533168b7`. Nothing in the
repository changed but this file and `k6/reviewer_tools/`. Scratch: `scratchpad/k6_reviewer/` (the `.npz` records).

**Read.** `K_BRIEF.md`; `BRIEF.md` ("Rules for both agents", "What the reviewer does", "What we are doing");
`CLAUDE.md` whole; `PACKING_PLAN.md` whole (closely §1.3 to §1.6, §3.3, §4.3's last bullet, §5, §7 K6, §8); `LOG.md`
from "K0 committed" to "K5 complete" and K5's CI line; `K_ORCHESTRATOR_HANDOFF.md` §0; `K_ARC_DECISIONS.md` 84 to 98,
134, 154, 155 (the exception rule, no alias, reach claims settled by a trace), and the heads of the rest;
`K_REVIEWER_CARRYOVER.md` (its opening lessons, the K5 sections); `K5_DESIGN_NOTE.md` §3.9;
`K5_partR_HANDOVER.md` §6 to §8; `k5/REVIEWER_PRENOTES.md` (the form). The design pages I know from `CLAUDE.md`'s
summaries and earlier slices' readings (batching, the equivalence contract, naming, signature style, testing
strategy); I did not reread them whole for K6, which touches no uniform kernel.

**Traced** (by reading, then by running each call of §2 on today's tree):
- `fitting.rescale_coordinates` (`t3toolbox/fitting.py:476`) -> `backend_jets._kind_and_order` (`jets.py:220`:
  `_require_kind`, `contractions._read_order`) -> `check_coordinate_scales(scales, sizes read off the sample)`
  (`data_preparation.py:706`) -> `data_preparation.rescale_coordinates` (`:391`) -> `get_backend` once over
  `(sample, y, scales)` -> `_scaled` per mode (`:107`: `_lowest_precision_dtype` (`jets.py:234`), the cast, `*` or `/`
  on the last axis). The uniform end of the same pipeline: `UniformTuckerTensorTrain.unscale_coordinates`
  (`uniform_tucker_tensor_train.py:598`) -> `_require_packed` (`:330`) -> `ut3_unscale_coordinates`
  (`data_preparation.py:566`: the layer, the parts' shapes, `scales` one `(d, N)` array, selection by the host masks
  `_selected` `:695`, the cast, one multiply). The ragged end: `TuckerTensorTrain.unscale_coordinates`
  (`tucker_tensor_train.py:1181`) -> `check_coordinate_scales` -> `t3_unscale_coordinates` (`:496`).
- `derivatives_to_taylor` (`jets.py:1100`) and `taylor_to_derivatives` (`:1190`) -> `_scale_slots` (`:273`:
  `_arrays` `:249`, `_factorials` `:261`, `_of_type_of_z` `:256`). `data_block_norms` (`data_preparation.py:130`) ->
  `_block_norms_F` (`:120`). `rescale_direction` (`:279`) -> `_scale_jet` (`:268`), `_slot_factors` (`:254`).
- The K1 neighbours whose refusals K6 inherits: `_probe_pairs` (`jets.py:395`, `ragged_only`), `_apply_pair`
  (`:445`), `_prepare_derivative_data` (`:493`), `_read_jet_axes` (`:354`), `_read_block_weight` (`:332`);
  `packing._form`, `_given`, `_ragged_refusal_end`, `_packed_refusal_end` (`packing.py:151-204`).
- The member: `newton_cg(padded_from=, timing=True)` -> `_padded_start` (`backend/optimizers.py:1048`) ->
  `_aligned_padded_frame` (`:1068`: `inspect.signature`, the call with or without `timing`) ->
  `ManifoldGeometryOps.aligned_padded_frame` (`backend/geometry.py:418`) -> `padded_frames._fv_aligned_padded_frame`
  (which returns `seconds=None` unless timing) / `UniformManifoldGeometryOps.aligned_padded_frame` (`:966`) ->
  `uniform_padded_frames._ufv_aligned_padded_frame`. The other call: `_cone_reference` (`:1110`, `:1131`).
- `TuckerTensorTrain` methods read for the style (the brief's required reading): `unscale_coordinates`, `probe`,
  `apply` (their backend calls down to the engine's typed faces, in earlier slices' records and again here for
  `unscale_coordinates`).

---

## 1. What K6 is, in my reading

### 1.1 The rows of §5 marked K6, against today's code (my scan: `reviewer_tools/k6_scan.py`, record `records_533168b7/scan_533168b7.txt`)

| Today (file:line) | After (the plan) | Callers today, by my scan (calls, by the kind literal) |
|---|---|---|
| `jets.derivatives_to_taylor(kind, order, jets)` (`jets.py:1100`) | `probe_derivatives_to_taylor(order, jets)`, `apply_derivatives_to_taylor(order, jets)` | lib code 0; lib doctests 5 (apply 4, probe 1: `jets.py` module and own); tests 12 (probe 3, apply 3, a variable kind 6: `test_jets`, `test_dispatch`, `test_sampling_typed`, `test_jax_absent`); examples 0 calls (2 import lines) |
| `jets.taylor_to_derivatives(kind, order, jets)` (`:1190`) | `probe_taylor_to_derivatives`, `apply_taylor_to_derivatives` | lib doctests 3 (apply); **examples 15 calls in 6 files** (apply 8: `fit_hilbert_from_apply_derivatives{,_flat,_topt}.py`; probe 7: `fit_hilbert_uniform_probe_derivatives_newton_cg.py`, `fit_probe_display.py`, `fit_shared_factors_jetted_probes.py`); **page doctests 2** (`docs/numerical_contracts.md:91` probe; `docs/fitting_and_optimization.md:56`, a variable kind in a lambda); tests 22 (probe 6, apply 5, variable 11: `_derivative_data.py`, `test_frontend_sampling.py`, `test_jets.py`, `test_dispatch.py`, `test_sampling_typed.py`, `test_jax_absent.py`, `oracle_sweeps/sweep_models.py`, `test_optimizers_frontend.py`) |
| `data_preparation.data_block_norms(kind, order, y)` (`:130`) | `probe_data_block_norms(order, y)`, `apply_data_block_norms(order, y)`, `entries_data_block_norms(y)` | lib doctests 7 (probe 5, apply 2); tests 17 (probe 5, apply 3, entries 2, variable 7: `test_data_preparation`, `test_block_sums`, `test_dispatch`, `test_sampling_typed`, `test_jax_absent`) |
| `data_preparation.rescale_direction(kind, order, sample, y, length)` (`:279`) | `probe_rescale_direction`, `apply_rescale_direction` | lib doctests 3 (apply 2, probe 1); tests 19 (apply 10, probe 3, entries 1 (a refusal), variable 5); page prose 1 (`docs/glossary.md:797`) |
| `data_preparation.rescale_coordinates(kind, order, sample, y, scales)` (`:391`) | `probe_rescale_coordinates`, `apply_rescale_coordinates` | lib code 1 (the frontend's, `fitting.py:556`); lib doctests 2 (probe) |
| `fitting.rescale_coordinates(kind, order, sample, y, scales)` (`fitting.py:476`; checks the scales first) | the same two names in the frontend | lib doctests 3 (apply: `fitting.py:542`, `:548`; `tucker_tensor_train.py:1221`); tests: the two rows together 27 calls (probe 6, apply 6, entries 3 (refusals), variable 12) |
| `aligned_padded_frame` (`backend/geometry.py:418`, `:966`; the optimizers' `_aligned_padded_frame`, `backend/optimizers.py:1068`) | the member always returns four elements, `seconds=None` unless `timing`; the signature inspection goes | 2 library members, 1 library call site (2 callers: `_padded_start`, `_cone_reference`); tests: `test_padded_start.py` (the three released-form custom members `:736-779`, `test_a_member_without_timing` `:848`, direct member calls `:576-606`, `:952`, `:965`), `test_dispatch.py:3432-3434`, `:3507` |

No other public function of the library takes `kind` (an `ast` scan of every function's parameters: the rest are
the engine, `computed_names`, the batch's constructor, the dense reference, and private cores).

**My count.** Six public kind-switched functions go (five backend, one frontend) and thirteen come (eleven backend:
4 jet converters, 3 block norms, 2 rescale_direction, 2 rescale_coordinates; two frontend rescale_coordinates). The
plan's "eighteen from the other rows of the split" is K1's seven plus these eleven: consistent. `__all__` of
`data_preparation` goes from 7 names to 11 (`tests/test_data_preparation.py:682` pins it); `jets`' from 14 to 16;
`fitting`'s re-exports change accordingly. None of the six was released (`git grep` at `v2026.5.0`: no
`data_preparation`, no `rescale`, no `derivatives_to_taylor`); the member's protocol was (2026.4.0, and its `timing`
keyword in 2026.5.0).

**Carried into K6** (`K_ORCHESTRATOR_HANDOFF.md` §0; `K5_DESIGN_NOTE.md` §3.9; `K5_partR_HANDOVER.md` §7):
1. `check_coordinate_scales`' exception type (K4's O7): every refusal is a `ValueError` today, wrong containers
   included.
2. The raw-backend half of K4's C5: the probe helpers' refusals of a `PackedVectors` do not name `.unpack()`
   (`prepare_probe_derivative_data`, `probe_jet_to_dual_jet`, `probe_dual_jet_to_jet` name `unpack_vectors`;
   `probe_data_metric` says "r has shape ()"); and the objects with no edge given as a `PackedVectors` (the apply
   and entries helpers: raw `float()` errors, or a silent object-dtype result, §2).
3. The dead nested copy in `backend/sampling_steps.py`: a `def xi_gather_step` nested inside `H_readout_step`
   (`:807-822`, with a duplicated section banner `:800-805`), between the `keep_W` return and the final return:
   defined on every call, never called (decision 95 (b)). One copy only (an `ast` scan: it is the one nested `def` of
   the module).

### 1.2 What changes for a caller

- `derivatives_to_taylor('probe', order, y)` becomes `probe_derivatives_to_taylor(order, y)`; kind-generic user code
  (the page's `derivative_data` lambda; the tests' helpers that loop over kinds) dispatches itself.
- The jet converters lose their `'entries'` route (today it returns the data as they are); `data_block_norms('entries',
  (), y)` becomes `entries_data_block_norms(y)`; the rescalings never had one.
- A packed array or a `PackedVectors` where the ragged form is due is refused naming the converter, where today it is
  read mode by mode along its first axis (the investigation's F7) or meets a raw numpy error (§2).
- A custom geometry's `aligned_padded_frame` member must take `timing` and return four elements; a member written for
  2026.4.0 or 2026.5.0 without `timing` stops working (it is documented today as working:
  `backend/optimizers.py:119-128`, `docs/fitting_and_optimization.md:877`).

### 1.3 What "the computation moves, it does not change" obliges

- **Every value, bitwise, dtype included**, of each new function on every input the old one accepted legally, with
  the kind fixed. Today's dtype behaviour is part of that: integer data at `order = ()` come back **integer** from the
  jet converters (no division happens) and float at a jet shape (`derivatives_to_taylor/o/probe/int` int64 against
  `o2` float64); `data_block_norms` of integer data is float64; float32 stays float32; a jax input gives jax.
- **The old functions are deleted in the same slice**, so "against the function it replaces" cannot be a permanent
  test of the suite (nothing would be left to call). It is evidence of the review: a battery of the new functions on
  the build against the old ones on the tree before, as K1's battery was. My `k6_today.py` is one (§5). The suite's
  own tests compare with independent constructions (factorials by `math.factorial` in loops, a block norm by
  `np.linalg.norm` of the slice, a coordinate scaled by a loop over `j`), never with a kept copy of the old body.
- The member: the first three elements of every library member's return bitwise today's, with `timing` False and
  True, both layers (my `k6_member.py` records them).

### 1.4 Where the plan's K6 does not fit today's tree, or leaves a choice open

1. **Examples and pages.** The plan gives the examples to P17 and the pages to P19, but six examples (15 calls) and
   two page doctests call `taylor_to_derivatives` by its old name: deleting it fails the gate's examples and pages
   steps. K6 must convert those call lines (P17 and P19 keep the narrative). The glossary's `rescale_direction`
   (prose) and `docs/aligned_padded_frame.md:153-160` ("a third element", in fact the fourth; and the keyword
   optional) are text for K6 or P19 by the rule of earlier slices (definitional lines in the slice, narrative in P19).
2. **The released protocol of the member.** The plan's bullet (§4.3) does not say that it withdraws a documented
   promise of 2026.5.0 ("so a member without it keeps working"); three tests pin that promise (`test_padded_start.py`,
   the custom members `:736-779` and `test_a_member_without_timing`). By the arc's rule a released call form keeps
   running or its change is listed: this one must be listed (P19's upgrade note) and its refusal designed.
3. **"A single array refused, naming `unpack_vectors`"**: since decision 134 a `PackedVectors` is told its own
   `.unpack()` (`packing._ragged_refusal_end`); the test line should cover both. And the rule reaches the sample and
   the scales of both kinds (they are per-mode objects of the apply kind too), not only the probe data.
4. **The plan's tests say nothing of structure.** The split is justified by G3's criterion (the computation **or the
   structural check** depends on the kind), and K1's siblings check their data's jet axes exactly
   (`_read_jet_axes`). Today's K6 functions check nothing but `kind` and `order`, and run silently on many wrong
   inputs (§2). Whether the new ones check is the design's main open choice (§4, Q2, Q3).
5. The plan places `fitting.rescale_coordinates` at `fitting.py:110` and the backend rows at their old lines: the
   functions are where the plan says, the lines moved. The plan's §4.4 claim "the translation calls none of the
   helpers K6 renames" holds (no call in `t3toolbox/optimizers.py`).

---

## 2. Today's verdicts (`reviewer_tools/k6_today.py record`; record `records_533168b7/today_533168b7.txt`)

658 rows: every K6 function by kind, at `order = ()`, `(2,)`, `(1, 2)`, given a tuple, a list, a packed array, a
`PackedVectors`, one mode's array, a number, integer, float32 and jax data, a wrong count, a missing or wrong jet
axis, a wrong edge, scales of each wrong form; plus `check_coordinate_scales` (12 forms), the three unscale entries
(5 forms each), and the carried refusals (the probe and apply metrics, the dual-jet pair, the preparation of
derivative data, `affine_jet`, `equalizing_weight`, `index_to_one_hot`, each given a `PackedVectors`). Today: 196 run,
165 raise, 297 `GONE` (the `.new` rows: the plan's new names do not exist yet). The values of every row that runs are
in `scratchpad/k6_reviewer/today_533168b7.npz` (remade on `git archive 533168b7` by the same command: fixed seeds).

**Runs, silently, on a wrong input** (unreleased code, so none is a released silent wrong answer):
- A packed probe array to the jet converters, the block norms, `rescale_direction`: read mode by mode, the padded
  slices returned (`.../probe/packed`, `packed_both`, `packed_y`); the block norms of zero-padded data happen to be
  right, of junk-padded data wrong.
- One mode's array given as probe data at `order = ()`: read as 7 modes (`derivatives_to_taylor/o/probe/one_mode_array`:
  7 arrays of `(4,)`).
- An apply `y` given as a tuple: the tuple becomes a leading axis read as a jet axis (`o2/apply/tuple`: `(3, 3, 7)`);
  a number: broadcast into the jet axes (`o2/apply/number`: shape `(3,)`); a jet axis of size 1 where 3 is due:
  broadcast by the factorials (`o2/apply/F_too_small`: `(3, 7)`) -- the arc's first trap.
- An apply `PackedVectors` at `order = ()`: an **object-dtype** 0-d array returned (`derivatives_to_taylor`,
  `taylor_to_derivatives`, and `prepare_apply_derivative_data((), PV)`, a K1 function).
- The block norms of data missing a jet axis (`o2/apply/missing_F`: norms of shape `W`), of a size-1 jet axis
  (`(1,)`), of probe data without the edge.
- `rescale_direction`: `y` with 2 modes against a sample of 3 (returns both, unequal counts); apply `y` missing its jet
  axis (`o2/apply/y_missing_F`: the factors land on `W`); a sample without jet axes (`o2/probe/sample_no_jet`: the
  sample's `W` axis scaled as if it were a jet axis).
- `rescale_coordinates` (backend): scales short, of length 1, or numbers (documented); **`y` short or the sample
  short** (`zip` truncates: 5 arrays returned; not documented); the frontend's catches the scales and the sample short
  but **not `y` short** (`fitting.rescale_coordinates/o/probe/y_short`: runs).
- `t3_unscale_coordinates`: scales short or of length 1 (documented).

**Raises, without naming the fix** (raw numpy or Python words): every `PackedVectors` to a K6 function ("has no
len()", "is not iterable", "unsupported operand"); a packed sample or packed scales to `rescale_coordinates`
("operands could not be broadcast"); the frontend's with a packed sample blames the scales ("scales[0] has shape (4,);
expected (N_0,) = (6,)", the widths read off padded slices); `t3_unscale_coordinates` given a uniform `x` ("too many
values to unpack"); `apply_data_metric`, `entries_data_metric`, `apply_jet_to_dual_jet` given a `PackedVectors` at
`()` (`float()` argument), `probe_data_metric` given one ("r has shape ()"); `affine_jet` and `equalizing_weight`
given one.

**`check_coordinate_scales` today:** a `ValueError` in all 10 refusing rows; by the exception rule (decision 85 (c))
six of them are a wrong container and should be a `TypeError` (a packed array, a `PackedVectors`, a number, a dict, a
generator, a member that is a list) and four a `ValueError` (a short count, a length of 1, a 2-d member, a number as
a member, which is a 0-d array). The two frontend methods and `fitting.rescale_coordinates` pass its refusals on.

**The member today** (`reviewer_tools/k6_member.py`; values `scratchpad/k6_reviewer/member_533168b7.npz`): both
library members return 3 elements with `timing=False`, 4 with `timing=True` (the fourth a tuple of floats), from the
old point and from the zero tensor; the optimizers' call site always yields 4, and runs the three custom members of
the released protocol (`_FixedSignatureMember`, `_KwargsMember` returning no centers, `_UnreadableMember`) with
`timing` False and True, seconds `None`.

---

## 3. What I will hold the design to

- **G3 on each new function:** one operation, one return type: the probe functions take and return a tuple (a list
  accepted), the apply ones one array; the private array-level core shared (§1.4 of the plan: offset 0 for both,
  since a ragged probe array leads with its jet axes); no `kind` argument left in a public helper; `typ.Any` gone where
  the kind fixes the type (today 18 `typ.Any`s in these six signatures, by an `ast` count of their heads; the handover lists what remains, each with
  its reason). No alias for a plain union.
- **G2, liberal in:** none of these is a uniform function, so the question is only that nothing packed reaches them
  silently; `ut3_unscale_coordinates` is untouched (and the design should say so).
- **The razor:** a backend user preparing data needs nothing from the frontend. The two frontend rescale functions
  must earn their place (the check of the scales) or be re-exports.
- **Refusals:** each by the exception rule, with its exact words written before the code (a table, as K3 to K5 did),
  its named fix run on the refused input and giving the right answer (`unpack_vectors(packed, mode_sizes)`,
  `.unpack()`, `np.broadcast_to`, `tuple(...)`); the order of the checks stated (the container before the shape).
- **Names** by `docs/naming_conventions.md` (kind first, as K1's); the frontend re-exports under the same names.
- **Nothing released removed silently:** the member's protocol listed for P19, with its refusal; nothing else K6
  touches was released (to be confirmed name by name against `v2026.5.0`).
- **Texts true of a prototype:** every docstring and the two modules' docstrings (today `jets.py:25-35` describes
  `kind`, which K6 removes from every public function of `jets`), `fitting.py`'s module docstring, the unscale
  methods' references to `fitting.rescale_coordinates`, the Geometry protocol text (`backend/optimizers.py:119-128`,
  `:2210`), each run on the prototype, the doctests pasted from a run.
- **Tests able to fail:** a mutant per new function and per refusal (§4.5 below), each killed by the slice's tests, not
  only by my tools; the battery's comparison bitwise over all of `k6_today.py`'s legal rows.
- **The list for P19:** the member's protocol; the pages' narrative; the glossary's `rescale_direction`; the upgrade
  note's line for anyone who used the branch's names (none released: say so).

---

## 4. The questions I expect the design to answer, with my first answers

**Q1. The signatures.** `probe_derivatives_to_taylor(order, jets)`, `apply_...(order, jets)` and the `taylor_to_`
pair; `probe_data_block_norms(order, y)`, `apply_data_block_norms(order, y)`, `entries_data_block_norms(y)`;
`probe_rescale_direction(order, sample, y, length)`, `apply_...`; `probe_rescale_coordinates(order, sample, y,
scales)`, `apply_...`. *My answer:* yes, with the parameters kept by name and order (no call form changes beyond the
name and the dropped `kind`), and `apply_rescale_coordinates` keeping `y` and returning it as given (the operation is
on a dataset; a caller's pipeline stays one shape for both kinds; the frontend doctest's `y_rescaled is y` stays true).
But then `order` must do something in `apply_rescale_coordinates`, which today only validates it: it does if the
function checks `y`'s jet axes (Q2); otherwise the argument is dead and should go.

**Q2. Structural checks in the new functions.** *My answer: yes, the ones the kind makes possible, by the readers K1's
siblings already use,* because G3 split them on exactly that ground and because each is a silent misread today (§2):
the container (a probe object, a sample, the scales: a tuple or a list, else a `TypeError` through
`packing._ragged_refusal_end`; an apply `y`: one array, a tuple a `TypeError`); the count (`len(y) == len(sample)`
where both are given, `d >= 1`); `y`'s jet axes `F` exactly and, for probe, an edge (`_read_jet_axes`); a sample
member with at least `m` jet axes and an edge; for the probe rescalings `y[i]`'s edge equal to `sample[i]`'s. On legal
inputs nothing changes (bitwise). These are new refusals on unreleased functions. If the design declines them, it
should say why each silent case of §2 is acceptable.

**Q3. The scales in the backend.** Today the backend's `rescale_coordinates` documents and tests that it does not
check the scales ("checkers, not guarantees": `test_the_backend_functions_do_not_check_scales`,
`tests/test_data_preparation.py:388`), and the frontend's exists to check them. *My answer:* keep that division (it
is what gives the plan's "in both tiers" its point), but the count of the scales against the sample is a container
check of the function's own arguments, of the kind Q2 adds, and the silent dropping of a mode by `zip` is the same
defect for `scales`, `y` and the sample; I would refuse a count mismatch in the backend and leave the widths to
`check_coordinate_scales`. This changes one pinned test, so it is **for the orchestrator** if the design takes it.
Either way the frontend twins must also check `y`'s count, which they miss today.

**Q4. The old names.** *My answer:* deleted in K6, no alias (none was released); the six examples and two page
doctests converted in K6 by name only; the test call sites converted, the variable-kind ones by a dispatch at the
call site; the private helpers deleted with their last caller (`_kind_and_order` and `_require_kind`, imported by
`data_preparation` and by the frontend, `fitting.py:553`; `_of_type_of_z` if `_scale_slots` goes to an array-level
core). A test that checks the refusal of the `'entries'` kind by a rescaling (`tests/test_data_preparation.py:255`,
`:490`) loses its subject and goes, said so.

**Q5. How the slice is proven.** *My answer:* a battery (new on the build against old on the base, bitwise, every
legal row of `k6_today.py` or the implementer's own equivalent), and the tests converted with their independent
oracles; the refusal table run with each named fix; the member's three elements bitwise. Built as step scripts, the
tests first where the call form changes (K3's part T), which here is nearly every test: probably two parts (T: the
tests on today's library, made possible only if the new names exist first, so perhaps one part with the battery as
the safety net instead; the design should say which and why).

**Q6. `check_coordinate_scales`.** *My answer:* a `TypeError` for a wrong container (the scales or a member), naming
`.unpack()` for a `PackedVectors` and `unpack_vectors` for an array (with the mode sizes it needs: `shape` is its own
argument, so the fix can be written in full); a `ValueError` for a count or a shape; the `Raises` sections of the
frontend methods and functions that pass it on updated; its doctests keep their `ValueError` rows.

**Q7. The member.** *My answer:* both members always return `(frame, centers, movements, seconds)`, `seconds` `None`
unless `timing` (and `None` under the uniform whole-loop jit); one return annotation, not a `Union`; the call site
passes `timing=timing` always and reads four, refusing another length with a message that names the protocol (a
`ValueError`: structural); `import inspect` leaves `backend/optimizers.py` if nothing else uses it (today only
`:1088`). A member that does not take `timing` then meets Python's own `TypeError` ("unexpected keyword argument
'timing'"), whose words name the keyword: acceptable, and better than catching a `TypeError` around a user's call.
The three released-form test members become refusal tests. **For the orchestrator:** the plan's bullet withdraws a
documented promise of 2026.5.0; I read it as intended (G3; a niche: a custom manifold geometry with its own alignment)
but it is a released change, to be confirmed and listed.

**Q8. The carried `PackedVectors` refusals.** *My answer:* every public helper of `jets` and `data_preparation` that
takes a per-mode or a data object, through one ending: ragged-only ones `packing._ragged_refusal_end` (`.unpack()`);
the parametric ones (`probe_data_metric`, `affine_jet`) told both fixes (`.array` for the packed form, `.unpack()` for
the ragged); the apply and entries ones the words of the uniform frontend's "one array (it has no mode axis); got a
PackedVectors" (`uniform_tucker_tensor_train.py:392`). `equalizing_weight` takes block norms, not a per-mode object:
leave it. `t3_unscale_coordinates` given packed scales or a uniform `x`: not a K6 row; a refusal naming
`unpack_vectors` / `ut3_unscale_coordinates` would match its uniform twin (which refuses the ragged form already):
**for the orchestrator**, a small widening I would take.

**Q9. The dead nested copy.** *My answer:* delete it (and its duplicated banner) in K6; the evidence is a scan (no
reference) and the engine's tests unchanged; nothing to test.

**Q10. The frontend twins.** *My answer:* `fitting.probe_rescale_coordinates` and `fitting.apply_rescale_coordinates`,
each checking the scales against the sample's widths (as today) and the count of `y`, then calling its backend twin;
given a `PackedVectors` sample, the refusal names `.unpack()` before any width is read (today it blames the scales).
No uniform twin of any K6 function (the plan: prepare ragged, pack once).

**Q11. The integer dtype at `order = ()`.** *My answer:* kept as it is (moves, does not change), and recorded for the
backlog: integer data come back integer from the converters at `()` and float at a jet shape.

### 4.5 The mutants I will run on the build (each must be killed by the slice's own tests)

M1 the probe converter divides where it should multiply (and the reverse); M2 the factorial of slot `k` taken as
`(k+1)!`; M3 only the first jet variable converted at `(1, 2)`; M4 the apply converter accepting a tuple; M5 a
probe function accepting one array (the refusal removed); M6 the refusal naming the wrong fix (the fix's call fails);
M7 the probe block norms reducing over the jet axes too; M8 the entries block norm returning shape `(1,)`; M9 the
probe block norms not stacked (a tuple); M10 `rescale_direction` scaling the sample and not `y` (and the reverse);
M11 the probe rescaling multiplying `y` instead of dividing; M12 the apply rescaling dividing `y` as probe does; M13
the frontend twin's scales check removed, and reading the widths off `y` instead of the sample; M14 the dtype rule
lost (a float32 input returned float64); M15 `check_coordinate_scales` back to a `ValueError` for a container; M16 the
ragged member returning three elements with `timing=False`; M17 the call site passing `timing` only when true; M18
`seconds` not `None` with `timing=False`; M19 a member's length check removed (a three-element member then fails on
unpacking with numpy's or Python's words).

---

## 5. My tools (`k6/reviewer_tools/`; run with `PYTHONPATH=<tree> /home/nick/miniconda3/envs/t3toolbox/bin/python -B`)

- `k6_today.py record OUT` / `compare OLD NEW`: the 658 rows above; on a tree after K6 the old names are `GONE` and the
  same inputs reach the plan's new names (`NEW` table: the plan's names; if the design names them otherwise, the table
  is one edit), so `compare base build` pairs each old value with its new one, bitwise and by dtype.
- `k6_member.py [OUT.npz]` (`PYTHONPATH=<tree>:<tree>/tests:<tree>/tests/backend`, run from the tree): the member and
  the call site, both layers, timing False and True, the three custom members; the values of the first three
  elements.
- `k6_scan.py ROOT [--detail]`: every reference to the names K6 changes, by place (lib, lib doctest, test, example,
  page, page doctest, the other session's `docs/howdoi/`: none there today) and by the kind literal of the call. Coarse
  on `ref` (a role, an import, prose); its call counts are the ones in §1.1.
- Records: `records_533168b7/` (the verdict table and the scan); the `.npz` value records in scratch, remade by the
  same commands on `git archive 533168b7`.
