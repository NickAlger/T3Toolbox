# K5 reviewer's prenotes: my own first look, before the design note

Reviewer (Claude), 2026-12-03, 15:45 to 17:00 CT, on `graded-messages` at `b7f54141` (the library is `614676f9`'s, K4;
the tree clean but for the maintainer's untracked files and the other session's `dev/validator/`). Written before the
implementer's `K5_DESIGN_NOTE.md` exists, so that the review is not anchored on it. Every `file:line` is at
`b7f54141`. Nothing in the repository changed but this file and `k5/reviewer_tools/`. Scratch:
`scratchpad/k5_reviewer/` (`v265/` = `git archive v2026.5.0 t3toolbox`; `sel/` = my selection prototype, below;
`out/` the records; `wit/` the witness's).

**Read.** `K_BRIEF.md`, `BRIEF.md`; `CLAUDE.md`; `PACKING_PLAN.md` whole, closely §1, §3, §5, §6, §7 K5 to K7, §8;
`PACKING_PLAN_NOTES.md` §3e, §7 to §9; `K_ORCHESTRATOR_HANDOFF.md` §0; `LOG.md` from "The packing sub-arc starts";
`K_ARC_DECISIONS.md` (the K5 entries, closely 11, 18, 43, 64, 85 to 94, 96, 97, 106, 116 to 118, 133 to 140);
`K_REVIEWER_CARRYOVER.md` (the lessons; the K4 sections); `K4_partR_HANDOVER.md` §6, §7; `k4/REVIEWER_PRENOTES.md`
(the form); `packing_audit/critic_experiments/e2c_compiled.py` (the model of my program-size tool). The design pages
the brief lists I know from `CLAUDE.md`'s summaries (the equivalence contract, the masks, the jit recipe, the testing
strategy's "dense-vs-ragged is not enough": exact output masks and garbage-padded inputs).

**Traced** (down to the steps):
- `UniformTuckerTensorTrain.probe` (`uniform_tucker_tensor_train.py:835`) -> `_require_packed` (`:330`) ->
  `ut3_sampling.ut3_probe` (`ut3_sampling.py:67`: `is_packed`, the engine, the mirror's `unpack_vectors`) ->
  `sampling_variables` (`sampling_variables.py:1885`: `_closure_facts`, the uniform branch `:2106-2118`
  (`_uniform_index`, `pack_if_ragged`), `_read_setting` `:1078`, `_check_stacks` `:1122`, `_check_y` /
  `_check_full_weight` / `_check_block_weight` `:1232-1310`, the packing of `y` and the full weight `:2135-2137`, the
  cast `:2155-2161`, the masking `:2162-2172` (`_masked` `:1570`, `_mask_variable` `:1592`, `_UNIFORM_MASKS`
  `:1538`), `_run` `:1468` (the start values times the bond mask `:1496-1498`), the exit masking `:2185-2187`, the
  `'w'` echo `:2184`) -> `sampling_steps` (the whole steps `:914-1129`: `_modes`, `_with_K`, `_weighted_sum`,
  `w_tilde_step`, `r_step`, `f_step`, `r_block_sumsq_step`, `close_step`; the entries steps `xi_gather_step`,
  `w_one_hot_step` `:848` (`packing.unpack_index`, a per-mode `index_to_one_hot`, `stack`), `V_scatter_step`).
- `UniformTuckerTensorTrain.unscale_coordinates` (`:598`) -> `data_preparation.ut3_unscale_coordinates` (`:566`:
  `pack_if_ragged`, the cast, then the multiply by the mode mask `:644`; the rank padding and the TT supercore pass
  through).
- `UT3Tangent.probe` (`uniform_manifold.py:584`) -> `utv_sampling.utv_probe` (`:38`, the mirror) and
  `utv_probe_transpose` (`:114`: `pack_if_ragged(c)`, the engine, `_remasked_transpose_output` `:100`, a multiply by
  `ufv_apply_variations_masks`).
- Fitting on a uniform frame: `LeastSquaresOracle.query` (`backend/fitting.py:643`) -> the engine, and
  `_y_metric_y_terms` (`:419`: the check, `pack_if_ragged`, `_selected` `:510`, already selection) for
  `y_block_sumsq` and `f_resolution`; `uniform_fitting.pack_batch` (`:65`, `pack_sample` `:40`, `pack_if_ragged`).
- `TuckerTensorTrain.probe` and `t3svd` for the style (in earlier slices' reading; not retraced in full here).
- 2026.5.0: `ut3_sampling`, `utv_sampling`, `ut3_operations.{pack_vectors, unpack_vectors, is_packed,
  pack_if_ragged}`, `uniform_fitting.pack_sample`, by `__all__` and signature (`scratchpad/k5_reviewer/v265/`).

---

## 1. What K5 touches, by scan (`reviewer_tools/k5_scan.py ROOT [--detail]`; records `out/scan_head*.txt`)

An `ast` scan of `t3toolbox/`, `tests/`, `examples/`, every docstring's `>>>` code and the pages' `>>>` lines.

**A. The names K5 deletes, every reference** (library code / tests / doctests; pages and examples: none):
- `pack_if_ragged`: 12 library (`sampling_variables.py:2118`, `:2136`, `:2137`; `ut3_sampling.py:208`, `:265`;
  `utv_sampling.py:128`; `fitting.py:484`, `:485`; `uniform_fitting.py:62`, `:147`, `:148`;
  `data_preparation.py:641`), 5 tests (`test_sampling_uniform.py:127`, `:149`, `:331`, `:349`;
  `backend/test_uniform_curvature.py:546`).
- `is_packed`: 4 library (`ut3_operations.py:147`; `ut3_sampling.py:77`, `:187`; `utv_sampling.py:50`), 2 tests
  (`_derivative_data.py:38`, `test_least_squares_oracle.py:314`).
- `pack_sample`: 2 library (`uniform_fitting.py:113`, `:144`), 1 doctest (`uniform_fitting.py:47`), 3 tests
  (`backend/test_uniform_fitting.py:358`, `:364`, `:374`).
- `pack_data`: none (gone in K1).
- **The re-export** `ut3_operations.pack_vectors` / `unpack_vectors`: 6 library sites by attribute, **3 of them in
  the frontend** (`t3toolbox/optimizers.py:230`, `:282`, `:308`, the translation: K5 must repoint them to
  `packing`), 3 in the backend twins (the mirror); tests: 7 `from ...ut3_operations import pack_vectors` imports
  (`test_data_metric.py` x3, `test_jets.py` x2, `test_optimizers_frontend.py:1588`, `test_oracle_data_space.py:49`), 7
  attribute uses (`test_frontend_sampling.py:132`, `test_sampling_functions.py:503`, `test_sampling_uniform.py` x4),
  and **two pins of the re-export itself** (`test_packing.py:766-767`, `assertIs(packing.pack_vectors,
  ut3_operations.pack_vectors)`), which K5 turns into tests of its absence or deletes.

**B. Reads of a container's type** in the sampling and fitting backend: 92 sites in 27 (file, kind) keys (12
`isinstance(_, (tuple, list))` in `sampling_variables.py`, 8 in `fitting.py`, 8 in `jets.py`; `is_ndarray` 3 + 4 in the
engine and the steps; `is_packed` 3; `_form` 18 across `packing`, `fitting`, `jets`, the engine). (The plan's 93 was
measured before K0 on another set of files; mine includes `jets`, `packing`, `optimizers`, `geometry`.) Each is a form
reader, a refusal, or a step's branch on the layout (`sampling_steps.py:867`, `:1054`, `:1070`, `:1088`), which K5
keeps or folds.

**C. Packing and unpacking inside the backend:** 20 sites; the mirror is exactly `ut3_sampling.py:79`, `:190`,
`utv_sampling.py:53` (unpack on the way out) and `ut3_sampling.py:208`, `:265`, `utv_sampling.py:128` (pack `c` on
the way in); the engine's three `pack_if_ragged`; the steps' `unpack_index` (`sampling_steps.py:865`, the one-hot
vectors on uniform: §6's second row).

**D. Masking and reductions:** the engine masks by a product in one helper (`_masked`, `x * total`, `:1589`), reached
for the inputs (`:2170`), the held variables and the outputs (`_mask_variable`, `:2172`, `:2186`); the start values
are a product of host constants (`:1498`, finite: no junk there). Outside the engine: `utv_sampling.py:110`
(`ufv_apply_variations_masks`, a multiply, on the engine's output), `data_preparation.py:644` (a multiply after the
cast), `fitting.py:519` (`_selected`, already selection). The reductions junk can reach: `close_step`'s sum over the
end bond (`sampling_steps.py:1012`), `_weighted_sum` / `r_block_sumsq_step` (`:982`, `:1126`), `V_scatter_step`'s
`add.at` (`:899`, `:901`), and every contraction over a padded rank or mode axis.

**E. Per-mode loops and shape reads by iteration** (the plan's §6; `--detail` lists them): `_modes` (3 callers:
`_weighted_sum`, `w_tilde_step`, `r_block_sumsq_step`), `r_step`'s ragged branch, `w_one_hot_step` (unpack, map,
stack); the shape reads on uniform: `_read_setting` (`for w in sample`, `for B in D`, `for G in U`, `_bonds`),
`_check_stacks` (`for i, core in enumerate(cores)` over every supercore, `for i, w in enumerate(sample)`),
`_data_space_arrays` (`value[i] for i in range(d)`) with `_check_y` / `_check_full_weight` per mode. Measured in the
traced program (§5): +22 jaxpr equations per mode on every uniform path, the per-site ones included.

**F. Who hands the uniform backend a ragged object today** (`reviewer_tools/k5_ragged_witness.py`, a pytest plugin
recording every call of the engine on a uniform frame with a per-mode argument in a tuple or a list, every twin given
a ragged argument or a ragged object, every call of a name K5 deletes, with the first caller outside the backend):
see §8 (run on the test files that reach the uniform backend; the whole suite is for the build's first long run).

## 2. The junk matrix on today's tree (`reviewer_tools/k5_junk_matrix.py`; records `out/jm_engine.*`, `out/jm_twins.*`)

**What it does.** k5_common builds a case (`shape (4, 5, 6)`, Tucker ranks `(2, 3, 2)`, TT ranks `(1, 2, 2, 1)`, padded
to `N = 7` and every rank to 4, `W = (3,)`, jets along a line `order (1,)`) and every uniform input from its ragged
twin by **my own** zero padding (`np.pad`, `np.stack`; checked equal to the library's on the frame and the point), so
the real region of every input and output is the prefix of the ragged array's shape, known without the engine's
masks. Sanity first: the clean uniform call against the ragged call, per element on the real modes (28 rows, all
equal; every output's padding exactly zero). Then one input at a time, junk (`1e3`, `inf`, `nan`) in all its padding
and in the padding of each trailing axis on its own; every output judged on its real part against the clean uniform
call (`ok` value-equal, `rnd` close, `CHG`, `NF` non-finite) and on its padding (`z` exactly zero, `NZ`, `NF`).
Blocks: the engine (3 kinds x 2 call types, every public name wanted at once, every input given: the stores, the
sample, `y`, the full weight, `V`, `H`, `D_dot`, `L_dot`, `Vc`); each held variable (all 37/31/... holdable names);
the 19 twins against their ragged twins; the oracle's `query` on a uniform frame (`f, g, JtJp, Jp_norm_sq, Kp, Jp, r,
r_block_sumsq, y_block_sumsq, f_resolution`, three kinds); `ut3_unscale_coordinates`; and a "cast" block: `1e200` in
the padding of a float64 input of an otherwise float32 call (decision 43). 1,857 rows, 60 s.

**Today (K4's tree):**

| block | rows | clean | not clean |
|---|---|---|---|
| engine | 444 | 150 | 294: finite junk only the `'w'` echo (8 rows, `ok/NZ`); `inf`/`nan` in every input but the entries kind's mode-edge padding of `D`, `V`, `D_dot` (never gathered) |
| held | 444 | 148 | 296: `inf`/`nan` in any held variable's padding: its own padding `NF` (masked by a product), and the real part of every name that reads it `NF` |
| cast | 8 | 0 | 8: `1e200` in a float64 sample, `y` or full weight of a float32 call: cast to `inf`, then `0 * inf` |
| twins | 822 | 292 | 530: finite junk clean; `inf`/`nan` `NF` in 262 rows (real part, most padding too), `ok/NF` in 6 |
| oracle | 84 | 28 | 56: finite junk clean; `inf`/`nan` reach `f`, `g`, `Kp`, ... through the engine (the oracle's own two sums select and stay finite) |
| unscale | 27 | 3 | 24: finite junk in the Tucker supercore's rank padding and the whole TT supercore returned as given (`ok/NZ`); `inf`/`nan` there `ok/NF` |

So the bar K5 will be held to is every cell `ok/z` (or `rnd/z` where a reduction is regrouped and named), including
the `'w'` echo, the held variables, the cast block and `ut3_unscale_coordinates`' two outputs.

**A prototype of the plan's masking (`scratchpad/k5_reviewer/sel/`, about 15 lines in the engine):** `_masked` by
selection (`where(total, x, zeros((), x.dtype))`, jnp for a jax array), applied to the inputs and held variables
**before** the cast; nothing else changed. On the same matrix: engine 420 / 444 (the 24 left are the `'w'` echo),
held 444 / 444, twins 822 / 822, oracle 84 / 84, cast 4 / 8 (the four left are the `'w'` echo, returned as given in
float64), unscale unchanged. Values on clean inputs against today (`k5_values.py`, 550 arrays, two seeds): 538
bitwise, **12 equal values differing only in signed zeros** (`nu_tilde`, `nu_L_tilde` of apply and entries), none
rounding, none different: the critic's E7 again, on today's tree.

**What this says about "selection against the multiply"** (my brief's question 1): on this configuration, selecting
every input on entry suffices; no intermediate re-creates junk. The reason is an induction: every step is a
contraction, a sum, a difference or a product of its operands (no `exp`, no division, no constant added), so an
intermediate whose every operand is zero in the padded slots of the axes it contracts or keeps is zero there too; the
start values are host constants times the bond mask (finite); the weights multiply `r`, which is zero in the padding.
The `0 * inf` of today arises only where the multiply meets junk: on entry (inputs and held variables) and in the
cast before it. What the matrix does not yet cover, and K5's tests must (I will extend the tool for the build review):
a stack `C` with **heterogeneous masks** (a stacked uniform object whose ranks differ by element: the masks carry
`C`), a stack of directions `K`, TT tails (end bonds larger than one: `close_step` sums the end bond), `N` larger than
`max(N_i)`, `sum_over_samples=False`, jet sizes that differ by mode (the sample's zero-filled jet slots are data, not
padding), and `jit`.

## 3. Where the plan's K5 does not fit today's tree, or leaves a choice open

1. **The `'w'` echo** is returned as given today (`:2184`) and the plan says it is masked on exit. Open: **in which
   dtype?** Today a float64 sample in a float32 call comes back float64. Masked by selection it can stay "as given"
   (its own dtype) or be cast to the result dtype like every other output. I lean to its own dtype (the echo is the
   caller's object, the engine does not compute it), but the design should say and pin it.
2. **`ut3_unscale_coordinates`, "masks its output with the masks it holds":** the Tucker supercore by the point's
   rank and mode masks, by selection before the multiply (today a multiply by the mode mask after the cast, the rank
   padding passing through). **And the TT supercore**, returned as given today: under G2 "every output's padding
   exactly zero, the echoes of inputs included" it is masked too. The design should say so (the matrix's `G` rows).
3. **The engine's second statement of the shape rule.** K1 left the engine's `_check_y` / `_check_full_weight` /
   `_check_block_weight` as a second statement of the rule beside `packing._check_against_z` and the block weight's
   reader (decisions 64, 85(b): "the engine's statement and the block weight's pair remain for K5"). K5 rewrites the
   engine's reading of the forms: the design should end the duplicate or say why not.
4. **The remaining container refusals change type** (decision 97: "the engine's remaining container refusals keep
   their type until K5"): today a held variable in a tuple on a uniform frame is a `ValueError` ("the held z has
   shape tuple"), a direction or `Vc` given as a tuple of `d` cores a `ValueError` about core sizes; by the layer's
   rule (decision 85(c)) each is a `TypeError`. And a tuple of `d` cores **already at the padded sizes** is accepted
   today as if it were the supercore (numpy reads the tuple): K5 refuses it (my rows E12 to E15).
5. **The twins fix their layer** (§1.5) but none checks it today: `ut3_apply`, `ut3_entries`, the apply and entries
   tangents, transposes and Hessians, `utv_apply` and `utv_entries` run the ragged path on a ragged object and return
   ragged numbers; the probe ones fail with an `IndexError` or `AttributeError` (my rows T-*). `_require_layout`
   exists (`sampling_variables.py:1837`) and the ragged side uses it. `ut3_full_sum` has no ragged twin of that name:
   what its refusal names is open.
6. **What the refusals name for a backend user.** "A sequence raises, naming the packer": `packing.pack_vectors(ww,
   N=..., len_P=len(order))`. The width: the frame's padded `N`, for which a backend user holding a frame has no
   function (decision 91; K4's O6, "recommend K5"). The engine knows `N` at the refusal, so its message can state the
   number; a user's program still needs it from the frame (`frame[0].shape[-1]` today). A public
   `frame_padded_width(frame)` beside `frame_shape` and `frame_stack_shape` is a public name the plan does not have:
   **for the orchestrator.** My recommendation: add it (one line, the same family, documented like its two siblings),
   and have every packed-only refusal name `pack_vectors(..., N=frame_padded_width(frame), len_P=len(order))`.
7. **The oracle's own sums on a uniform frame** (`_y_metric_y_terms`) pack a ragged `y` today. K5 refuses it there
   too, in the engine's words, since `y_block_sumsq` alone never reaches the engine (my row Q2). One object checked on
   two paths (the oracle's and the engine's) when both are asked: K1 accepted that; the design should not add a third.
8. **`pack_batch`** stays (the backend's packer of a ragged batch) but loses `pack_sample` and `pack_if_ragged`, the
   two places where it keeps a packed member "as it is". With `pack_if_ragged` gone, what does a batch with one
   member packed and another ragged meet (no mixing: refuse), and an already packed batch (refuse, as the frontend's
   `pack()` does, or return it)? And K4's leftover: a probe batch with no sample at `N=None` raises a raw
   `IndexError` (my row P1).
9. **The §6 single operations change some values to rounding.** One reduction over the packed `r` instead of
   per-mode sums added is a regrouped sum: the probe kind's `f` and `Jp_norm_sq` on the uniform layer (and what reads
   them: `f_resolution`, the optimizers' paths), perhaps `r_block_sumsq` (per block the summed axes are the same, but
   numpy's pairwise order over a strided slice may differ); `w_tilde`, and so `g`, `JtJp`, `Kp`, are elementwise and
   should stay bitwise. The plan's "equal values, not equal bytes" then has a rounding class: the design should list
   the keys it expects there, so that the comparison is not loosened wholesale.
10. **The program-size gate's points** (§5): `W = (3,)` is a poor point, like `d = 1, 2`.
11. **The hygiene control's three patch points** (`test_sampling_uniform.py:457-471`: `_mask_variable`,
    `_UNIFORM_MASKS`; and `ufv_apply_variations_masks`) must follow K5's masking points (carried since K0), and
    `TestKpAtTTSlack`'s apply and entries cases are added first, against the engine before the masking changes
    (decision 11).
12. **The scan floors** (decision 18): the call-site floor (`> 90`, 113 at K0) is the one the removal of the per-mode
    loops may reach.
13. **Texts:** the backend's "MIRRORS ww", "; or packed" and the `Vectors` alias (`ut3_sampling.py:41`,
    `utv_sampling.py:26`; K4's text scan: 27 EITHER and 7 MIRROR lines, all in the backend) are K5's; the engine's
    module docstring's "The uniform layout" paragraph (`:317-337`: "The sample is packed (`pack_if_ragged`...)", "a
    `'w'` the caller passed (returned as given...)", "masks ... by a product" in effect); `ut3_operations`' module
    docstring (`:7-10`, "the packing seam ... packedness-mirror convention"); the oracle's class text "what the
    engine computes ... the engine masks, by a product" (`fitting.py:590-591`).

## 4. The backend user's contract after K5 (question 3), and the released names (question 4)

After K5 every uniform backend function takes the packed form only; a tuple or a list where a per-mode object is due
is a `TypeError` naming the packer (and its `N` and `len_P`), the entries index naming `pack_index`, a ragged object
given to a twin a `TypeError` naming the ragged twin; a `PackedVectors` given to the backend (recognised by name, as
K4's `_ragged_refusal_end` does) names its `.array`. One check per object per path. The frontend stops nothing more
(K4 already hands `.array`); the translation's three `ut3_operations.unpack_vectors` become `packing.unpack_vectors`.

**Released rows** (`reviewer_tools/k5_released.py`, records `out/rel_v265.json`, `out/rel_head.json`; run on
`git archive v2026.5.0` and today):

| 2026.5.0 call | 2026.5.0 | today | after K5 (expected) |
|---|---|---|---|
| `ut3_operations.pack_vectors(ragged, 7)`, `unpack_vectors(packed, shape)` | runs | same numbers | `AttributeError` (moved to `packing` in K2; P19's upgrade note, decision 87) |
| `ut3_operations.is_packed`, `pack_if_ragged(ragged, 7)`, `pack_if_ragged(packed)` | runs | same | `AttributeError` |
| `uniform_fitting.pack_sample('probe', ww, 7)` | runs | `TypeError` (K1's signature) | `AttributeError` |
| `ut3_entries(data, index array)` | runs | same numbers | same numbers |
| `ut3_entries(data, tuple(index))`, `(data, index.tolist())` | runs | same numbers | `TypeError` naming `pack_index` |
| `ut3_full_sum(data)` | runs | same | same |
| `ut3_apply(data, ww ragged)` | runs | same numbers | `TypeError` naming `pack_vectors` |
| `ut3_apply(data, packed)` | runs | same | same |
| `ut3_probe(ww, data)`, `ut3_probe_corewise_transpose(c, ww, data)`, the other vectors-first forms | runs | refused already (P12/K0 orders) | refused |

**Found while building this table: a released silent wrong answer, closed by K5's refusal.** In 2026.5.0 and today the
uniform backend packs a ragged sample **without reading its widths against the tensor's mode sizes**: `ut3_apply(data,
ww)` with `ww` of widths `(7, 7, 7)` for a tensor of shape `(4, 5, 6)` padded to `N = 7` runs and silently drops the
coordinates beyond each `N_i` (the engine masks the sample's padding by the tensor's shape); widths below `N_i` are read
as zeros. The ragged layer refuses both (its engine checks `N_i` against `D[i]`). Rows R24 and B3, B4 of
`k5_released.py` (both trees; the digests differ from the true widths' call). K5 closes it by refusing the ragged form
on the uniform layer; **the design must not keep a packing path for ragged input on the uniform backend** (it would
need the width check the plan gives the frontend only). What stays open by design (G1): a **packed** array built for
other mode sizes at the same `N` is accepted by every uniform backend function, before and after K5 (no widths to read;
the frontend closed it in K4 with `PackedVectors`). The design should say it, in the engine's and the twins' texts
("the backend gives checkers: check, pack, sample").

## 5. The program-size gate (question 5; `reviewer_tools/k5_program_size.py`, records `out/progsize_head*.txt`)

The optimized program's instruction count (`jax.jit(f).lower(*args).compile().as_text()`, the critic's regex), the
frame and the data traced, shape and masks closed over; 16 engine paths covering every row of §6 (f, f with both
weights, `r_block_sumsq`, f and g, `Jp` and `Jp_norm_sq`, `JtJp`, `Kp`, the probe echo, the corewise point, apply and
entries, the entries one-hot `w`) and `query` for the three kinds. Today:

| path | d=3 | d=5 | d=7 (W=5) |
|---|---|---|---|
| per-site paths (`xi`, `z`, the probe `w`, apply's and entries' `f, g`, apply's `JtJp`) | equal | equal | equal |
| probe `f` | 462 | | 499 |
| probe `f` with both weights, `r_block_sumsq` | 497 | | 577 |
| probe `f, g` (manifold; corewise) | 1578; 1372 | | 1710; 1504 |
| probe `Jp, Jp_norm_sq`; `JtJp`; `Kp` | 1185; 1975; 3051 | | 1262; 2027; 3103 |
| entries one-hot `w` | 45 | | 85 |
| `query` probe | 1722 | | 1978 |

(d = 3 against 5 at `W = 3` gives the same verdicts: 10 paths grow.) **`W = (3,)` is a poor point:** at `W = 3` every
path, per-site ones included, differs from `W = 5` by 3 to 21 instructions (XLA's choices for small sizes), while
`W = 5, 11, 17` give identical counts. So the gate must use `W >= 5`, as it uses `d >= 3`. **My bar:** equal counts at
`d = 3, 5` (and 7 as a confirmation) at `W = 5`, and equal at `W = 5, 11` at `d = 3` (a per-sample Python loop would
show there), path by path, for the engine and `query`. **What the compiled gate cannot see:** the shape reads by
iteration (§1 E): XLA removes them. In the traced program they are +22 equations per mode on every path (`jax.make_jaxpr`,
recursive count: `xi` 82 -> 126, apply `f, g` 191 -> 235 at d = 3 -> 5). If the plan's rule (§1.6) "on the uniform layout
the engine reads its sizes from the supercores' own shapes" is to be pinned, the traced count is the measure; I will
ask the design whether it gates on it too, or pins the rule otherwise (a static test, or the count with a tolerance
for what legitimately unrolls). Open too: whether the gate runs on the floor's jax (0.4.30), where the absolute
counts differ; equality between two `d` should hold on both.

## 6. The parts (question 6)

- **Tests first, on the unchanged library: possible.** Today's uniform backend accepts packed input everywhere (my
  ACCEPT rows), so a part T that converts every test handing the uniform backend a ragged object (§8's witness lists
  them) to packed is green on today's library, and is compared with today's run by values on the real modes (K4's
  `r4_witness` model), not by bytes. Its exception: the tests whose subject is the conversion itself (the mirror,
  `pack_if_ragged`, `is_packed`, `pack_sample`, the re-export pins), which go with the library part that deletes it.
- **Selection is separable from the refusals:** my prototype changes only `_masked` and the order of the cast, and
  changes no value on clean inputs but 12 signed zeros, and no call form. So a part M (selection everywhere the
  uniform layer masks, before the cast; the `'w'` echo; `ut3_unscale_coordinates`; the junk tests with `inf` and
  `nan`; exact zero padding of every output) can be built and reviewed alone, by the junk matrix and the values
  record (SAME and SIGNED-ZERO only). Then a part R (the refusals, the layer checks of the twins, the deletions and
  the re-export, the texts), by the refusal table and the released rows. The §6 single operations and the gate (a part
  S) are independent of both and are the one part whose values move to rounding; I would build them last or alone, so
  that the rounding class is attributable to them only.

## 7. The risks, ranked, and what I want the design note to answer

1. **Selection that is incomplete in a configuration my matrix does not build** (heterogeneous masks across `C`, `K`,
   tails, `N > max(N_i)`, `sum_over_samples=False`, jets of mode-dependent sizes, `jit`), or a step that makes a
   non-zero from zero padding (a constant added, a division: none today; the design should state the induction and
   its precondition, so that a later step cannot break it silently). *Q: which configurations do the junk tests cover,
   input by input and output by output (every held variable; the `'w'` echo; both call types; all three kinds)?*
2. **The single-operation data-space steps misplacing the block weight** on a packed `r` with `K` and `C` present,
   where sizes coincide (`d == n + 1`, `F` of the size of `W`): left alignment by reshape is easy to get wrong silently.
   *Q: the oracle of those tests (the dense reference, not the ragged engine alone), with coinciding sizes.*
3. **The rounding class used as a loophole.** *Q: the exact list of keys expected to move to rounding, and the
   comparison of everything else as equal values.*
4. **The silent G1 case staying open on the backend** (a packed array for other mode sizes at the same `N`). *Q:
   where the texts state it.*
5. **Refusal coverage:** every per-mode argument of every uniform entry, held variables included, directions and `Vc`,
   with the layer's exception types; the ragged layer's words for a `PackedVectors` reused for the backend's uniform
   side (`.array`). *Q: the table of every refusal with its exact message, written before the code (my
   `k5_refusals.py` has 58 expected refusals and 7 acceptances; on today's tree 11 pass, 54 fail).*
6. **The gate's robustness** (XLA versions, the floor, `W` small). *Q: points, measure (compiled and/or traced), and
   whether it is a test in the suite or a gate script.*
7. **`frame_padded_width` (or not):** a public name, for the orchestrator.
8. **The dtype of the zero under numpy 2 and jax** (`np.zeros((), x.dtype)`; a float32 array must stay float32), and
   masking a float64 host array before casting it to a jax float32 call (a host select on the whole input, then the
   transfer: the same cost as today's cast). *Q: pinned by a float32 row with junk.*
9. **Exception types that change** (held, directions, `Vc`: `ValueError` -> `TypeError`): the tests that match them.
   *Q: counted by a run.*

## 8. The witness: who hands the uniform backend a ragged object (§1 F)

`reviewer_tools/k5_ragged_witness.py` (a pytest plugin; records flushed per test; `report PREFIX`). Validated on seven
test files that reach the uniform backend (`test_sampling_uniform`, `backend/test_uniform_fitting`,
`test_least_squares_oracle`, `test_oracle_data_space`, `test_data_preparation`, `test_uniform_probing`,
`test_held_variables`: 139 passed, 69 s, single process; record `records_b7f54141/witness_7files.txt`): **47 test
nodes** reach what K5 changes, 7 by handing the uniform backend a ragged object (the engine's sample, index and `y`
in `test_least_squares_oracle` and `test_sampling_uniform`; the oracle's `batch.y` in `test_oracle_data_space`;
`ww` and `c` of four transposes in `test_uniform_probing`; the scales in `test_data_preparation`) and 42 by calling a
deleted name directly (`pack_if_ragged`, `is_packed`, `pack_sample`, mostly through `tests/_fits.py` and
`tests/_derivative_data.py`). The library's own frontend hands the backend no ragged object (K4 holds: its only
records are the twins' inner `is_packed` / `pack_if_ragged` on packed input). **Not yet run on the whole suite**
(the orientation's rule; a first try on eleven files with `test_dispatch` ran past its timeout single-process): it is
the first long run of my build review (`K5W=<prefix> ... -p k5_ragged_witness -n 2 tests/`), against which the
design's list of converted tests is checked. **One lesson for the build review:** do not wait on a run with `pgrep
-f` (the brief's trap; I nearly did); wait on its records file or its PID.
