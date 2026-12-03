# K5 design note: the uniform backend takes packed only

> **Revision 1 (2026-12-03, after `K5_DESIGN_REVIEW_r1.md`, NOT YET on four should-fix findings, "the design is
> right"; answered in `K5_DESIGN_RESPONSE_r1.md`).** What changed: F1 (one ending for every packed-only refusal,
> `packing._packed_refusal_end`: prose §0, §3.2, test item 10); F2 (the rounding class is the keys measured to move:
> §2.5); F3 (`ut3_unscale_coordinates` selects the TT supercore too, ruled: §3.6, prose §1, §4, test item 8); F4 (the
> precondition a backend user keeps, in the twins' and the engine's texts: prose §2, §3); F5 (the directions refused
> before `K` is read, at their ragged sizes: §3.2, item 10); F6 (item 13); F7 (the recursive jaxpr count: §2.4, D11);
> F8 (§5.1 "left for K7"); the orchestrator's rulings on O1 (put to the maintainer, designed with the name), O3 (two
> always-on runs, the full matrix value by value in the slow tier), O2, O4, O5 accepted. The prototype is
> `proto_edit.py`, `_r1`, `_r2` (`remake_proto.sh DIR r2`).
>
> **Status: revision 0 (2026-12-03, the K5 implementer, plan phase), on `graded-messages` at `b7f54141` (the library is
> K4's `614676f9`; the tree clean of library changes).** Nothing under `t3toolbox/`, `tests/`, `docs/`, `examples/` is
> changed. Texts: `k5/prose_edits.md`. Working files: `k5/` (below). Two suite runs on prototypes, the module doctests,
> pages and examples on the second, light runs; nothing left running.

**Sources.** `PACKING_PLAN.md` (whole; closely §1, §3, §5's K5 rows, §6, §7 "K5" to "K7", §8, §11 to §14);
`PACKING_PLAN_NOTES.md` §3e, §7 to §9; `K_MEASUREMENTS.md` M3, M4 and the critic's E2c and E7 (the models of §2.4 and
§2.5); `K_ARC_DECISIONS.md` (all; closely 11, 18, 43, 64, 72, 85, 86, 89, 91, 92, 97, 106, 112, 116 to 118, 121, 133
to 136); `LOG.md` from "The packing sub-arc starts" (each slice's "Left to later slices"); `K1_part5_PLAN.md` §4;
`K2_DESIGN_NOTE.md` §4's table; `K3_DESIGN_NOTE.md` §3.7; `K3_partA_HANDOVER.md` §6; `K4_DESIGN_NOTE.md`, `k4/prose_edits.md`,
`K4_partR_HANDOVER.md` §6 and §7; `K_IMPLEMENTER_CARRYOVER.md` (K4's entries); `K_BRIEF.md`, `BRIEF.md`.

**Library methods traced first** (the maintainer's instruction). `UniformTuckerTensorTrain.probe`
(`uniform_tucker_tensor_train.py:835`) → `_require_packed` (`:330`) → `ut3_sampling.ut3_probe` (`:67`: `is_packed`,
the engine, `unpack_vectors` on the way out) → `sampling_variables.sampling_variables` (`:1885`: `_closure_facts`,
`frame_form`, the uniform entry `:2106-2118` with `_uniform_index` and `pack_if_ragged`, `_read_setting`,
`_check_stacks`, `_check_y` / `_check_full_weight` / `_check_block_weight`, the second `pack_if_ragged` of `y` and the
full weight `:2135-2137`, the cast `:2158` then the multiply `:2162-2172` (`_masked` `:1570`), `_run` with the start
values' bond mask `:1496-1498`, the exit `:2184-2187`); `UniformTuckerTensorTrain.probe_corewise_transpose` →
`ut3_probe_corewise_transpose` (`pack_if_ragged` of `c`, held as `Jp`) → the engine's `_check_held` / `_check_form`;
`UniformTuckerTensorTrain.entries` → `ut3_entries` → `_uniform_index` (`:1611`) → `w_one_hot_step`
(`sampling_steps.py:848`); `UniformTuckerTensorTrain.unscale_coordinates` (`:598`) →
`data_preparation.ut3_unscale_coordinates` (`:566`); `UniformTuckerTensorTrain.__add__` (`:701`) →
`ut3_linalg.ut3_add` → `ut3_operations.ut3_squash_tails` (the uniform library's multiply-masking outside sampling);
`UT3Tangent.probe_transpose` → `utv_sampling.utv_probe_transpose` → `_remasked_transpose_output`
(`ufv_apply_variations_masks`, a multiply on the engine's output); `TuckerTensorTrain.probe` → `probing.t3_probe` →
`_require_layout` (K3's layer check, the model for the twins'). Read whole: `backend/sampling_variables.py`,
`backend/ut3_sampling.py`, `backend/utv_sampling.py`, the data-space steps of `backend/sampling_steps.py`
(`:840-1172`), `backend/ut3_operations.py` (the packing seam), `backend/packing.py` (the form reader, the packers,
`_given`, `_ragged_refusal_end`, `_check_against_z`), `backend/uniform_fitting.py`, `backend/fitting.py`
(`_y_metric_y_terms`, `_selected`, `query`, `_W`), `backend/data_preparation.py` (`ut3_unscale_coordinates`,
`check_coordinate_scales`), `backend/jets.py` (`_metric`, `_flipped`, `_read_block_weight`), and the uniform frontend
as K4 left it.

**Working files** (`dev/graded_messages/implementation/k5/`):

| file | what |
|---|---|
| `k5_sites.py`, record `sites_b7f54141.txt` | the scan (§2.1): the names K5 deletes, every read of a container's type in the sampling and fitting backend (classed), every mask product, every conversion in the library |
| `proto_edit.py`, `proto_edit_r1.py`, `remake_proto.sh DIR [r1]` | the measuring prototype (§2.2): the central changes, then the rules stated once, `frame_padded_width`, `pack_batch` |
| `proto_suite_v.log.gz`, `red_proto_run1.txt`, `red.py` | the suite on the prototype and its red list by cause |
| `battery.py`, `cast.py`, `kp_slack.py`, record `battery_record.txt` | the values before and after (§2.5), the junk matrix (§2.6), the cast (D1), `TestKpAtTTSlack` per kind (§5.1 item 6) |
| `partT_shim.py`, `protoT_suite_v.log.gz`, `red_protoT.txt`, `proto_outside_status.txt` | the record run of §2.2 (the prototype with r1 and the shim) and the run outside the suite |
| `doctests_run.txt` | the prose's changed doctests, as run on the prototype |
| `gate_program_size.py`, record `gate_program_size_record.txt` | the program-size gate (§2.4) |
| `released_rows.py`, record `released_rows_records.txt` | what a user of 2026.5.0 meets (§3.10) |
| `text_scan.py`, record `text_scan_b7f54141.txt` | every sentence K5 makes false (prose §4) |

---

## 0. Summary

K5 makes the uniform backend take the packed form only and makes it canonical out:

- **The engine's uniform path takes one array per per-mode object** (the sample, the entries index, a probe `y` and
  full weight, a held per-mode variable) and one supercore per direction and for `Vc`; anything else is a
  `TypeError` naming the packer with the frame's `N` (`packing.pack_vectors(ww, N=7, len_P=1)`, `packing.pack_index`).
  The lines that pack today (`pack_if_ragged` of the sample, `y` and the full weight) go.
- **G2 in the engine: masking by selection, before the cast.** Every input it reads (the stores, the directions,
  `Vc`, the sample, `y`, the full weight, every held variable) is selected, `where(mask, x, 0)` with the zero of `x`'s
  dtype, on `x`'s own array module, before anything else touches it; every output is selected on exit, **the `'w'`
  echo included**. With `0.0`, `1e3`, `inf` or `nan` in every padded slot of every input, every output is finite and
  bitwise the clean call's (measured: 5,056 runs, §2.6), and its padding is `+0.0`.
- **The data-space steps and the shape reads as single array operations** (plan §6): on a packed probe object one
  application of the metric, one flip, one reduction; the entries one-hot one comparison against `arange(N)`; the
  sizes read off the supercores' own shapes. **The program-size gate passes on the prototype**: 16 cases, every count
  the same at `d = 3, 5, 8`; today 9 of the 16 grow (§2.4).
- **The twins** (`ut3_*`, `utv_*`, 16 functions and `ut3_full_sum`): one engine call each, the layer fixed
  (`_require_layout(x, 'uniform', ...)`, naming the ragged twin), no mirror: a probe-type result is packed, always.
  The `Vectors` alias goes.
- **`ut3_unscale_coordinates`** takes packed scales `(d, N)` only, selects them and the Tucker supercore with the masks
  it holds; its output's padding is zero (today the rank padding passes through).
- **`pack_batch`** packs a ragged batch once (a packed member is a `TypeError`; a batch with no per-mode member a
  `ValueError`, today's raw `IndexError`); the oracle's own sums on a uniform frame take packed `y` and full weight only.
- **Deleted:** `ut3_operations.is_packed`, `pack_if_ragged`, the re-export of `pack_vectors` / `unpack_vectors` from
  `ut3_operations`, `uniform_fitting.pack_sample` (`pack_data` went in K1).
- **New public name (the maintainer's, O1):** `sampling_variables.frame_padded_width(frame)`, the padded width `N` of
  a uniform frame or point, beside `frame_shape` and `frame_stack_shape`: what a backend user needs to pack for a frame.
- **The rules stated once** (decisions 64, 85): the engine checks `y` and the full weight with `packing`'s rule core
  and the block weight with `jets._read_block_weight`; its own three statements go.

**Against the tree before K5, measured on the prototype** (§2.5): 1,264 engine cases, 1,384 arrays: 1,320 bitwise,
48 differing only in the sign of a zero (selection writes `+0.0`, the product `-0.0` for a negative junk-free slot),
16 to rounding (the data-space reductions regrouped: at most 3.8e-16 relative), none otherwise.

**What breaks** (§2.2, by a run on the prototype): **48 test nodes, no library path**: 33 are the call form of a test that hands the uniform backend a ragged object or packs a packed batch (converted first, on the unchanged library: part T), 15 test what K5 changes on purpose or delete with their subject (part R); 2 module doctests (rewritten in the prose), no page, no example (the uniform examples print the lines of the tree before K5).

**Where the plan does not fit, or leaves a seam** (each with §8's decision or §9's open point):

1. **Part T is possible, as in K3** (the uniform backend accepts packed input today): the tests that hand it a ragged
   object are converted to the packed form on the unchanged library (§7.1).
2. **The selection is its own part (S)**, before the refusals (R): it changes bytes, not values, and its evidence (the
   battery, the junk matrix, the gate) is not the refusals' (§7.1).
3. **The rule of the data stated three times** (the engine, `packing`'s core, the block weight in two places): K5 ends
   it, at the cost of the engine's words for those refusals (D5).
4. **The oracle's own sums on a uniform frame** read the sample (for `W`) with no check of its form; K5 refuses a
   ragged sample there by the engine's own reader, as K3 did on the ragged layer (D8).
5. **A uniform frame's `N`** has no backend reader (decisions 91, 136): `frame_padded_width` (O1, the maintainer's).

---

## 1. What K5 changes, file by file

| file | what |
|---|---|
| `backend/sampling_variables.py` | the uniform entry: one private reader of the packed forms (`_require_uniform_engine_arguments`, §3.2), the two `pack_if_ragged` lines gone; `_masked` by selection; the entry selection before the cast, the held variables' too; the exit selection with the `'w'` echo; `_read_setting`, `_read_K`, `_check_stacks` read whole supercores on the uniform layout; `_check_y`, `_check_full_weight`, `_check_block_weight`, `_data_space_arrays` replaced by `_check_data_space` over `packing._check_against_z` and `jets._read_block_weight`; `_check_form` refuses a container where one array is due with a `TypeError` (a `PackedVectors` named); `_uniform_index` reads an array only; `frame_padded_width` (new, public); `C` read by `frame_stack_shape`; the module docstring's "The uniform layout" paragraph and the engine's docstring (prose §3); the import of `ut3_operations` dropped, `jets` imported as a module |
| `backend/sampling_steps.py` | `_modes` gives a packed probe object as one entry (its mode axis leading); `_weighted_sum`, `w_tilde_step`, `r_block_sumsq_step` one operation on it; `w_one_hot_step` one comparison on the uniform layout; the steps' comments and annotations (prose §3) |
| `backend/ut3_sampling.py` | `Vectors` gone; each twin `_require_layout(x, 'uniform', ...)` first; `ut3_probe`, `ut3_probe_corewise_tangent` return the packed array; the transposes and the Hessian hold `c` as given; `ut3_full_sum` checks its layer; the import of `ut3_operations` dropped; texts (prose §2) |
| `backend/utv_sampling.py` | likewise (6 functions) |
| `backend/ut3_operations.py` | `is_packed`, `pack_if_ragged` and the re-export deleted; the module docstring |
| `backend/uniform_fitting.py` | `pack_sample` deleted; `pack_batch` a ragged batch only (D7), `N=None` the largest width of its ragged members; texts |
| `backend/fitting.py` | `_y_metric_y_terms`' uniform branch: packed `y` and full weight only, refused naming `pack_batch`; the oracle's own sums read the sample's form on a uniform frame (D8); `_W` names a `PackedVectors`' two ways back; the class docstring's sentence on the engine's product; the import of `ut3_operations` dropped |
| `backend/data_preparation.py` | `ut3_unscale_coordinates`: its layer, packed scales `(d, N)`, selection, zero padding out; the import of `ut3_operations` becomes `packing` |
| `backend/jets.py` | `_metric`'s docstring sentence on who masks (prose §4) |
| `t3toolbox/optimizers.py` | the translation's three `ut3_operations.unpack_vectors` become `packing.unpack_vectors` (P17 deletes them) |
| `uniform_tucker_tensor_train.py`, `uniform_manifold.py` | the docstrings' "its padding may hold any finite value" for data (the sample, `c`, `scales`) becomes "anything, `inf` and `nan` included" (prose §4) |
| `docs/uniform_equivalence_contract.md`, `docs/naming_conventions.md`, `docs/glossary.md` | the definitional lines K5 makes false (prose §5); the narrative stays P19's |
| tests | §5 |
| `examples/` | none (§6) |

---

## 2. Measured on this tree

### 2.1 The scan (`k5/k5_sites.py`, stdlib `ast` + `doctest` + `re`; record `k5/sites_b7f54141.txt`)

**A. The names K5 deletes or moves.** Library: `pack_if_ragged` **12 call sites** (`ut3_sampling` 2, `utv_sampling` 1,
the engine 3, `fitting` 2, `uniform_fitting` 3 (one in `pack_sample`), `data_preparation` 1; the plan's 45 were
before K0, 21 of them in old kernels of `ut3_sampling`); `is_packed` 3 (the three mirrors) and 1 inside
`pack_if_ragged`; `ut3_operations.unpack_vectors` 6 (the three mirrors, the translation's three); `pack_sample` 2
(`pack_batch`). Tests: 22 sites in 9 files (`test_sampling_uniform.py` 7, `backend/test_uniform_fitting.py` 3
`pack_sample`, `test_data_metric.py` 3 and `test_jets.py` 2 importing `pack_vectors` from `ut3_operations`,
`test_packing.py`'s two re-export identities, `test_least_squares_oracle.py` and `_derivative_data.py` `is_packed`,
`backend/test_uniform_curvature.py` `pack_if_ragged`, `test_optimizers_frontend.py` and `test_oracle_data_space.py`
an import). Module doctests: `pack_sample`'s own (2 lines). Pages: 4 prose lines (`glossary.md:113`,
`naming_conventions.md:220-221`, `uniform_equivalence_contract.md:117`). Examples: none.

**B. Reads of a container's type** in the sampling and fitting backend (16 modules; `isinstance(x, (tuple, list))`,
`isinstance(x, tuple)`, `is_ndarray`, `is_jax_ndarray`, `is_packed`, `packing._form`, `form_of`): **95**, classed in
the record: 16 **R** (a refusal, kept or made by K5), 11 **N** (removed with their branch: the three mirrors,
`is_packed` and `pack_if_ragged`, `pack_sample`, `_uniform_index`'s sequence reading, `w_one_hot_step`'s two,
`_read_setting`'s entries `W`), 37 **F** (the form reader itself: `packing`, and the steps' reading of the operand they
are handed, which K5 keeps), 17 **S** (not a per-mode form: pytrees, jax dispatch, the frame), 5 **P** (the ragged
layer's refusals, K3's), 9 **K6** (the probe helpers of `jets` and `check_coordinate_scales`). The plan's 93 were
counted before K0 over 14 modules; the classes are what the plan asks for ("becomes a call of the form reader, a
refusal, or nothing").

**C. Mask products on the uniform sampling path:** `_masked` (`sampling_variables.py:1588`, `x * total`: every input
on entry, every held variable, every output on exit), `ut3_unscale_coordinates` (`data_preparation.py:644`, the scales
times the mode mask), the start values (`sampling_variables.py:1498`, `start * bond`: a constant the engine makes, not
an input; unchanged), `_remasked_transpose_output` (`utv_sampling.py:110`, the transposes' result times the gauge
masks: on the engine's output, finite and already zero there; unchanged, D10). Selection already: the oracle's
`_selected` (`fitting.py:519`, since K1).

**D. Conversions in the library:** the mirrors' three unpacks, the transposes' and the Hessian's three `pack_if_ragged`
of `c`, the engine's three, the oracle's two, `pack_batch`'s three, `ut3_unscale_coordinates`' one; `w_one_hot_step`'s
`unpack_index` (a loop over modes on the uniform layout).

### 2.2 The run (`k5/proto_edit.py` on `git archive HEAD`; the suite `-v -n 2`)

Two runs, each `-v -n 2` on a scratch copy (logs gzipped in `k5/`, red lists by `k5/red.py`):

1. **`proto_edit.py` alone** (`proto_suite_v.log.gz`, `red_proto_run1.txt`): 460 red nodes, of which 276 from a bug of
   the prototype itself (its first `_read_K` dropped the ragged branch's `K`; fixed in the script, class
   `proto-bug-ragged-K`) and 153 from the tests' own uses of the deleted names (chiefly the harness
   `tests/_derivative_data.py`'s `is_packed`, which every derivative fit reaches). Not the record; kept for the trace.
2. **The record: `proto_edit.py` + `proto_edit_r1.py` (the `_read_K` fix, the rules stated once, `frame_padded_width`,
   `pack_batch`, W1) + `partT_shim.py`** (the tests' own uses of the deleted names repointed to `packing`, as part T will;
   `protoT_suite_v.log.gz`, `red_protoT.txt`, 35:48): **48 red nodes, every one a test; no library path is red** (every
   fit, sweep and frontend method that reached the uniform backend already passed it the packed form after K4):

| cause (the first failure text) | nodes | part | files |
|---|---|---|---|
| a ragged sample, `y` or held `c` handed to the uniform engine or a twin (E1, E3, E5; O1) | 25 | T (23: the call form), R (2: their subject is the conversion: `test_sampling_uniform::TestPackedJets::test_a_ragged_sample_is_packed_by_the_engine`, `test_oracle_data_space::TestTheOraclesOwnSums::test_the_engine_s_rule_when_the_engine_is_not_asked`) | `test_engine_data_space` 7, `test_dispatch` 4, `test_sampling_functions` 3, `test_sampling_typed` 2, `test_transposes_typed` 2, `test_uniform_probing` 2, `test_sampling_uniform`, `test_least_squares_oracle`, `test_oracle_data_space`, `backend/test_padded_start`, `backend/test_uniform_curvature` 1 each |
| a name K5 deletes, reached through an alias the shim does not rewrite (`uo.pack_vectors`) or as the subject | 6 | T (4: `backend/test_uniform_fitting::TestUniformSamplingTakesPackedVectors` 3, `backend/test_curvature::TestPlainKindsTwoHole::test_uniform_supercores`), R (2: `test_packing`'s re-export identities, `pack_sample`'s `test_the_forms`: deleted or re-based on `pack_batch` with their subject) | |
| `pack_batch` given a batch packed already (B1) | 5 | T (the tests stop packing a packed batch; on today's library the second `pack_batch` is the identity) | `test_fitting` 2, `backend/test_optimizers`, `test_ragged_sequences`, `test_oracle_data_space` |
| ragged scales to `ut3_unscale_coordinates` (S2) | 3 | T | `test_data_preparation` 2, `test_dispatch` |
| a test of today's behaviour K5 changes on purpose | 7 | R | `test_data_preparation::...::test_packed_scales_are_the_ragged_ones` (it pins "the rank padding included, the input's times the scale": now zero, §3.6); `test_sampling_graph::...::test_a_held_variable_of_a_wrong_form_raises` and `test_sampling_apply::TestTheStartNode::test_a_held_z_has_the_apply_shape` (E6: `ValueError` → `TypeError`); `test_ragged_sequences::TestTheRefusals::test_the_table` (D5: the data rule's words); `test_sampling_uniform::TestTheUniformStackCheck::test_a_size_1_C_on_one_supercore` (E11's words); `test_frontend_sampling::TestTheChecks::test_a_malformed_sample_raises` (a packed sample of too few axes reached the contraction: the design adds E14); `test_import_graph` (`data_preparation`'s imports) |
| `test_sampling_uniform::TestPackedJets::test_pack_vectors_with_jet_axes` (its subject, `pack_if_ragged` returning a packed input) | 1 | R | |
| `test_jax_absent`'s subprocess script (ragged scales; outside the `ast` scan) | 1 | T | |

**No node is red for a numerical reason.** Each cause is a call form or a behaviour the design changes on purpose,
or E14, which the run found missing from the prototype (now in the design). Outside the suite (k4's
`proto_outside.sh` on the same copy): the module doctests: 2 of 341 red, `ut3_sampling.ut3_probe_corewise_hessian` and `data_preparation.ut3_unscale_coordinates` (a ragged `ww`, `c` and scales in their examples; both rewritten in prose §2 and §4 and run on the prototype); the 47 pages and `getting_started.rst`: none red; the 14 examples: none red, and the three uniform ones (`fit_hilbert_uniform_newton_cg`, `fit_hilbert_uniform_probe_derivatives_newton_cg`, `fit_varied_rank_tensor_newton_cg`) print exactly the lines of the tree before K5, timing lines aside (`k5/proto_outside_status.txt`).

### 2.3 Against the plan's numbers

The plan's K5 row measured before K0 ("`pack_if_ragged`, 45 library call sites, 21 of them in `ut3_sampling.py`; 93
reads of a container's type"): on this tree 12 library calls (K0 deleted the old kernels that held the rest; the
three in `ut3_sampling` are the transposes' and the Hessian's `c`, the mirrors use `is_packed`), and 95 reads over 16
modules, classed. The red list of §2.2, not the old counts, is what the conversion works from.

### 2.4 The program-size gate (`k5/gate_program_size.py`; record `k5/gate_program_size_record.txt`)

**The measure** (the plan's §8; the critic's E2c is the model): the instruction count of the optimized program,
`jax.jit(f).lower(*args).compile().as_text()` on CPU, counting the lines of the form `name = ...` (the `ROOT` line
included); the frame's masks and `shape` closed over (host constants), every array an argument. **The points: `d = 3`
and `d = 5`** (and `8` as a third); never `1` or `2`. **The cases** (16), covering every row of the plan's §6 and two
controls with no data-space step:

| kind | want | route | today `d = 3, 5` | prototype `d = 3, 5, 8` |
|---|---|---|---|---|
| probe | `xi` (control) | | 63, 63 | 67, 67, 67 |
| probe | `z` (control) | | 412, 412 | 420, 420, 420 |
| probe | `f` | | 483, **523** | 444, 444, 444 |
| probe | `f, g` | | 1499, **1571** | 1430, 1430, 1430 |
| probe | `r_block_sumsq` | | 483, **523** | 442, 442, 442 |
| probe | `w_tilde` | | 471, **503** | 439, 439, 439 |
| probe | `Jp_norm_sq` | variations | 1103, **1143** | 1071, 1071, 1071 |
| probe | `JtJp` | variations | 1838, **1870** | 1817, 1817, 1817 |
| probe | `JtJp` | held `Jp` | 1192, **1224** | 1168, 1168, 1168 |
| probe | `w` (the echo) | | 2, 2 | 9, 9, 9 |
| apply | `f, g` | | 589, 589 | 603, 603, 603 |
| apply | `Jp_norm_sq, JtJp` | variations | 811, 811 | 829, 829, 829 |
| entries | `w` (one-hot) | | 45, **65** | 15, 15, 15 |
| entries | `f, g` | | 444, 444 | 456, 456, 456 |
| probe | `f, g, y_block_sumsq, f_resolution` | the oracle | 1590, **1692** | 1491, 1491, 1491 |
| apply | `f, y_block_sumsq` | the oracle | 198, 198 | 204, 204, 204 |

**The bar: every case the same count at `d = 3` and `d = 5`** (and at `8`, a check that the sameness is not a
coincidence of two points). Today 9 of 16 grow, exactly the rows of the plan's §6 (the probe data-space steps through
`_modes`; the entries one-hot; the oracle's query through the engine's steps). On the prototype none grows, and every
data-space program is smaller (`f`: 444 against 483 at `d = 3`). The controls and the apply kind grow by 4 to 18
instructions at every `d`: the selections (`select` and a broadcast constant each) where the product was one
`multiply`, and the echo's one select. **The shape reads** (`_read_setting`, `_read_K`, `_check_stacks` slicing the
supercores per site) do not show in the optimized program (XLA removes them; the plan says so); they are a Python loop
over the modes at trace time, which §1.6's rule forbids, and their removal is checked by the traced program: the
gate's second count, the equations of `jax.make_jaxpr(f)(*args)` **counted recursively through every sub-jaxpr**
(scan, cond, pjit; a per-mode loop nested in a sub-program must show), the same at `d = 3` and `5` (D11). Measured
(`--jaxpr`, record): today all 16 cases grow (`xi` 94, 146; `f` 220, 300; the oracle's probe query 524, 628); on the
prototype none (`xi` 13; `f` 108; the oracle 395, at `d = 3, 5, 8`). The reviewer measured the gate on the floor's jax
too (round 1). **Where the gate lives:** a test in `tests/test_dispatch.py` (`TestTheProgramIsTheSameInD`, the 16
cases at `d = 3` and `5`, both counts, skipped without jax; about 15 s), so the rule of §1.6 is pinned, not measured
once (O4, accepted). The points all have `W = (3,)`: right for a bar in `d`; a comparison across `W`, if ever added,
uses `W >= 5`.

### 2.5 The values against the tree before K5 (`k5/battery.py save` on each tree, `compare`; record `k5/battery_record.txt`)

Every public wanted name of the engine (`sv._names(kind, call)`) on the uniform layout with packed, clean inputs: the
three kinds, jets `()` and `(2,)` for probe and apply, a manifold frame (with `variations` and `core_directions`) and a
corewise point, `C = ()` and `(2,)`, `K = ()` and `(2,)`, a held `Jp` for `JtJp`; `y`, a block weight and a full
weight given; 1,264 cases, none raising on either tree; 1,384 arrays:

| class | arrays | what |
|---|---|---|
| bitwise | 1,320 | |
| only signed zeros | 48 | padding slots of the apply and entries kinds' `nu_tilde` / `nu_L_tilde` (the seed's closing ones times a junk-free negative slot: the product writes `-0.0`, selection `+0.0`), and the entries kind's `xi`, `xi_U_dot` (a gathered padded column) |
| to rounding | 16 | `f` and `Jp_norm_sq` of the probe kind: the packed reduction sums the modes in one pass where today's loop summed each mode and added; worst 3.8e-16 relative |
| otherwise | 0 | |

**How the build's battery compares** (K1's battery and the critic's E7 are the models): `tobytes` first; then
`np.array_equal` (which takes `-0.0 == +0.0`): a pair equal so is "signed zeros", and the battery asserts that every
differing byte is a zero (`np.signbit` differs only where both values are zero); then **the rounding class, exactly
the keys measured to move** (they read a reduction the packed operation regroups): the probe kind's `f` and
`Jp_norm_sq` of the engine (this record), the oracle's `f` and `f_resolution` (the reviewer's record, round 1), and the
optimizers' losses downstream of them, at a relative bound of `1e-13`. **Every other key is held to equal values**
(bitwise, or differing only in signed zeros): `w_tilde` is elementwise and everything it seeds (`g`, `JtJp`,
`V_tilde`, `H_tilde` and their twins), `r_block_sumsq` (one reduction per block, over the same contiguous axes),
`y_block_sumsq`; a block weight misplaced in the packed `w_tilde` cannot hide under a tolerance. Anything else is a
difference and fails. So the masking and the single operations stay in one part, S (§7.1): the classes by key
attribute any rounding without a part of its own. The build extends the battery to the oracle's query (`f`, `g`, `JtJp`, `y_block_sumsq`,
`f_resolution`, the batch's `data_metric`) and to the twins.

### 2.6 The junk matrix on the prototype (`k5/battery.py junk`)

The 1,264 cases again with every padded slot of every input set to `0.0`, `1e3`, `inf` and `nan`: the stores (or the
point's supercores), `V`, `H`, `D_dot`, `L_dot`, the sample's mode padding, a probe `y`, the full weight and the held
`Jp`, **the real slots read off the ragged objects** (the ragged frame's and tensor's core shapes, not the uniform
masks: a too-permissive mask would leave a slot unjunked and pass). **5,056 runs: every output finite and bitwise the
clean run's.** On today's tree 2,544 of them are not (every `inf` and `nan` run).

---

## 3. The design

### 3.1 The engine's uniform path, from the mathematics

A uniform object is a stack of ragged objects written into arrays wider than each of them: the real slots are a prefix
on every axis (the masks, and on the mode edge the mode sizes), the rest is padding, which the equivalence contract
calls don't-care. Every variable the engine computes is a sum of products of its inputs (the sweeps and the site steps
are contractions; the data-space steps are a difference, a product with the metric and a sum). A real slot of an output
receives a padded slot of an input only through a product with a slot of another operand, and every such product has a
factor that is padding on some axis: **so if every input's padding is exactly zero, every real slot of every output is
the ragged value, and every padded slot of an output is a sum of products each with a zero factor** (the layered masks
of `TestKpAtTTSlack`: each family alone keeps the real blocks right when every other operand is zero in its padding).

What zero means is the whole question. **Today the engine zeroes by a product, `x * mask`**, and `0 * inf` and
`0 * nan` are `nan` (IEEE 754): a junk `inf` in a padded slot of `y` becomes `nan` in `r`'s padding, and the
reductions of `f` and the contractions of the adjoint sum over the edge, so the `nan` reaches every real output
(measured: today every `inf` and `nan` run of the junk matrix is non-finite, §2.6). There are three places where a
`0 * inf` arises today: (a) the entry mask of every input, `_masked` (`:1588`); (b) the cast before it (`:2158` casts
first): a float64 junk of `1e200` in a full weight becomes `inf` on a float32 frame, then (a) (decision 43); (c)
`ut3_unscale_coordinates`' `scales * mask` (`data_preparation.py:644`). **Selection removes all three**:
`where(mask, x, 0)` evaluates no arithmetic on the junk, it chooses; and done first, before the cast, the junk never
reaches the cast. (Not reading the slot at all, by slicing to the real widths, is the ragged layer; on the uniform
layer the widths vary by mode and by stack element, so a static shape needs the padded slot read and discarded, which
is what selection is.)

**On entry** (one helper, `_masked`, its body selection; one place, before the dtype count and the cast): the stores
with their own masks (`D`: down and `N`; `U`: left, up, right; `L`, `R` likewise), `V`, `H` and `Vc` with the frame's
variation masks, `D_dot` and `L_dot` with the frame's `D` and `L` masks (never the point's: a superset at TT slack),
the sample on the mode axis `N` only (its jet axes hold coefficients, data), a probe `y` and full weight on `N`, every
held variable by its table (`_mask_variable`); the block weight never (it has no edge), apply's and entries' `y` and
full weight never (no edge). The table `_UNIFORM_MASKS` and the helper `_mask_variable` stay the two places the masks
are stated, which keeps `TestKpAtTTSlack`'s negative controls (they patch exactly those two) meaningful.

**On exit:** every output by its table, by the same selection, **the `'w'` echo included**: for probe and apply `'w'`
is the sample as the engine read it, selected, in the sample's own dtype (the echo is the one output the engine does
not compute; it was "returned as given", padding included). The entries kind's `'w'` is a row (the one-hot vectors),
masked as any output.

**The zero's dtype.** `xnp.zeros((), dtype=x.dtype)`, `xnp` the module of `x` itself (`np.where` for a numpy input,
`jnp.where` for a jax one or a tracer): the selection keeps `x`'s dtype and module, so it cannot promote (on numpy 2 a
`np.float64(0)` would make a float32 array float64, NEP 50; a Python `0.0` is weak there but value-based on numpy 1.x)
and cannot move a numpy input onto jax before the dtype is chosen. Then the cast, once, to the result dtype, as today.

**What `jit` sees.** The masks are host numpy booleans (`require_concrete_masks`, as today); the combined mask is
formed on the host (`&` of the family masks, reshaped) and enters the program as one constant per input; `where` keeps
the shape (no boolean indexing, no gather, nothing data-dependent); the selection is one `select` per input and per
output, where the product was one `multiply`. Under `grad`, `where`'s cotangent is exactly zero in the padding, and
since the selection comes before any arithmetic, no `0 * inf` can arise in the backward pass either (the case a
selection placed after a product would not cover: its cotangent would be `0 * inf` again).

**What it costs.** One select of each input's size and of each output's size: the cost of the multiply it replaces.
The program sizes of §2.4: the controls grow by 4 to 8 instructions, the data-space programs shrink by 21 to 99 (the
loops removed).

**The start values** are not inputs: the engine makes them, ones on the real slots of their end bond, by a product of
two constants (`:1496-1498`); unchanged (the plan's §3.2 says so).

### 3.2 What the engine takes on a uniform frame (the refusals, prose §0 rows E1 to E12)

The plan's §3.2: "a sequence raises, naming the packer". One private reader, `_require_uniform_engine_arguments(kind,
frame, sample, order, y, full_weight, Vc, variations, core_directions, held)`, called on entry where the ragged branch
calls `_require_ragged_engine_sample` today, **before** the setting is read (so a ragged object never reaches a shape
read): the sample one array (a `TypeError` naming `packing.pack_vectors(ww, N=<N>, len_P=<m>)`, for entries
`packing.pack_index(index)`); a probe `y` and full weight one array (naming `pack_vectors(y, N=<N>)`); a held variable
of the type of `z` (the `c` of a transpose, the `r` of a Hessian) one array (naming `pack_vectors`); every direction
and `Vc` one supercore (naming the converters, `ufv_conversions.t3variations_to_ut3variations` and
`ut3_conversions.t3_to_ut3`). **Every packed-only refusal ends one way** (F1): `packing._packed_refusal_end(value,
fix)`, the mirror of K4's `_ragged_refusal_end` beside it, the one place the backend recognises the frontend's class
(by its type's name; the backend imports nothing of the frontend): a `PackedVectors` is told "got a PackedVectors (its
.array is the packed array)", never to pack what is packed; anything else is named by `packing._given`'s words, then
the fix. Rows E1 to E5, E8 to E10, S2 and O1 end so. `N` in a message is read off the frame (`frame_padded_width`).
**The reader runs first** (F5): before `_read_setting`, so a direction given as a tuple of cores of their ragged sizes
meets E8 or E9, not numpy's error from `np.shape` of an uneven tuple (the first prototype read `K` first).

**A packed sample with too few axes** (E14, found by the run: `test_frontend_sampling`'s "too few axes for the jet shape"): `W` is read off the packed sample itself, between its jet axes and its edge, so only its rank can be wrong; the engine checks `ndim >= 2 + m` before reading `W` (today the per-mode check of `W` caught it). **The entries index on a uniform frame is one array:** a tuple or a list is refused before `_uniform_index`, which then
reads only an array's dtype (`np.asarray(index)` of a sequence goes). **The bool mixed with integers (decision 106) is
closed by construction:** `(True, 0, 1)` is a tuple, refused; one array has one dtype, and a bool array is refused by
the dtype check, as today.

**The rest of the container refusals left to K5 by K3** (`K3_DESIGN_NOTE.md` §3.7, by name), brought to the layer's
rule (a wrong container a `TypeError`; a wrong count, shape, size or dtype a `ValueError`):

| site | today | K5 |
|---|---|---|
| `_check_form`, a sequence where one array is due (a held `f`, `r_block_sumsq`, an apply or entries `c`, any held variable on a uniform frame) | `ValueError: the held f has shape tuple; expected ()` | `TypeError`, naming the container (E6); a `PackedVectors` named (E7) |
| `_data_space_arrays`' count on the uniform layout | `ValueError` | the function goes (D5); a ragged object is the reader's `TypeError` first, a packed one of another `d` the core's `ValueError` (a count) |
| `_check_stacks`' packed-sample `d` and `N` | `ValueError` | stays a `ValueError` (a size), its words unchanged (`TestTheUniformStackCheck` matches them) |
| `_uniform_index` | a sequence read through `np.asarray` | refused before it (E2), a `TypeError` |
| `frame_form` | `ValueError` | unchanged (a frame is not a per-mode object; K3 left it, and so does K5) |

### 3.3 The data-space steps and the shape reads as single array operations (the plan's §6)

**`_modes`** (`sampling_steps.py:922`) returns, for a probe object, one entry per mode when it is a tuple (the ragged
layer's loop, as it must) and **one entry when it is one array**, the whole block table with it and a fifth element
`lead = 1`, the number of mode axes leading. Then:

- `_weighted_sum`: one product by the metric (`jets._metric(r, block_weight, full_weight)`, which already takes the
  whole table against a packed array: left-aligned, `(d,) + F` on the leading axes) and one sum over the mode, the jet
  axes, `W` and the edge, keeping `[K] + C`.
- `w_tilde_step`: one metric, one flip of the jet axes after the `lead` mode axis
  (`array[(slice(None),) * lead + (slice(None, None, -1),) * m]`); packed in, packed out, with no `stack`.
- `r_block_sumsq_step`: one sum over the axes after `(d,) + F`, the result `(d,) + F` directly.
- `_with_K` is unchanged (it already places `K` after a leading mode axis); `r_step` already is one subtraction on a
  packed `z`.
- `w_one_hot_step` on the uniform layout: `(index[..., None] == arange(N))` in `D`'s dtype, `(d,) + W + (N,)`: one
  comparison. The engine has already checked the index against the real `N_i` and wrapped a negative one by `N_i`
  (`_uniform_index`), so every one-hot vector is zero beyond its mode's size.

The order of summation changes on the probe kind's reductions (one pass over the packed array against a sum per mode,
then added): the rounding class of §2.5.

**The shape reads** (`_read_setting`, `_read_K`, `_check_stacks`, `sampling_variables.py:1048-1203`) read, on the
uniform layout, the supercores' own shapes, `d` leading: `rL = (L.shape[-3],) * d + (L.shape[-1],)` and likewise for
the other sizes; `W` and `F_in` off the packed sample's shape; `K` off `V.shape[1:...]`; the stacks checked once per
supercore, not once per slice. **`C` is read by `frame_stack_shape(frame)`** on both layouts (the K2 table's "ends with
K5's shape reads"), the engine's own reading going. The uniform branch of `_check_stacks` names the whole supercore
(`U has shape (3, 1, 2, 3, 3), where d = 3 and C = (2,)`), where today it names a slice (`U[0] has shape ...`): one
test matches the old words (§5.2).

### 3.4 The twins (`ut3_sampling`, `utv_sampling`)

Each of the 16 twins and `ut3_full_sum`: `sampling_variables._require_layout(x, 'uniform', '<name>', '<module>.<ragged
twin>')` first (a ragged point or frame is a `TypeError` naming the ragged twin; K3's helper, the uniform branch of
its message already written), then one engine call with `kind`, the call type, the layer and a literal `want` fixed
(plan §1.5). The per-mode arguments are one array each (`NDArray`, the shape comment `packed (d,)+F_in+W+(N,)`); a
probe-type return is the packed array, zero padding; the transposes and the probe Hessian hold `c` as given (the
engine refuses a ragged one, E5). The `Vectors` alias goes (the plan's §3.3). `ut3_full_sum`'s twin is
`t3_operations.t3_sum` (all modes).

The ragged twins named: `probing.t3_probe`, `probing.t3_probe_corewise_tangent`, `..._transpose`, `..._hessian`;
`apply.t3_apply` and its three; `entries.t3_entries` and its three; `probing.tv_probe`, `tv_probe_transpose`;
`apply.tv_apply`, `tv_apply_transpose`; `entries.tv_entries`, `tv_entries_transpose` (the spelling of K3's ragged
messages: `'ut3_sampling.ut3_probe'`).

### 3.5 `frame_padded_width` (new; O1, the name the maintainer's)

```python
def frame_padded_width(
        frame:  typ.Tuple,                  # a uniform frame (D, U, L, R, shape, masks) or point (B, G, shape, masks)
) -> int:                                   # N, the padded width of the mode axis, >= max(shape)
```

What a backend user holding a uniform frame needs to pack for it (decision 91: today `frame[0].shape[-1]`, which a
reader must know is the Tucker supercore's last axis): `packing.pack_vectors(ww, N=frame_padded_width(frame))`. Beside
`frame_shape` (the mode sizes) and `frame_stack_shape` (`C`), the three readers of a frame a backend user packs and
checks with. A ragged frame or point is a `TypeError` (it has no padded width: G3, one return type; the message says
the ragged layer's per-mode objects are never packed). It raises as `frame_form` does for anything else. The engine's
messages and `ut3_unscale_coordinates` read `N` with it. **Not a frontend name:** the frontend has `ux.N`,
`frame.N`. **The name** is the maintainer's (§9 O1): `frame_padded_width` reads as what it is and matches the
library's words ("padded width" is `PackedVectors.N`'s and `from_t3`'s phrase); `frame_N` would match `ux.N` but is
the library's first capital letter in a function name.

### 3.6 `ut3_unscale_coordinates`

Packed scales only: one array of shape exactly `(d, N)` (`N` the frame's), refused otherwise (`TypeError` for a
container, naming `packing.pack_vectors(scales, N=<N>)`; `ValueError` for a shape); a ragged `x` refused naming
`t3_unscale_coordinates` (its own check: `data_preparation` does not import the engine; the words follow
`_require_layout`'s). The scales are selected with the mode mask (`np.arange(N) < shape[i]`) and the Tucker supercore
with its own masks (the down mask on the rank axis and the mode mask), **before the cast**, then multiplied: the
output's padding is `+0.0` on both axes (today the rank padding of the supercore passes through), and junk in either
padding, `inf` and `nan` included, reaches nothing. **The TT supercore is selected with its masks** (the left bonds
and the down mask, ruled on F3: "exact zero in every output's padding" has no exception; it is the input's echo, as the
`'w'` echo is the engine's); its real slots are returned as given. The shape and the masks are returned as given.
The precondition for the frontend's `scales` is the data's: anything in the padding.

### 3.7 `pack_batch`, the oracle, the backend batch

- **`pack_batch(batch, N=None)`** packs a ragged batch once, and only that (G3: one operation, one return type; the
  frontend's `pack()` refuses a packed batch, D7): a member already packed, or a mix, is a `TypeError` naming the
  member ("the batch is ragged: y is one array (packed already)"); **a batch with no per-mode member** (no sample, and
  for probe no `y` and no full weight: one made for `data_metric` alone) is a `ValueError`, "there is nothing to pack",
  where today it is a raw `IndexError` (K4's leftover, decision 121); with `N=None` the width is the largest of its
  ragged members (the sample's, or `y`'s, or the full weight's), so a probe batch of `y` alone packs (today it read the
  sample and fell over). The checks it makes today (the modes' sizes agree, `N` not below a width) stay.
- **The oracle's own sums on a uniform frame** (`_y_metric_y_terms`): `y` and the full weight one packed array each,
  a container refused with a `TypeError` naming `uniform_fitting.pack_batch(batch, N=<N>)` (the batch is the unit a
  query takes); and the sample's form read by the engine's own uniform reader before `batch._W()` (D8), so that a
  ragged sample is refused alike whatever is asked (K3's rule on the ragged layer, decision 113).
- **The backend batch's `_W`** given a `PackedVectors` sample names its two ways back ("its .unpack() is the ragged
  form, its .array the packed one"; decision 134's C5, the raw-backend half that K5 touches).

### 3.8 What the frontend stops doing, and the reverse

- The uniform frontend methods keep their checks (`_require_packed`: a `PackedVectors`, its mode sizes, its `N`).
  The `N` comparison is also the engine's (the packed sample's `N` against the frame's): **kept on purpose** (D9), since
  it runs first and names the frontend's fix (`PackedVectors.pack(..., N=x.N)`); the mode sizes only the frontend can
  check (G1).
- `UniformTuckerTensorTrain.unscale_coordinates`' own shape check (row U6 of K4, `scales.ndim != 2`) **goes**: the
  backend now checks the exact shape `(d, N)` (D9); the user sees the backend's words, as for every engine refusal
  reached through a frontend method.
- The frontend's batch `pack()` reads the ragged members' widths for `N=None` (K4's S1) and keeps doing so (it needs
  them for the `PackedVectors`' mode sizes); the backend now does the same for its own users.
- Nothing new is checked by the frontend because of K5.

### 3.9 What K1 to K4 left to K5, item by item

| item | source | K5 |
|---|---|---|
| selection masking in the engine, before the cast | K1 (decision 43; `K1_part5_PLAN` §4), plan §3.2 | **in K5**, §3.1 (part S) |
| `inf` and `nan` in the padding of the data; the texts' promise | decision 118 (b), K4's texts | **in K5**: the junk matrix (§5), the texts (prose §4) |
| the rule "a size of 1 only on a stack axis" stated twice (engine and `packing`'s core) | decisions 64, 85 (b) | **in K5**: the engine calls the core (D5) |
| the block weight's two statements | `K1_part5_PLAN` §4 (review r1 (a)); K2 table | **in K5**: the engine calls `jets._read_block_weight` (D5) |
| the engine's own reading of `C` | K2 table | **in K5**: `frame_stack_shape` (§3.3) |
| the engine's remaining container refusals to the exception rule | decision 97, `K3_DESIGN_NOTE` §3.7 | **in K5**, §3.2's table |
| the packers' re-export from `ut3_operations` removed | decisions 85 (e), 87 | **in K5**; released names: §3.10 row B18, B19, P19's note |
| `pack_batch`'s raw `IndexError` on a batch with no per-mode member | decision 121, `K4_DESIGN_NOTE` §3.5 | **in K5**, §3.7 |
| a bool beside integers in a uniform index | decisions 106, 112 | **in K5**, closed by construction (§3.2) |
| the objects with no edge given as a `PackedVectors`; raw-backend refusals not naming `.unpack()` | decision 134 (C5: "K5 or K6") | **split:** the engine's (a held apply or entries `c` given a `PackedVectors`: today "the held Jp has shape ()", E7) and the backend batch's `_W` in **K5** (the code K5 rewrites); `jets.prepare_*_derivative_data`'s and the probe metric's refusals in **K6**, with the helpers K6 rewrites; the old call form's entries index given a `PackedVectors` (`tuple(index)` in `_old_fit`) is **P17's** (the translation is deleted there; not widened, decision 134 (a)) |
| `check_coordinate_scales`' exception type | `K4_partR_HANDOVER` §6 (O7) | **K6** (with the helpers; not touched by K5) |
| a function for a uniform frame's padded width | decisions 91, 136 | **in K5**, §3.5 (O1) |
| the apply and entries cases of `TestKpAtTTSlack`, before the masking changes | decision 11 | **in K5, part T** (§5.1 item 6) |
| the call-site floor of the scan tests (`> 90`, 113 at K0) | decision 18 | **measured:** not reached: `test_contractions_interpreter` (`len(sites) > 90`) and `test_contractions_sharding` are green on the prototype; the data-space steps call `jets._metric` and reductions, no contraction site goes |
| the hygiene control's patch points follow K5's masking points | K0's carry | **in K5**: the patch points stay `_UNIFORM_MASKS` and `_mask_variable` (§3.1) |
| the engine's and the steps' signatures (the engine's 9 `typ.Any`s of decision 89) | decisions 89, 92; `K3_partA_HANDOVER` §6 | **in K5**, §4 (prose §1) |
| the texts promising finite junk only | K4's F3 | **in K5**, prose §4 |
| `docs/uniform_equivalence_contract.md`'s "packedness mirror" section | `K4_partR_HANDOVER` §7 | **in K5**, the definitional lines (prose §5); the narrative P19's |

### 3.10 What a user of 2026.5.0 meets (`k5/released_rows.py`; record `k5/released_rows_records.txt`)

Each row run on `git archive v2026.5.0` (its argument orders: `ut3_probe(ww, data)`, the transposes `c` first), on
today's tree and on the prototype (today's orders). The released functions that still exist by name:

| row | call | 2026.5.0 | today | after K5 |
|---|---|---|---|---|
| B1 | `ut3_probe`, ragged `ww` | a tuple of 3, the dense values | the same | `TypeError` naming `packing.pack_vectors(ww, N=6)` (E1) |
| B2 | `ut3_probe`, packed `ww` | the packed array | the same | the same |
| B3, B4 | `ut3_apply`, ragged / packed | the values | the same | E1 / the values |
| B5, B6 | `ut3_entries`, index array / tuple | the values | the same | the values / `TypeError` naming `pack_index` (E2) |
| B7, B8, B9 | `ut3_probe_corewise_transpose`, ragged `ww` and `c` / packed both / packed `ww`, ragged `c` | blocks | blocks | E1 / blocks / E5 naming `pack_vectors(Jp, ...)` |
| B10, B11 | `ut3_apply_corewise_transpose` ragged `ww`; `ut3_entries_corewise_transpose` tuple index | blocks | blocks | E1; E2 |
| B12, B13 | `utv_probe`, ragged / packed | tuple / packed | the same | E1 / packed |
| B14, B15 | `utv_probe_transpose` ragged; `utv_apply` ragged | blocks; values | the same | E1 |
| B16 | `ut3_probe_corewise_hessian`, ragged `ww` and `c` | blocks | blocks | E1 |
| B16b | `ut3_probe` given a ragged point (today's tree only) | | the engine's ragged-sample `TypeError` (wrong words: it is the point that is ragged) | `TypeError`: "ut3_probe is the uniform layer's function ...; for a ragged object call probing.t3_probe" |
| B17 | `ut3_full_sum` | the sum | the same | the same |
| B18, B19 | `ut3_operations.pack_vectors`, `unpack_vectors` | the packers | the same (re-exported) | `AttributeError` (moved to `packing` in K2) |
| B20, B21 | `ut3_operations.is_packed`, `pack_if_ragged` | the helpers | the same | `AttributeError` |
| B22 | `uniform_fitting.pack_sample` | packs (released signature `(name, sample, N)`) | packs (`(kind, order, sample, N)` since P16) | `AttributeError` |

**No silent reinterpretation**: every released call either gives the numbers it gave or raises, naming the fix (the
three `AttributeError`s are names that moved or went, for P19's upgrade note: `packing.pack_vectors`,
`packing.unpack_vectors`, `uniform_fitting.pack_batch`). Searched for, and not found: a packed object read as ragged or
the reverse (the container decides, before any shape is read); a ragged point read as a uniform one by its count
(`frame_form` reads the layout first). **Note for P19:** the released argument orders of these functions changed in
the P slices (not K5's); the rows show only what K5 changes.

---

## 4. The texts

`k5/prose_edits.md`: §0 every refusal K5 adds or changes (function, condition, exception, exact message); §1 every
signature K5 writes or changes, as it will stand; §2 the twins' module docstrings and each twin's docstring in full;
§3 the engine's texts in full (the module docstring's "The uniform layout" paragraph, the engine's docstring
paragraphs, `frame_padded_width`, `_masked`, the steps' comments); §4 the other library texts that change (in full where
short, as exact replacements); §5 the pages' definitional lines; §6 the text scan classed (121 lines). Each docstring
describes the tree it is in and names no slice or part. **Written in full:** §0, §1, §2, §3 and the doctests that change (run on the prototype: `k5/doctests_run.txt`). **As exact replacements, the sentence or paragraph in full:** §4, §5. Not written: the new tests' docstrings (the build's).

---

## 5. The tests

### 5.1 New tests, and what each is checked against (never the engine against itself for a value)

1. **The junk matrix, against ragged** (`tests/test_sampling_uniform.py`, `TestEquivalence` and `TestHeld` extended).
   `UniformCase` gains `junk`: `'finite'` (today's `GARBAGE` times a normal draw) and `'hostile'` (`+inf`, `-inf` and
   `nan` in different padded slots of the same call, by the sign and size of a normal draw: a selection that lets any
   of the three through fails it; the reviewer's F9, ruled for O3), written into **every padded slot of every input**: every store (or the point's two), `V`, `H`, `Vc`,
   `D_dot`, `L_dot` (today's `packed`), the sample's mode padding, a probe `y` and full weight (`garbage_padded`), and
   every held variable (`TestHeld`'s `dirty`). The covering design (81 cases: the nine stack configurations, the four
   jet cases, the three kinds, the two call types) runs **twice in the always-on tests** (`'finite'`, `'hostile'`;
   twice today's 32 s) and **four times in the slow tier**, value by value (`0.0`, `1e3`, `inf`, `nan` each alone, a
   `junk` of one value), so that a failure at a release is told by value (O3, ruled). **The oracle is the ragged engine on each
   element's own ragged objects** (the case draws them first and pads them; nothing is derived from the uniform
   result), compared element by element with the real block read off the ragged result's shape and **every padded slot
   of every output exactly `0`** (`check_real_and_zero`; `relative_error` of a `nan` fails, so a non-finite real block
   fails too). The data-space steps differ between the layers (one packed operation against a loop), so ragged is a
   real oracle for what K5 changes. **The `'w'` echo joins the names** of probe and apply: mode by mode, the ragged
   sample's values in the real block (its jet sizes a prefix: a mode with fewer jet slots has zeros after them) and
   exactly `0` in the padding.
2. **Junk is never read** (`TestJunkIsNeverRead`, new, same file): for a subset of the covering design (each
   configuration once per kind), the `'hostile'` call (the slow tier: `inf` and `nan` each alone) is **bitwise the call
   with `0.0` in every padded slot of every input**, every output, each junk array written into a copy of the clean array's own layout (the
   testing note's rule for a bitwise comparison). This is the selection's property (it never computes on a padded
   slot), stronger than item 1's tolerance; the value check stays item 1's.
3. **The cast** (decision 43): a float32 frame, a float64 full weight and `y` with `1e200` in their padding: `f`, `g`,
   `JtJp` finite and equal (to float32 rounding) to the call with zero padding; today `f` is `nan`.
4. **The gradient through the selection** (`tests/test_dispatch.py`): `jax.grad` of `f` with respect to `y` and to the
   full weight, `inf` in their padding: finite, exactly `0` in the padding, and its real block that of the ragged
   engine's `jax.grad` on the unpacked data.
5. **The twins and the oracle on packed operands with junk** (`tests/test_sampling_typed.py`,
   `tests/test_transposes_typed.py`, `tests/test_oracle_data_space.py`): each of the 17 twins with `inf` and `nan` in
   the padding of its per-mode arguments and of the point, against its ragged twin on the unpacked operands (per
   element; a probe result unpacked with `x[2]`), the result's padding exactly `0`; `ut3_full_sum` against
   `np.sum(x.to_dense())`. The oracle's `f`, `g`, `y_block_sumsq`, `f_resolution` with `inf` in a packed `y`'s and full
   weight's padding: finite, equal to the ragged query's (K1 part 4 could not test this: decision 72 (b)).
6. **`TestKpAtTTSlack` for apply and entries** (decision 11), **added in part T, on the unchanged library**: the class
   parametrized over the three kinds (probe and apply at `(2,)`, entries at `()`). Measured now on today's tree and on
   the prototype (`k5/kp_slack.py`, record in `k5/battery_record.txt`): the check passes for all three; the first negative control (no
   direction masks, no exit mask) bites for all three; **the second (no sample mask on `N`, no exit mask) bites for
   probe and apply, not for entries**: the entries index has no edge, so nothing of the sample is masked and the
   control has no subject. The entries row of the second control is therefore not written; its docstring says why.
7. **`frame_padded_width`** (`tests/test_sampling_variables.py`): the four frame forms (a uniform frame and point give
   their `N`, equal to the frontend's `ux.N` and `UT3Frame`'s; a ragged frame and point raise F1); padded wider than
   the largest mode (`from_t3(x, N=9)`). **A backend user's walk** (`tests/test_packing.py`): check the ragged data
   (`packing.check_vectors`, `check_probe_data` with `frame_shape` and `frame_stack_shape`), pack with
   `pack_vectors(..., N=frame_padded_width(frame))`, call `ut3_probe` and `utv_probe_transpose`, unpack with
   `frame_shape`: the values the ragged twins give on the ragged objects; the module imports no frontend name.
8. **`ut3_unscale_coordinates`** (`tests/test_data_preparation.py`): against `t3_unscale_coordinates` on the ragged
   tensor (dense, per element of a stack), `inf` and `nan` in the scales' padding and in the Tucker supercore's
   padding (rank and mode) and in the TT supercore's; both outputs' padding exactly `0` (the real blocks from the
   ragged result's core shapes), the TT supercore's real block bitwise the input's; S1 to S3 (S2 with a ragged
   sequence and with a `PackedVectors`).
9. **`pack_batch`** (`tests/backend/test_uniform_fitting.py`): each member packed alone (the sample; `y`; the full
   weight), everything else good: B1 for each (the isolation rule of the testing note); a batch with no member: B2; a
   probe batch of `y` only at `N=None`: packed to `y`'s largest width; the packed members against a hand-written pad
   (`np.zeros` and slice assignment in the test, not `pack_vectors`).
10. **The refusals** (`tests/test_ragged_sequences.py`, the layer's refusal file, a class `TestTheUniformBackend`): every
   row of prose §0 (E1 to E13, T1 for each of the 17 twins, S1 to S3, B1 and B2, O1, O2, W1, F1): the exception type,
   the words before the first `;` exactly, and **the named fix run** (the packer the message names, with the `N` it
   names, turns the refused call into the right answer: K4's practice). Each input good in every respect but the one;
   for E8 and E9 each supercore alone, given as a tuple of cores **of their ragged sizes** and of the padded sizes (F5).
   **A `PackedVectors` row for every argument of a packed-only row** (E1 to E5, E8 to E10, S2; the class imported
   from the frontend in the test only): the words "got a PackedVectors (its .array is the packed array)", and its
   fix run (`.array` passed) (F1).
11. **The program-size gate** (`tests/test_dispatch.py`, `TestTheProgramIsTheSameInD`): the 16 cases of §2.4, at `d = 3`
   and `5`: the optimized program's instruction count the same, and the traced program's equation count the same
   (the shape reads, D11). A count, not a number: the counts differ by jax version, their sameness in `d` does not.
   Skipped without jax.
12. **The values against the tree before K5**: evidence, not a permanent test (the battery, §2.5; rerun in the build
   on the built tree against `614676f9`). The permanent check of the values is item 1's.
13. **The packed data-space steps against the dense reference** (`tests/test_sampling_uniform.py`, F6): item 1's oracle
   shares `jets._metric` with what it checks (D12), so one uniform engine case is checked against
   `sampling_definitions` (no shared code): `f`, `r_block_sumsq`, `g`, `Jp_norm_sq` of the probe kind, both weights,
   `K` and `C` present, **sizes that coincide** so that a swap cannot pass (`d = n + 1` with `order = (n,)`, `W` of size
   `d`, `K` of size `d`); and one where the sizes differ by mode and by axis (the frame's `N_i`, the jet sizes per mode),
   so that a left-alignment error shows by shape.

**What K5's tests leave for K7, and must not pre-empt.** K7 makes the hostile fixture the default of the tests'
helpers (`UniformCase`, `garbage_padded`, the frontend's `_fits`) with an opt-out for the tests of canonical output, and
adds the coverage meta-test over the public uniform sampling surface. K5 adds `junk` as a parameter with today's
default (`'finite'`), and its new tests name their junk explicitly; it does not change the helpers' defaults and writes
no registry of cases. **One opt-out K7's hostile default will need** (F8): `TestKpAtTTSlack`'s negative controls
keep finite junk (with `inf` or `nan` there, the control's "the padding is not zero" fails on the junk itself, not on
the missing mask); the build says so in their docstrings, and K7's default must leave them an explicit finite
`junk`.

### 5.2 The tests that break, and how each is converted

From the record of §2.2 (48 nodes) and the scan of §2.1 (A).

**Part T (33 nodes, the call form only, on the unchanged library; each converted test computes the same values):**

- *A ragged object handed to the uniform backend* (23): the sample, `y`, a held `c` or the scales packed in the test
  with `packing.pack_vectors(..., N, len_P=m)` (`pack_index` for an index) at the call, the expected values unchanged;
  a test whose oracle is the ragged result of the same call unpacks the uniform result with `packing.unpack_vectors`
  where it compared tuples. The engine's own tests (`test_engine_data_space`, 7) build their uniform calls from a
  packed sample in their `setUp`. **The masked-subject rule** (K4's F14): a converted test whose subject is a later
  check must still reach it, so each converted node's failures are compared by kind before and after (none of the 23
  asserts an exception: measured by reading their failure texts, all E1, E3, E5, O1 at the call).
- *The tests' own uses of the deleted names* (the 12 sites of §2.1 A outside the subjects, and the 4 nodes reached
  through `uo.pack_vectors`): `packing.pack_vectors` / `unpack_vectors` / `form_of(...) == 'packed'`; the harness
  `tests/_derivative_data.py:38` (`is_packed`) and `tests/test_sampling_uniform.py`'s `UniformCase` (`pack_if_ragged`
  of a ragged sample) are the two that most nodes reach.
- *A packed batch packed again* (5): the test packs the ragged batch once (on today's library `pack_batch` returns a
  packed batch as it is, so the values are the same).
- `test_jax_absent`'s script: its `prep.ut3_unscale_coordinates(ux.data, scales)` packs the scales.
- `TestKpAtTTSlack` for apply and entries (§5.1 item 6), new nodes.

**Part R (15 nodes: the subject changes):**

- *Deleted with their subject* (3): `test_packing::TestTheModule::test_the_re_exports_are_the_same_functions` (replaced
  by an assertion that `ut3_operations` has none of the four names), `backend/test_uniform_fitting::TestPackSampleAndData::
  test_the_forms` (its `pack_sample` rows deleted; its `pack_batch` rows kept), `test_sampling_uniform::TestPackedJets::
  test_pack_vectors_with_jet_axes` (its `pack_if_ragged` lines deleted; its `pack_vectors` rows kept).
- *Turned into refusal tests* (2): `test_a_ragged_sample_is_packed_by_the_engine` (E1, with its fix run: the packed
  call equals the ragged twin), `test_the_engine_s_rule_when_the_engine_is_not_asked` (O1's words; its packed half
  kept).
- *Exception types and words* (5): `test_sampling_graph`'s held `f` as a tuple and `test_sampling_apply`'s held `z` as
  a tuple: `TypeError` (E6), recorded as the layer's rule carried to the engine (decision 97), not a weakening; the
  refusal table of `test_ragged_sequences` (D5: `the data y of the apply kind is one array, of the type of z`); the
  stack check's `U has shape` (E11); `test_frontend_sampling`'s packed sample of too few axes (E14's words).
- *Behaviour changed on purpose* (1): `test_data_preparation::...::test_packed_scales_are_the_ragged_ones`: "within
  each `Ni` every entry, rank padding included, is the input's times the scale" becomes "the real block is the
  input's times the scale, and the rank padding is zero" (§3.6), with the rank padding written as junk (`inf`) in the
  input.
- `test_import_graph` (1): `data_preparation`'s set becomes {`common`, `jets`, `packing`}; a new assertion that the
  engine, `fitting`, `ut3_sampling` and `utv_sampling` do not import `ut3_operations`.
- The scan of the tests for `pack_if_ragged`, `is_packed`, `pack_sample`, `ut3_operations.pack_vectors` /
  `unpack_vectors` finds none after R (`k5_sites.py`, section A, on the built tree; doctests and pages included).

**Module doctests** (`ut3_probe_corewise_hessian`, `ut3_unscale_coordinates`): converted in R with the texts (prose §2, §4).

### 5.3 Mutations (in a scratch copy, `python -B`), each with the test that must kill it

| # | mutant | killed by |
|---|---|---|
| M1 | `_masked` back to a product | item 1 (`inf`, `nan`), item 2 |
| M2 | the entry selection after the cast | item 3 |
| M3 | the `'w'` echo not selected | item 1 (`'w'`) |
| M4 | the exit selection removed | item 1 (the padding of outputs), `TestKpAtTTSlack`'s controls |
| M5 | the sample's entry selection removed (`_UNIFORM_MASKS['w'] = ()`) | item 1 (`inf` in the sample's padding) |
| M6 | the zero `np.float64(0)` in `_masked` | `test_dispatch`'s float32 rows (the result dtype) |
| M7 | `_modes`' `lead` taken as `0` for a packed array | item 1 (`f`, `r_block_sumsq`, `w_tilde`) |
| M8 | `w_one_hot_step` without the engine's wrap of a negative index | `TestTheIndex` (a negative index, `'w'`) |
| M9 | a per-mode loop back in `_weighted_sum` | item 11 |
| M10 | each refusal E1 to E10, B1, B2, O1, O2, S1 to S3, F1 deleted (one at a time) | its row in item 10 |
| M11 | `_require_layout` removed from one twin (each in turn) | its T1 row |
| M12 | `ut3_unscale_coordinates` without the supercore's selection | item 8 (the rank padding) |
| M13 | `_y_metric_y_terms` selecting after the metric | item 5 (the oracle's `inf` rows) |
| M14 | `frame_padded_width` returning `max(shape)` | item 7 (`N=9`) |
| M15 | the engine's `_check_data_space` with `size_one=('W', 'C')` for `y` | `test_engine_data_space`'s `y` exact on `W` |


---

## 6. Pages and examples

**Pages.** Module doctests that break on the prototype: two (`ut3_probe_corewise_hessian`, `ut3_unscale_coordinates`), both rewritten in the prose and run. The pages' doctests: none red (48 run one by one).
Definitional lines changed in K5 (prose §5): `docs/uniform_equivalence_contract.md`'s vector I/O section,
`docs/naming_conventions.md:219-221`, `docs/glossary.md:113`. The narrative (the testing note's "finite garbage",
`uniform_masks_vs_ranks.md`, the contributor notes of the text scan's FINITE and PRODUCT lines, the upgrade note) is
P19's, listed in prose §6.

**Examples:** none red; the three uniform examples print exactly the lines of the tree before K5 (timing aside); their packing line is P17's (they use the 2026.5.0 call form, which the translation packs).

---

## 7. The order of the work, the parts, the evidence

### 7.1 Parts

**Part T: the tests first, on the unchanged library** (K3's part T; `K_ARC_DECISIONS.md` 98). Today's uniform backend
accepts the packed form everywhere, so every test that hands it a ragged object is converted to the packed form and
stays green before any library line changes; `ut3_operations.pack_vectors` / `unpack_vectors` imports become
`packing`'s; the tests' helpers stop calling `pack_if_ragged` and `is_packed` (`packing.pack_vectors`, `form_of`);
`TestKpAtTTSlack` gains apply and entries (§5.1 item 6, against the engine as it is, before the masking changes).
**Not in T:** the tests whose subject K5 deletes or whose words or exception type K5 changes (they cannot pass on both
libraries; listed in §5.2 as part R's), and the new tests of S and R. **Evidence:** the same nodes and subtest labels
before and after the conversion on the unchanged library (the tally); the values each converted test computes, node
by node on the real modes (K4 part T's witness, `k4/reviewer_tools`), equal; the same mutant kills on the unchanged
library with both sets of tests; the list left for R recorded by a run of R's shim (the prototype), not predicted.

**Part S: the selection and the single operations** (values unchanged, bytes may differ). The engine's entry and
exit selection (§3.1), the `'w'` echo, the cast after the selection; the data-space steps and `w_one_hot_step` as one
operation; the shape reads off whole supercores and `C` by `frame_stack_shape`; `ut3_unscale_coordinates`' selection
(its scales still accepted in both forms until R); the tests of §5.1 items 1 to 4, 6's controls rechecked, 11.
Nothing is refused that ran before, and no message changes, so every test of T stays green. **Evidence (different
from R's):** the battery against the tree before K5 (equal values; the signed-zero class asserted to differ only in
zeros; the rounding class by name, bounded); the junk matrix (`battery.py junk` and §5.1 items 1 and 2); the gate
(§2.4) and the jaxpr count; the suite node by node against part T's (only new nodes); mutants M1 to M9.

**Part R: the refusals and the removals.** The twins' layer and their packed-only texts; the engine's uniform
refusals (E1 to E13), `_check_form`'s `TypeError`s, the rules stated once (D5); `ut3_unscale_coordinates`' packed-only
scales; `pack_batch`; the oracle (O1, O2); `_W` (W1); `frame_padded_width`; the deletions (`is_packed`,
`pack_if_ragged`, the re-export, `pack_sample`); the translation repointed; every text (prose §2 to §5); the tests left
for R and §5.1 items 5, 7 to 10. **Evidence:** the refusal table, each row with its named fix run; the released rows
(§3.10) against the prototype's record; the surface diff (removed: four names of `ut3_operations`, `pack_sample`;
added: `frame_padded_width`); the import graph (`data_preparation` → {`common`, `jets`, `packing`}; the engine,
`fitting`, `ut3_sampling`, `utv_sampling` no longer import `ut3_operations`); the text scan (prose §6); mutants M10 to
M15; Sphinx `-W` and the built pages read for the roles K5 writes (`nitpicky` is off: a role to a deleted name renders
silently; the scan greps for `:py:` roles naming the deleted names); the 14 examples' output identical to the tree
before K5; the floor environment on the changed test files.

Each part is a set of step scripts in `k5/steps/` that take the tree's root and assert each replacement once
(`k4/steps/` the model), with `remake.sh` rebuilding a part from its base commit, built on a scratch copy and then run
on the working tree; committed to a side branch `k5-wip` by the orchestrator, squashed at the end.

### 7.2 Each part's expected state

- **After T:** the suite as before K5 (1,991 nodes passing at K4's end; T adds the two `TestKpAtTTSlack` kinds' nodes,
  about 4), no red.
- **After S:** green; new nodes only (items 1 to 4 extend existing nodes' subtests; 2, 11 are new classes).
- **After R:** green; the nodes K5 deletes with their subject (`pack_sample`'s and the re-exports' tests: §5.2) gone,
  the refusal and walk nodes new.

### 7.3 The gate and the evidence at the end

The full gate at `-n 2` (`run_gate.sh --detach`: the suite with `-v` for the tally, the module doctests, the
quickstart, the pages one by one, the examples, Sphinx `-W`), **the slow tier serially** (the plan's §8 names K5: the
optimizers' path through the engine changes), the tallies by node and subtest label against K4's final run
(`k4/partR_records/partR_final_suite_v.log.gz`, one subtest short of the committed tree's: R8's row) and each part's
against the one before; the values node by node for T and S; the gate and the jaxpr count; the surface diff; the
import graph; the mutants of §5.3 by the builder and by the reviewer; the floor (the changed test files on `tttt`);
Sphinx and the built pages read; the 14 examples; the `typ.Any`s removed and left (prose §1's list, by the `any_table`
tool of K1).

---

## 8. Decisions (mine; each with its reason)

- **D1. Selection on the input's own module and dtype, before the cast** (§3.1). `where(mask, x, zeros((), x.dtype))`
  with `x`'s own array module: no promotion (NEP 50 on numpy 2; value-based casting on numpy 1.x), no move of a numpy
  input onto jax before the dtype is chosen. Then the existing cast. The alternative, selecting after the cast with the
  result module, is what decision 43 measured failing (`1e200` becomes `inf` in the cast). Measured:
  `cast.py` on the prototype, `f` finite and bitwise the clean call's (today `nan`).
- **D2. The `'w'` echo** of probe and apply is the sample as the engine read it, selected, in the sample's own dtype,
  not cast (it is the one output the engine does not compute; casting it would change what it returns today for clean
  input, and the plan asks only that its padding be zero). Bitwise the given sample on clean input (§2.5's battery has
  `w` in the bitwise class).
- **D3. Three parts, T, S, R** (§7.1): the selection's evidence (values equal, junk never read, the gate) is not the
  refusals', and S changes no message and refuses nothing, so T's tests stay green through it.
- **D4. The helper keeps its name `_masked`**, its body selection; `_UNIFORM_MASKS` and `_mask_variable` stay the two
  places the masks are stated: `TestKpAtTTSlack`'s negative controls patch exactly those (K0's carry: "the hygiene
  control's patch points must follow K5's masking points"). Measured: the controls behave the same on the prototype
  (§5.1 item 6).
- **D5. The rules of `y`, the full weight and the block weight stated once** (decisions 64, 85 (b), the K2 table): the
  engine calls `packing._check_against_z` (through a five-line private adapter that reads the expected shapes off its
  setting: per mode on a ragged frame, whole on a uniform one) and `jets._read_block_weight`; `_check_y`,
  `_check_full_weight`, `_check_block_weight` and `_data_space_arrays` go (about 100 lines). **Cost:** the engine's
  words for these refusals become the checkers' (no `sampling_variables:` prefix on the data's; the block weight's with
  it); the exceptions do not change. The tests that match the old words: one node, `test_ragged_sequences::TestTheRefusals::test_the_table` (two rows: an apply and an entries `y` given as a tuple), measured on the prototype.
- **D6. The refusal of a ragged direction or `Vc` on a uniform frame names the converters**
  (`ufv_conversions.t3variations_to_ut3variations`, `ut3_conversions.t3_to_ut3`), not a packer: a direction is a
  per-site object of the frame's own layer (plan §1.1), not a per-mode object; there is no `pack_vectors` for it.
- **D7. `pack_batch` packs a ragged batch, and only that** (B1, B2): a member already packed was "kept as it is"
  today, a quiet mirror; G3 (one operation) and the frontend's `pack()` (which refuses a packed batch) agree; a mixed
  batch (one member packed) is refused rather than half-packed. `N=None` reads the widths of every ragged member, so a
  probe batch of `y` alone packs (the frontend's own workaround, K4's S1, keeps reading them for its mode sizes).
- **D8. The oracle's own sums on a uniform frame read the sample's form by the engine's uniform reader** (O2), as
  `_require_ragged_engine_sample` does on the ragged layer (K3, decision 113): a query for `y_block_sumsq` alone would
  otherwise read `W` off a ragged sample on a uniform frame and accept it.
- **D9. The frontend's `N` comparison stays; its own `(d, N)` check of `scales` (U6) goes.** The `N` comparison runs
  first and names the frontend's fix (`PackedVectors.pack(..., N=x.N)`), where the engine's names the backend's: kept
  as a deliberate second statement on one path, the cost two static integer comparisons. U6 states exactly what the
  backend's S3 states, in the same terms (an array shape): one statement, the backend's.
- **D10. `utv_sampling._remasked_transpose_output` keeps its multiply.** It attaches the result tangent's masks
  (the frame's gauge masks, a different table from the engine's exit masks) and multiplies the engine's output, which
  is finite and already zero there: no junk reaches it, and selection would change nothing but signed zeros.
- **D11. The shape reads pinned by the traced program's size** (§2.4), counted recursively through every sub-jaxpr
  (F7): the optimized program cannot see them (XLA removes the slices), the jaxpr can; today every case grows with `d`, on the prototype none.
- **D12. The data-space steps keep one code path for both layouts**, the form read off the operand (`_modes`'s two
  branches): the ragged loop and the packed operation share the metric (`jets._metric`, which already takes the whole
  table against a packed array), so the two layouts cannot drift.
- **D13. The bool beside integers in a uniform index** (decision 106) is closed by the container refusal (E2) and the
  dtype check: no scan of the leaves is added.
- **D14. `ut3_full_sum` checks its layer** and names `t3_operations.t3_sum` (it is in `ut3_sampling.__all__`, a typed
  face of the engine: plan §1.5).
- **D15. Junk in the cores.** The engine selects the cores' padding away like every other input, so a sampling call
  is robust to `inf` there too, and the tests say so (§5.1 items 1, 2); **the texts promise only what the plan
  promises** (§1.3): the padding of data may hold anything, the padding of a uniform tensor's cores must be finite
  (the rest of the uniform library multiplies).

---

## 9. Open points (each with a recommendation; **M** marks the maintainer's)

All five are ruled (the orchestrator, round 1); the note is designed with the rulings.

- **O1 (M). The name of the frame's padded-width reader:** `sampling_variables.frame_padded_width(frame) -> int`, a
  `TypeError` on a ragged frame (§3.5); it reads the Tucker supercore's last axis, the only store that carries `N`.
  **Ruled: put to the maintainer with this name; designed with it** (a rename is mechanical). The reasons for the name:
  it says what it returns in the library's own words ("padded width" is the phrase of `PackedVectors.N`, `from_t3(N=)`
  and `pack_vectors(N=)`) and sits beside `frame_shape` and `frame_stack_shape` by the same stem; the alternatives were
  `frame_N` (the library's first capital in a function name), `frame_width` (ambiguous beside the ranks' widths),
  `frame_padded_N`. The reviewer confirmed it.
- **O2. The engine's data-rule refusals lose their `sampling_variables:` prefix** (D5). **Accepted.**
- **O3. The junk matrix: two always-on runs** (`'finite'` and `'hostile'`, `+inf`, `-inf` and `nan` mixed in the
  padding of one call), **the full matrix value by value in the slow tier** (`0.0`, `1e3`, `inf`, `nan` each alone).
  **Ruled** (§5.1 items 1, 2).
- **O4. The program-size gate a permanent test** in `tests/test_dispatch.py` (§5.1 item 11). **Accepted.**
- **O5. `pack_batch` refuses a packed member** (D7). **Accepted.**
