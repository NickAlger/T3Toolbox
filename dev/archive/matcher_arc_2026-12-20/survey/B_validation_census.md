# B. Census of existing validation, and what happens without it

Scope: read-only survey of the working tree as of 2026-12-03 (branch `k4-wip`, uncommitted changes in `backend/packing.py`,
`sampling_variables.py`, `probing.py`, `fitting.py`, `optimizers.py`, `tucker_tensor_train.py`, `uniform_*`). Nothing outside
`dev/validator/` was touched; no tests were run. Everything below is reproducible from:

| script | output |
|---|---|
| `dev/validator/tools/inventory.py` (`--dump` writes `inventory.json`) | `tools/inventory_output.txt` |
| `dev/validator/tools/categorize.py` | `tools/categorize_output.txt`, `categories.json` |
| `dev/validator/tools/validation_dominated.py` | `tools/validation_dominated_output.txt` |
| `dev/validator/tools/unvalidated.py` | `tools/unvalidated_output.txt` |
| `dev/validator/experiments/exp_mistakes.py`, `exp_followups.py`, `exp_frontend.py` (+ `harness.py`) | `experiments/*_output.txt` |

Run any as `PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python <script>`.

**One premise correction up front.** The brief said `t3_probe` (`backend/probing.py:53`) has no validation. In this tree it does,
by delegation: `t3_probe`, `t3_apply` (`apply.py:38`), `t3_entries` (`entries.py:47`) and every `ut3_*`/`utv_*` sampling
function are two-line wrappers around `sampling_variables.sampling_variables(...)`, whose `_check_stacks`
(`sampling_variables.py:1122`) and friends do the checking (the graded-messages work, not yet committed). The unvalidated side
is the *rest* of the backend (section 5).

---

## 1. Inventory

AST scan of all 51 `.py` files in `t3toolbox/` (`inventory.py`). Counted: every `raise`; every `assert`; every call whose callee
name matches `validate | check_* | _check* | _require* | _read_* | require | _is_member | _index_member | _form | ...`
(helper calls are by name regex, so they over-count slightly, e.g. `_form` is a predicate used inside checks).

- **`raise` sites: 590. `assert` statements: 0** (the library never uses `assert`). Helper calls: 388.
- Frontend (top-level `t3toolbox/*.py`) 206 raises; backend 384.
- Exception classes: ValueError 436, TypeError 121, NotImplementedError 11, RuntimeError 6, AttributeError 3, IndexError 2,
  KeyError 2, bare re-raise 2, plus 7 dynamic (`<expr>`, `inconsistent`, `_Underdetermined`). So 94% of refusals are Value/TypeError.

Raise sites per file (top 20 of 50 files; full list in `inventory_output.txt`):

| file | raises | helper calls |
|---|---|---|
| backend/sampling_variables.py | 50 | 17 |
| backend/packing.py | 49 | 47 |
| uniform_tucker_tensor_train.py | 38 | 40 |
| tucker_tensor_train.py | 37 | 34 |
| backend/optimizers.py | 35 | 22 |
| fitting.py | 33 | 21 |
| backend/contractions.py | 30 | 3 |
| backend/jets.py | 28 | 24 |
| frame_variations_format.py | 25 | 6 |
| backend/sampling_definitions.py | 24 | 4 |
| uniform_frame_variations_format.py | 23 | 7 |
| backend/uniform_padded_frames.py | 21 | 0 |
| backend/ranks.py | 18 | 0 |
| backend/geometry.py | 16 | 6 |
| optimizers.py | 15 | 8 |
| backend/padded_frames.py | 12 | 2 |
| shared_geometry.py | 10 | 17 |
| backend/common.py | 10 | 0 |
| manifold.py | 9 | 33 |
| backend/fitting.py | 9 | 20 |

Most-called helpers: `_form` 30, `safety.require` 28 (all guarded by `checks_active` 22), `_require_layout` 18, `_require_packed` 17,
`validate` 17 (all in `__post_init__`/tangent `validate`), `check_vectors` 15, `_read_order` 15, `_require_orthogonal_frame` 13,
`_check_core_directions` 12, `_check_same_tangent_space` 10, `_require_index_members` 9. `require_concrete_masks`
(`backend/common.py:780`, the HOST-mask guard) has 28 call sites.

Files with *zero* raises but heavy shape contracts: `backend/apply.py` (8 helper calls, delegating), `ut3_*`/`utv_*` sampling
wrappers, `tt_operations.py`, `t3_conversions.py`, `fv_conversions.py` (1 raise total).

## 2. Categories

Classification is a first-match regex over each raise's message plus function name (`categorize.py`), so counts are
approximate (about +-15%) and each check belongs to one category even where it enforces two. Known misfiles: `fitting.py:907`
and `:1101` (ragged-vs-uniform layer/geometry mismatch) land in "sharing"; `fitting.py:585` (same frame) lands in "numerical".
"Cost" = lines of the `if ...: raise` statement (median/mean over the category); a helper call costs 1 line.

| category | count | median/mean lines | representative sites |
|---|---|---|---|
| container kind (tuple/list vs array; ragged vs packed; wrong object type) | 126 | 3 / 3.4 | `corewise.py:63`; `backend/packing.py:257` (`pack_vectors`), `:474`; `uniform_tucker_tensor_train.py:378` |
| batch/stack-shape agreement or broadcast, incl. batch-member form | 72 | 4 / 4.1 | `backend/sampling_variables.py:1122` (`_check_stacks`, tuple equality, no broadcast); `backend/t3_linalg.py:52` (`t3_add`: `stack_shape mismatch`); `manifold.py:422` |
| sequence length (`len=d`, `d+1`) | 60 | 3 / 3.5 | `corewise.py:65`; `backend/packing.py:501`, `:606`; `tucker_tensor_train.py:891` |
| jet order / jet axes / residual-weight order dim | 54 | 3 / 3.3 | `backend/contractions.py:552` (`_read_order`); `backend/jets.py:1484` (`affine_jet`); `fitting.py:641` |
| rank / bond consistency (T3, frame, variations) | 39 | 5 / 4.3 | `frame_variations_format.py:537,545,554,563`; `tucker_tensor_train.py` (`validate`); `backend/t3_operations.py:166` (seam rank) |
| other / non-literal message | 36 | 2 / 3.1 | `safety.py:223` (`require`); `manifold.py:1350` |
| optimizer/fitting options and protocol conformance | 32 | 2 / 2.4 | `fitting.py:809`; `optimizers.py:353`, `:531` |
| mode size / shape agreement (a size equal across two arguments) | 29 | 3 / 3.3 | `fitting.py:271`, `:1007`; `backend/packing.py:519` (`vectors[i]` mode size N_i) |
| dtype (integer index, bool mask, bool flag) | 25 | 3 / 3.0 | `backend/packing.py:413`, `:479`; `uniform_frame_variations_format.py:1300` |
| rank-mask structure (uniform masks) | 23 | 3 / 3.7 | `uniform_frame_variations_format.py:1089` (`check_ufv_pair`), `:1308` |
| shared-factor groups / layer-geometry compatibility | 19 | 4 / 3.7 | `shared_geometry.py:121`; `backend/sharing.py:70` (`validate_sharing`); `fitting.py:907` |
| scalar parameter integer-ness / range | 18 | 3 / 3.6 | `tucker_tensor_train.py:2220` (`t3m oversample >= 1`); `backend/geometry.py:517` (`curvature_damping >= 0`); `backend/packing.py:200` (`_read_int`) |
| option string / enum | 14 | 3 / 3.4 | `tucker_tensor_train.py:2218` (`t3m method`); `manifold.py:1350`; `optimizers.py:288` |
| same-frame / same-tangent-space | 11 | 5 / 4.9 | `manifold.py:401-422` (`_check_same_tangent_space`, 3 raises); `uniform_manifold.py:246` |
| not implemented / unsupported (stacked point, partial sum) | 11 | 5 / 4.9 | `backend/optimizers.py:696`; `backend/fv_operations.py:725`; `uniform_tucker_tensor_train.py:1087` |
| numerical preconditions gated by safety (orthogonality, gauge) | 9 raises + 28 `safety.require` calls | 4 / 3.9 | `safety.py:219` (`require`), `:124`; `manifold.py` `_require_orthogonal_frame` x13 |
| control-flow / re-raise | 5 | 2 / 2.0 | `fitting.py:354`; `backend/contractions.py:279` |
| ndim / number of axes (standalone) | 4 | 3 / 2.8 | `backend/contractions.py:873` (`jet_contract`); `backend/entries.py:513` |
| host-numpy-vs-jax placement (uniform masks) | 3 raises + 28 `require_concrete_masks` calls | 6 / 5.3 | `backend/common.py:799`, `:660` |

Whole-library: median **3 lines per if+raise, mean 3.5**. ndim checks are mostly folded into the other categories
("too few axes" is part of the shape message), which is why the standalone ndim count is small. A single `validate()` is 25-70
lines because it chains ~8-10 such checks (section 4).

## 3. Style of refusals

**Exception-class rule** (packing.py module docstring, `backend/packing.py:68`: wrong container -> `TypeError`; wrong count, shape,
size, dtype -> `ValueError`). How widely it holds (message-keyword audit of the 557 Value/TypeError sites): of 121 TypeErrors,
about 64 are container-flavoured and the rest are wrong *object type* ("must be a TuckerTensorTrain, got X", scalar-only
divisor, non-integer scalar) -- the same spirit. The rule is violated in few places: ValueError for a container problem at
`backend/data_preparation.py:713,716` (`scales must be a tuple or a list ...`), `backend/jets.py:1579` (`affine_jet: direction %d must be a sequence`),
`backend/sampling_variables.py:1390`; TypeError for dtype at `backend/ranks.py:269` and `backend/uniform_padded_frames.py:63`
(`%s must be integers; got dtype`), where packing.py would use ValueError. The backend raises `IndexError`, `KeyError` or
`NotImplementedError` deliberately only in a handful of places (`sampling_variables.py` slots, `HeldVariables`).
Un-checked paths raise whatever the interior raises (section 5), so the *observed* class is not controlled.

**Message text** (557 literal messages): about 299 (54%) begin with a `function:` or `Class.method:` prefix; 188 (34%) contain `got ...`;
about 189 state the expectation ("must", "expected", "is a"); about 206 state a fix or name the right call ("pass ...", "pack ...",
"repack ...", "check it first"); only 24 name the offending *element* by index (`vectors[%d]`); 46 use the older two-line
`Inconsistent X.\n<a> = lhs != rhs = <b>` style (the `validate()` family and `t3_concatenate`). Two eras are visible:
the older frontend/backend style (terse, `Inconsistent ...`, no argument names, often no function name) and the
sampling/packing style (function prefix, names the argument and index, says what is expected, often the fix).

Ten verbatim messages across the styles:

1. `pack_vectors: N = 4 is below the width of vectors[1], 5 (N >= max(N_i): padding never cuts a mode)` (`packing.py:285`, ValueError; prefix, element index, rule, values)
2. `pack_vectors: vectors is the ragged form, a tuple or a list of d arrays; got %s` (`packing.py:257`, TypeError; prefix, expectation, got)
3. `sampling_variables: every input must have the sample stack W, read off w[0]: w[1] has shape (4, 5), where W = (3,), so 0 jet axes, W and the mode edge are expected` (`sampling_variables.py`, `_check_stacks`; derivation of the expected shape shown)
4. `t3_apply is the ragged layer's function: its point or frame is tuples of cores (a TuckerTensorTrain's .data, a T3Frame's); got a uniform one (supercores); for a uniform object call ut3_sampling.ut3_apply` (`sampling_variables.py:1849`, TypeError; states the fix)
5. `Inconsistent TuckerTensorTrain.\n2 = len(tucker_cores) != len(tt_cores) = 3` (`tucker_tensor_train.py:891` `validate`; older style)
6. `stack_shape mismatch: (1,) vs (3,)` (`backend/t3_linalg.py:52` `t3_add`; no function name, no argument name)
7. `corewise: core-tuple length mismatch, %d vs %d` (`corewise.py:65`)
8. `First and last TT-ranks inconsistent for concatenation.\n1 = x.tt_ranks[-1] != y.tt_ranks[0] = 2` (`backend/t3_operations.py:166`)
9. `t3m method must be one of %s, got %r` (`tucker_tensor_train.py:2218`; enum style)
10. `Cannot add TuckerTensorTrains with different stack shapes.\n(3,) = self.stack_shape != other.stack_shape = (2,)` (`tucker_tensor_train.py`, `__add__`)

And the unchecked-path messages, for contrast (section 5): `tuple index out of range`; `not enough values to unpack (expected 4, got 2)`;
`Size of label 'a' for operand 1 (2) does not match previous terms (5).`; `cannot reshape array of size 30 into shape (2,10)`.

**How tests pin refusals** (grep only, `tests/`):

- `assertRaises(...)`: 287 (ValueError 201, TypeError 61, NotImplementedError 4, `Exception` 4, other 17): pin the *class* only.
- `assertRaisesRegex(...)`: **374**, in about 50 test files (most: `backend/test_padded_start.py` 26, `backend/test_padded_frame.py` 25,
  `test_packed_frontend.py` 24, `test_data_preparation.py` 24, `test_optimizers_frontend.py` 23, `test_sampling_graph.py` 20,
  `test_packing.py` 19). The patterns are short phrases from the message, not full messages, e.g. `'unknown sampling kind'` (6),
  `'curvature_damping must be >= 0'` (6), `'order is the jet shape'` (6), `'the entries kind has no jets'` (5),
  `'len\(tucker_ranks\)'` (4), `'uniform masks must be concrete'` (3), `'PackedVectors: array is one array'` (3).
- `pytest.raises`: 0 (the suite is pure `unittest`). `.exception` message inspections: about 20 + 7 `assertIn(..., str(exception))`.
- Doctests: 57 traceback blocks in `t3toolbox/`, 7 in `docs/`; **all use `+IGNORE_EXCEPTION_DETAIL`** (57/57 in the package),
  so doctests pin only the exception *class*, plus the text shown. They do display messages to readers, so rewording would leave
  stale docs without failing CI.

Consequence for a validator: class changes break about 290 tests; any message rewording of messages with a regex pin
(374 sites; a phrase each) breaks tests; the doctests are class-only, so they are safe to reword.

## 4. Validation-dominated functions

`validation_dominated.py`: a statement counts as a check if it is a `raise`, an `assert`, a call to a checker helper, or an
`if/for/with` whose branch contains a raise (the whole span is counted). Counted over non-blank, non-comment lines; "total" is the
body without docstring. Heuristic: an `if` that checks *and* computes would be over-counted; nested defs are scanned
separately.

Overall: **1,873 functions scanned; 470 contain at least one check line; 2,615 of 13,537 body lines (19.3%) are checking.**
95 functions with >= 10 body lines are >= 50% checking.

Top by checking lines:

| chk | total | ratio | function |
|---|---|---|---|
| 69 | 81 | 0.85 | `frame_variations_format.py:471` `T3Frame.validate` |
| 43 | 48 | 0.90 | `tucker_tensor_train.py:891` `TuckerTensorTrain.validate` |
| 33 | 53 | 0.62 | `backend/sampling_definitions.py:252` `_setting` |
| 30 | 78 | 0.38 | `backend/uniform_padded_frames.py:615` `utv_align_padded_frame` |
| 26 | 30 | 0.87 | `tucker_tensor_train.py:2403` `TuckerTensorTrain.inner` |
| 26 | 30 | 0.87 | `frame_variations_format.py:939` `T3Variations.validate` |
| 26 | 30 | 0.87 | `frame_variations_format.py:1204` `check_fv_pair` |
| 25 | 277 | 0.09 | `backend/optimizers.py:2005` `newton_cg` |
| 25 | 55 | 0.45 | `backend/sampling_variables.py:1122` `_check_stacks` |
| 24 | 36 | 0.67 | `backend/packing.py:204` `pack_vectors` |
| 24 | 27 | 0.89 | `backend/packing.py:487` `_require_input_jets` |
| 24 | 93 | 0.26 | `backend/sampling_variables.py:1885` `sampling_variables` |
| 24 | 32 | 0.75 | `backend/jets.py:395` `_probe_pairs` |
| 23 | 39 | 0.59 | `backend/packing.py:629` `_check_data` |
| 21 | 30 | 0.70 | `backend/jets.py:1484` `affine_jet` |
| 20 | 34 | 0.59 | `backend/t3_svd.py:288` `t3_rank_adjustment_sweep` |
| 20 | 26 | 0.77 | `backend/geometry.py:1021` `UniformManifoldGeometryOps.require_frame_structure` |
| 19 | 22 | 0.86 | `fitting.py:124` `_member_form` |
| 19 | 23 | 0.83 | `uniform_frame_variations_format.py:1454` `check_ufw_pair` |
| 19 | 31 | 0.61 | `uniform_tucker_tensor_train.py:509` `UniformTuckerTensorTrain.validate` |

Top by ratio (>= 10 body lines; all 100% or near): `backend/t3_operations.py:145` `t3_concatenate` 18/18 (a backend function that is
nearly all checks, unusual for the backend), `uniform_manifold.py:246` `UT3Tangent._check_same_tangent_space` 16/16, `fitting.py:902`
`_require_layer` 16/16, `uniform_tucker_tensor_train.py:330` `_require_packed` 17/18, `uniform_frame_variations_format.py:1295`
`UT3FrameWeights.validate` 12/13, `backend/data_preparation.py:649` `check_coordinate_scales` 11/12. Full lists and per-file totals
(`tucker_tensor_train.py` 217 check lines, `uniform_tucker_tensor_train.py` 197, `sampling_variables.py` 190, `packing.py` 172,
`frame_variations_format.py` 165) are in `tools/validation_dominated_output.txt`.

`LeastSquaresBatch.check` (`backend/fitting.py:228`) is only 17 lines of body: it *delegates* to the packing checkers
(`check_vectors`, `check_index`, `check_<kind>_data`, `check_<kind>_full_weight`) and `jets._read_block_weight`.

**Plain "shape language" for three of the heaviest** (the compression available):

- `pack_vectors` (`packing.py:204`, 24 check lines): *vectors: tuple or list (not an array), d >= 1, each v_i an array or number
  with ndim >= len_P + 1; lead = v_i.shape[len_P:-1] equal across i; len_P int >= 0; N int >= max N_i (default max N_i).*
- `_check_stacks` (`sampling_variables.py:1122`, 25 lines): *C = D[0].shape[:-2]; every core of D, U, L, R, Vc is C + core axes;
  w_i is F_in_i + W + (N_i,), W equal to w[0]'s exactly (tuple equality, never broadcast), N_i = D[i]'s; V_i is K + C + (nU_i, N_i);
  H_i is K + C + (rL_i, nD_i, rR_(i+1)); D_dot_i, L_dot_i likewise; every direction has len d.* (Its own docstring says why exactness:
  a size-1 axis would broadcast in a contraction and give a wrong answer with no error. It is also labelled "a removable check, pending O-18".)
- `T3Frame.validate` (`frame_variations_format.py:471`, 69 lines in 9 raise-blocks): *D, U, L, R each len d >= 1; D ndim >= 2, U/L/R ndim >= 3;
  all four share stack C; L chain: L_i.shape[-3] == L_(i-1).shape[-1] (and the closing rank); R chain likewise; D_i, L_i, R_i share their middle
  size nD_i; U_i.shape[-3] == L_i.shape[-3] and U_i.shape[-1] == R_i.shape[-1].*
  And `TuckerTensorTrain.validate` (`tucker_tensor_train.py:891`, 43 lines): *len(B) == len(G) == d >= 1; G_i ndim >= 3, B_i ndim >= 2;
  rank chain G_i.shape[-3] == G_(i-1).shape[-1]; B_i.shape[-2] == G_i.shape[-2]; all cores share one stack C.*
  Each is 3-5 lines in shape language against 40-70 lines of code.

## 5. The unvalidated

Public functions whose signature carries `#` shape comments and whose body has no check statement (`unvalidated.py`; "no check" =
no raise/helper call in the body; delegation is *not* seen, hence the sampling wrappers show up):

| module | public with shape comments | no check in body | note |
|---|---|---|---|
| backend/probing, apply, entries | 24 | 0 | all call the engine or `_require_*` |
| backend/tv_operations.py | 14 | 11 | `tv_to_dense:51`, `tv_to_t3:205`, `tv_retract:855`, `tv_*gauge_projection`, `tv_stack_*` |
| backend/t3_linalg.py | 16 | 11 | `t3_scale:166`, `t3_norm:230`, `t3_inner_product_corewise_*`, `t3_weighted_*` (`t3_add:52`, `t3_inner_product:185`, `t3_mult:251` check only stack shape) |
| backend/t3_operations.py | 14 | 11 | `t3_absorb_weights:326`, `t3_stack:213`, `t3_core_shapes:247`, `t3_kronecker_weights:403` (`t3_concatenate:145` is checked) |
| backend/fv_conversions.py | 3 | 2 | `fv_to_t3:44`, `t3_corewise_frame:30` |
| backend/ut3_operations.py | 13 | 12 | `ut3_stack:177`, `ut3_absorb_weights:220`, ... |
| backend/utv_operations.py | 17 | 12 | `utv_retract:328`, `utv_project_ut3_onto_tangent_space:572`, ... |
| backend/ut3_linalg.py | 13 | 11 | `ut3_inner:269`, `ut3_norm:251`, ... |
| backend/ut3_sampling.py, utv_sampling.py | 19 | 19 | **delegate to the engine** (`ut3_sampling.py:44-79`): checked |
| total scanned | 133 | 89 | of which about 19 are delegating wrappers, so about 70 genuinely unchecked |

Also `tt_operations.py`, `t3_conversions.py` (`t3_to_dense:27`), `ut3_conversions.py` have no check.

### Experiments (`dev/validator/experiments/`)

Fixed seeds; numpy; tiny arrays (`x`: shape (4,5,6), Tucker ranks (2,3,2), TT ranks (1,2,2,1)); raw `.data` tuples to the backend.
`exp_mistakes.py` (51 records), `exp_followups.py` (19, verifying the silent ones against dense / per-base-point references),
`exp_frontend.py` (9). About 54 distinct backend mistakes. "Depth" = traceback frames below the call; "names arg" is my manual reading.

| function | mistake | outcome | exception / message (verbatim, trimmed) | depth, innermost frame | names the wrong arg? |
|---|---|---|---|---|---|
| `t3_probe` | ww has d-1 vectors | raises | IndexError `tuple index out of range` | 6, `common.py:<listcomp>` | no |
| `t3_probe` | x = (tt, tucker) swapped | raises | IndexError `tuple index out of range` | 6, `sampling_variables.py:<genexpr>` | no |
| `t3_probe` | tt_cores[1] leading rank 5 != 2 | raises | ValueError `Size of label 'a' for operand 1 (2) does not match previous terms (5).` | 11, numpy `einsum_path` via `contractions.contract` | no |
| `t3_probe` | ww[1] width 7 vs mode size 5 | raises | ValueError `sampling_variables: every input must have its mode size N_i, read off D[1]: w[1] has shape (3, 7), where N_1 = 5` | 4, `_check_stacks` | partly (`w[1]`, not `ww`) |
| `t3_probe` | ww[1] W=(4,) vs (3,) | raises | ValueError `... every input must have the sample stack W, read off w[0]: w[1] has shape (4, 5), where W = (3,) ...` | 4, `_check_stacks` | partly |
| `t3_probe` | ww[1] W=(1,) vs (3,) (size 1) | raises | same message; engine requires tuple equality | 4 | partly |
| `t3_probe` | C=(2,); ww given C+W=(2,3) | **silent** | returns z of shape (2,3,2,N): read as W=(2,3); right under the convention, wrong for a user who meant per-base-point vectors | | |
| `t3_probe` | C=(3,), W=(3,): W/C order | **silent** | (3,3,N): the two groups are indistinguishable by shape; no check can catch it | | |
| `t3_apply` | ww has 4 vectors for d=3 | raises | IndexError `tuple index out of range` | 4, `_check_stacks` | no |
| `t3_apply` | tt_cores has 2 cores, tucker_cores 3 | **silent, wrong** | returns z of shape (3,), differs from the correct value by 1.0e2 | | |
| `t3_entries` | index has 2 members, d=3 | raises | ValueError `sampling_variables: the entries index has one member per mode, d = 3; got 2` | 4, `_require_ragged_engine_sample` | yes |
| `t3_entries` | index value 9, mode size 4 | raises | IndexError `index 9 is out of bounds for axis 1 with size 4` (numpy; jax would clip: not tested) | 7, `sampling_steps.py:xi_gather_step` | no (axis, not argument) |
| `t3_entries` | index members W=(2,) vs (3,); and (1,) vs (2,) | raises | ValueError `sampling_variables: index[1] has shape (3,), where index[0] has (2,): ... one shape W, exactly (they are not broadcast)` | 4, `packing._require_index_members` | yes |
| `t3_add` | mode sizes (4,5,6)+(4,5,7) | raises | ValueError `all the input array dimensions except for the concatenation axis must match exactly, but along dimension 1, the array at index 0 has size 6 and the array at index 1 has size 7` | 3, numpy concatenate in `t3_linalg.py:<listcomp>` | no |
| `t3_add` | d=3 + d=2 | **silent, wrong** | returns a T3 with 2 Tucker and 2 TT cores (zip truncation) | | |
| `t3_add` | stacks () vs (3,); (1,) vs (3,); (2,) vs (3,) | raises | ValueError `stack_shape mismatch: (1,) vs (3,)` | 2, `t3_add` | no (no argument or function name) |
| `t3_add` | y = (tt, tucker) swapped | raises | ValueError `stack_shape mismatch: () vs (1,)` (misleading) | 2, `t3_add` | no |
| `t3_inner_product` | mode sizes (4,5,6) vs (4,5,7) | raises | ValueError `operands could not be broadcast together with remapped shapes ...` | 3, numpy einsum | no |
| `t3_inner_product` | d=3 vs d=2 | **silent, wrong** | returns a scalar | | |
| `t3_inner_product`, `t3_mult` | stacks (1,) vs (3,), (2,) vs (3,) | raises | ValueError `stack_shape mismatch: (1,) vs (3,)` | 2 | no |
| `t3_to_dense` | tt_cores[1] leading rank 3 != 2 | raises | ValueError `cannot reshape array of size 30 into shape (2,10)` | 3, `t3_to_dense_chain` | no |
| `t3_to_dense` | tucker n=4 vs tt n=3 | raises | ValueError `operands could not be broadcast together with remapped shapes ...` | 6, numpy einsum | no |
| `t3_to_dense` | 2 tucker cores, 3 tt cores | **silent, wrong** | returns shape (4,5): last TT core dropped | | |
| `tv_to_dense` | frame/variations swapped | raises | ValueError `not enough values to unpack (expected 4, got 2)` | 2, `tv_to_dense` | no |
| `tv_to_dense` | frame has 3 stores | raises | ValueError `not enough values to unpack (expected 4, got 3)` | 2 | no |
| `tv_to_dense` | variations from another base point (ranks) | raises | ValueError `operands could not be broadcast together with remapped shapes ...` | 7, numpy einsum via `t3_operations.py:<genexpr>` | no |
| `tv_to_dense` | frame C=(3,), variations unstacked; or C=(1,) | **silent, correct** | (3,4,5,6), equal to the per-base-point reference (tangent broadcast over C) | | |
| `tv_retract` | swapped; other base point | raises | `not enough values to unpack (expected 4, got 2)`; numpy concatenate error from `tv_to_t3` | 2; 3 | no |
| `fv_to_t3` | index (True, 7), d=3 | raises | IndexError `tuple index out of range` | 2, `fv_to_t3` | no |
| `fv_to_t3` | swapped / bare int index | raises | ValueError `not enough values to unpack (expected 4, got 2)`; TypeError `cannot unpack non-iterable int object` | 2 | no |
| `tv_probe` | frame C=(3,), variations C=(1,) or unstacked | raises | ValueError `sampling_variables: the directions must share one stack of directions K and the frame's stack C: V[0] has shape (1, 2, 4), ...` | 5, `_read_K` | yes |
| `tv_probe` | frame, variations swapped | raises | ValueError `... a corewise point has one form of a direction, the raw one: pass it as core_directions, not variations` | 4, `_closure_facts` | yes |
| `t3_absorb_weights` | tt_weights len d, not d+1 | raises | IndexError `tuple index out of range` | 2 | no |
| `t3_absorb_weights` | tucker weight length 4 vs edge 3; weights swapped | raises | ValueError `operands could not be broadcast together ...` | 4, numpy einsum | no |
| `t3_concatenate` | seam rank mismatch | raises | ValueError `First and last TT-ranks inconsistent for concatenation. \| 1 = x.tt_ranks[-1] != y.tt_ranks[0] = 2` | 2, `t3_concatenate` | yes |
| `ut3_apply` | ww[1] width 7 (ragged) | raises | ValueError `pack_vectors: N = 6 is below the width of vectors[1], 7 ...` | 5, `packing.pack_vectors` | partly |
| `ut3_apply` | 2 vectors for d=3; packed N=7 vs 6; packed d=2 vs 3 | raises | ValueError `sampling_variables: the packed sample must have the frame's d and N: it has shape (3, 3, 7), where d = 3 and N = 6` | 4, `_check_stacks` | yes |
| `ut3_apply` | masks of wrong shape | raises | ValueError `operands could not be broadcast together with shapes (2,3,1) (3,1,6)` | 4, `sampling_variables._masked` | no |
| `ut3_apply` | float (non-bool) mask; jax-array masks (eager) | **silent** | correct on clean padding; the HOST/bool contract is enforced only under a jit trace | | |
| `ut3_apply` | garbage in padding, correct masks | silent, correct | masks hide it | | |
| `ut3_apply` | garbage in padding + all-True masks | **silent, wrong** | differs from `t3_apply` by 3.4e4 (phantom rank) | | |
| `ut3_apply` / `t3_apply` | wrong layer (ragged to uniform / uniform to ragged) | silent, correct / raises | ragged point to `ut3_apply` works (layer inferred); uniform point to `t3_apply` raises TypeError `t3_apply is the ragged layer's function: ... for a uniform object call ut3_sampling.ut3_apply` | 3, `_require_layout` | yes |

**Tally over the ~54 distinct backend mistakes** (counting the grouped rows as separate cases; approximate):

- **Silent and numerically wrong: 5** -- `t3_apply` with a short `tt_cores`; `t3_add` with d=3+d=2; `t3_inner_product` with d=3 vs d=2;
  `t3_to_dense` with a short `tucker_cores`; `ut3_apply` with all-True masks over garbage padding. Every one is a *length* or
  *mask* problem; the zip-truncation pattern is the common cause.
- **Silent but right (a convention or a permissive path): 8** -- C+W vs W+C read as an enlarged W, equal-size W/C, tangent broadcast over C
  (two cases), non-bool masks, jax masks in eager mode, ragged point into `ut3_apply`, masked garbage.
- **Raises, but opaque or deep: about 20** -- `IndexError: tuple index out of range` (5: probe x2, apply, fv_to_t3, absorb);
  `not enough values to unpack` (5: frame/variations swap, 3-store frame, retract, fv_to_t3); numpy-internal messages naming
  einsum labels, concatenation axes or reshape sizes (10: depth 3-11, innermost frame in numpy).
- **Raises with a checker message that names the argument (or close): about 21** -- all in the sampling engine/packing path,
  `t3_concatenate`, and the tangent-stack checks; plus 6 "stack_shape mismatch" refusals from `t3_add`/`t3_inner_product`/`t3_mult`
  that are early (depth 2) but name neither function nor argument.

Frontend, same mistakes (`exp_frontend.py`, 9 records): constructing `TuckerTensorTrain` from swapped cores, a bad rank, or unequal core
counts all raise at depth 4 from `validate` with `Inconsistent TuckerTensorTrain. ...` (names the cores and the ranks); `x.probe` with a
short or wrong-width `ww` raises from `packing._require_input_jets` (`vectors must have one array per mode: expected 3, got 2`;
`vectors[1] has the mode size 7; expected N_1 = 5`); `x + y` with a different shape, d or stack raises at depth 2 from `__add__`
with a message naming `self`/`other`. **No silent cases in the frontend.**

## 6. Frontend vs backend

- Thirteen frontend classes validate at construction: `__post_init__` calls `validate()` in `TuckerTensorTrain`
  (`tucker_tensor_train.py:949`), `T3Weights` (`:4985`), `T3Frame` (`frame_variations_format.py:579`), `T3Variations` (`:993`),
  `T3FrameWeights` (`:1571`), `T3Tangent` (`manifold.py:153`), and the uniform twins `UT3Frame`, `UT3Variations`, `UT3FrameWeights`,
  `UT3Tangent`, `UniformTuckerTensorTrain` (`:547`), `UT3Weights`, `PackedVectors`. There are 13 `def validate` methods, all in the frontend. Pair
  checkers (`check_fv_pair` `frame_variations_format.py:1204`, `check_ufv_pair`, `check_fw_pair`/`check_ufw_pair`) are frontend functions too:
  the same-frame and frame/variation stack agreement guards need both objects.
- **Structural validation lives in the frontend: 206 of 590 raise sites are frontend; the checks that fire on an object's *internal*
  consistency (ranks, core counts, stack agreement of cores) are in `validate()` and nowhere in the backend.** The backend has no `validate`
  function and no class-level validation, except `validate_sharing` (`backend/sharing.py:70`), `LeastSquaresBatch.check`, and the `GroupLengths` class
  parameter classes in `contractions.py`.
- The backend is checked in two pockets: the **sampling/packing family** (probe/apply/entries and their tangent, transpose and Hessian
  forms, and their uniform twins, via `sampling_variables`, `packing`, `jets`, `sampling_definitions`) and the **optimizer/geometry** layer
  (`backend/optimizers.py` 35, `geometry.py` 16, `padded_frames.py`/`uniform_padded_frames.py` 33, `ranks.py` 18).
  The algebra backend (`t3_linalg`, `t3_operations`, `tv_operations`, `tt_operations`, `fv_conversions`, `t3_conversions`, `ut3_*`/`utv_*`
  operations) is nearly check-free (about 30 raises in all of them).
- A user who bypasses the frontend and passes raw `.data` tuples therefore gets: **full contracts in the sampling family**; **no contract
  for a malformed T3 or frame** (a core-count or rank error becomes an opaque numpy/IndexError, or a silently truncated result, as in
  the five silent-wrong cases above); and **no pairing check** (frame vs variations from different base points raises deep in numpy; swapped
  arguments give `not enough values to unpack`). The same-frame and orthogonality/gauge numerical preconditions are
  **frontend-only** ("a backend mirror for raw-`.data` users is deferred", `CLAUDE.md`, safety section).
- Frontend validation is paid on *every construction* (each result of an operation is re-validated), and runs on shapes only, so it is
  jit-safe; the helper chain `checks_active` -> `safety.require` is for numerical checks only.

### Things in the tree that look half-done or are in flux (noted, not resolved)

- `backend/packing.py` module docstring (`:60`): "no backend function calls [the checkers] but `LeastSquaresBatch.check`". Yet `probing.py:227,228,670` define and call
  their own `_require_per_mode` (`probing.py:421`), a parallel container refusal using `packing._form`/`_ragged_refusal_end`.
- `sampling_variables.py:1147`: `_check_stacks` is labelled "A removable check, pending O-18: delete this function, its one call and its test class."
  It is the check that produced most of the good messages above, so its fate decides what the engine path can promise.
- Legacy-translation helpers (`fitting.py`/`optimizers.py`: `_old_fit`, `_old_frame_data`, `_old_point_data`, `_translate`) carry about 15 raises in
  an older message style beside the new ones.
- `probing.py`, `packing.py`, `sampling_variables.py`, `fitting.py`, `optimizers.py` are modified-uncommitted; messages and line numbers
  quoted above may move.
