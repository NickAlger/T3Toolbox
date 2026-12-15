**`REPORT.md` does not exist.** The harness refused the write (subagents may not write report files) and I did not work around it. The summary comes first; the full report follows it in this message. The scripts and their outputs are on disk, listed at the end.

# Summary

**What has changed most.** The volume of checking has not shrunk; it has moved.

- `raise` sites went from 590 to 696. Checking went from 19.3% to 20.9% of function-body lines, measured with the old tool's predicate.
- The redesign added a new kind of check: structural preconditions of functions, written as small helpers that take the caller's name (`fv_require_legs_open_or_size_one`, `tt_require_open_or_size_one`, `_require_type`, `_check_same_frame`, `_require_at_point`).
- The boundary helpers live in the backend and run there. Eleven public algebra functions grew a `who=` argument so a backend refusal can carry the frontend method's name.
- On raw tuples the new preconditions are the best-checked thing in the library. A wide leg passed to the Riesz or gauge map with the default `'ones'` gets a full refusal naming both ways out.
- The old facts about objects are still checked only by the classes. On raw tuples, "a frame's families fit" and "coordinates fill the holes" behave as T3s did on 2026-12-03.

**How big the problem is, and where.**

- About 3,100 check lines in 14,800 body lines.
- About 1,140 of them (8%) state a relation between shapes, lengths, stacks or ranks. That is the part a pattern replaces.
- Another 860 check the container, layer or class, often with a fix in the message ("pack them once with `packing.pack_vectors(ww, N=6)`").
- By area: frontend 33%, `backend/sampling` 33% (`packing.py` 67%), algebra 10%.
- The 15 `validate()` methods are 313 lines, all inline; none calls the backend.
- The T3 shape facts are now stated a second time in the corewise classes. "Coordinates fill a frame's holes" is stated in four places.

**Replay tally** (56 recorded mistakes on raw tuples, run against the library):

| Class | 2026-12-03 | Today |
|---|---|---|
| silently wrong | 5 | 3 |
| opaque error | 23 | 22 |
| weak error | 6 | 8 |
| good message | 15 | 17 |
| silently right | 7 | 6 |

- **The four `zip` truncations:**
  - `t3_apply` now raises, because `ragged_scan` refuses unequal lengths. The message is generic.
  - `t3_add` and `t3_to_dense` still return.
  - `t3_inner_product` raises numpy's error on the recorded input by accident, and still returns a number when the truncated bond fits.
- **The broadcast:** `t3_apply` with mismatched adjacent TT ranks still returns silently.
- **The 25 new-object mistakes:** 8 good refusals (all boundary or seam), 10 opaque, 2 silently wrong, 5 silent.
  - The two silently wrong: a short `D` to the Riesz map, and a short `V` to `tv_to_dense`.

**What surprised me.**

1. Of 49 open findings (promoted set, table 1b, S1 to S19), a shape check at entry would close 8. A plain type or dtype check closes 5 more, 4 are partly structural, and 32 are untouched. None of the redesign's own S1 to S19 is a shape mistake except the wording of S13.
2. The engine already holds a declarative shape table (`_SHAPES`, `_KIND_SHAPES`). It uses it to check held variables and checks its primary inputs by hand beside it, restating the same four core shapes.
3. About 490 test assertions depend on message text, nearly all as mid-message keywords. Only `tests/test_ragged_sequences.py` pins "the words before the first `;`" and the order of checks. `docs/contributor/` has no page on refusal wording.

**Assumptions in the brief that do not hold.**

- There are 15 `validate()` methods, serving 19 public classes; with the two `LeastSquaresBatch.check` methods that makes 17.
- `_SHAPES` describes the engine's variables, not its inputs.
- The prototype replay scripts never called the library. The library's behaviour was recorded by `experiments/exp_*.py`.
- `ut3_apply` no longer accepts a ragged sample or point, so two of the plan's five "permissive inputs a strict pattern would start refusing" are already refused.

---

# Full report: how T3Toolbox checks its arguments today

Tree: `/home/nick/repos/T3Toolbox`, branch `graded-messages`, HEAD `74f6bc35`. Nothing in the repository was changed.

- **ran**: executed against the library at HEAD (numpy inputs, the `t3toolbox` env).
- **read**: read in the source, not executed.
- **counted**: an AST script over the 64 `.py` files of `t3toolbox/`.

## 0. The picture in one table

| | The plan's picture (2026-12-03) | Today | How |
|---|---|---|---|
| `raise` sites | 590 | **696** (frontend 232, backend 464) | counted |
| checking as a share of body lines | 19.3% (2,615 of 13,537) | **20.9%** (3,099 of 14,807); 20.5% with the old tool's exact helper list | counted, the old predicate |
| frontend `validate()` methods | 13 | **15**, serving 19 public classes, plus `LeastSquaresBatch.check` twice | counted, read |
| algebra backend | "nearly unchecked" | still true for "do these arrays fit each other"; new: the boundary argument (42 of 288 public functions) | counted, read, ran |
| 56 mistakes: silently wrong | 5 | **3** on the recorded inputs | ran |
| opaque error | 23 | **22** | ran |
| weak error | 6 | **8** | ran |
| good message | 15 | **17** | ran |
| silently right | 7 | **6** | ran |

## 1. The frontend classes

### 1.1 Every `validate()` and `check`

Bodies read (verbatim in `validate_bodies.txt`); lines counted as code lines of the body, without docstring, blank or comment lines.

**No `validate()` calls a backend function.** Each works inline on `self`'s properties. The only shared helpers are:

- the two `_check_coordinates` (one per layer);
- `common.is_boolean_ndarray` (three uniform classes);
- `frame.validate()`, called again from objects that hold a frame.

| Class (and what inherits it) | `file:line` | Code lines (raises) | What it checks | Inline or helper |
|---|---|---|---|---|
| `TuckerTensorTrain` | `tucker_tensor_train.py:919` | 48 (7) | one length for both families; `d >= 1`; axis counts; the bond chain; `ni` agrees between `B[i]` and `G[i]`; one stack | inline |
| `T3Weights` | `tucker_tensor_train.py:5188` | 9 (2) | `len(tt_weights) == d + 1`; each weight is `stack + (rank,)` | inline |
| `T3Frame` | `tangent_vectors.py:381` | 81 (9) | four families of length `d`; axis counts; one stack on all `4d` cores; the `rL` chain; the `rR` chain; `nD` across `D`, `L`, `R`; `U`'s left rank is `L`'s, its right rank `R`'s | inline |
| `T3BasePoint` | `tangent_vectors.py:878` | 4 (1) | `frame` is a `T3Frame`; `frame.validate()`; centers fill the slots, stack `C` exactly | `_check_coordinates(..., exact_stack=True)`, `tangent_vectors.py:1134` (23 lines) |
| `_CoordinatesAtFrame` (`T3Tangent`, `T3Cotangent`) | `tangent_vectors.py:1209` | 4 (1) | the same, stack `K + C` | `_check_coordinates(..., exact_stack=False)` |
| `T3FrameWeights` | `tangent_vectors.py:2098` | 10 (2) | each of four families has length `d`; each weight `stack + (rank,)` | inline |
| `PackedVectors` | `uniform_tucker_tensor_train.py:135` (+ `__post_init__` `:124`, 9 lines, 2 raises) | 19 (5) | one array, not a tuple; at least 2 axes; `d >= 1`; `len(mode_sizes) == d`; each mode size in `[0, N]` | inline |
| `UniformTuckerTensorTrain` | `uniform_tucker_tensor_train.py:522` | 31 (4) | masks boolean; `len(shape) == d`; mode sizes in `[0, N]`; TT supercore and two masks against shapes built from `d, stack, n, N, r` | inline, `is_boolean_ndarray` |
| `UT3Weights` | `uniform_tucker_tensor_train.py:1916` | 21 (2) | masks boolean; two masks and the TT weight supercore against built shapes | inline, `is_boolean_ndarray` |
| `UT3Frame` | `uniform_tangent_vectors.py:530` | 26 (1) | four supercores, four masks and `shape` against built shapes; one message lists all nine, wrong ones marked `<-- Bad` | inline |
| `UT3BasePoint` | `uniform_tangent_vectors.py:823` | 4 (1) | as `T3BasePoint` | uniform `_check_coordinates`, `uniform_tangent_vectors.py:742` (17 lines) |
| `_UniformCoordinatesAtFrame` (`UT3Tangent`, `UT3Cotangent`) | `uniform_tangent_vectors.py:1154` | 4 (1) | as `_CoordinatesAtFrame` | the same helper |
| `UT3FrameWeights` | `uniform_tangent_vectors.py:2091` | 12 (3) | masks boolean; each supercore `(d,) + stack + (size,)`; each mask of its supercore's shape | inline, `is_boolean_ndarray` |
| `_CorewiseCoordinates` (`T3CorewiseTangent`, `T3CorewiseCotangent`) | `corewise_vectors.py:97` (+ `__post_init__` `:88`) | 19 (5) | **the shape facts of a T3 again**, for `(dB, dG)`: one length, `d >= 1`, axis counts, one stack, `ni` agreement, the bond chain | inline |
| `_UniformCorewiseCoordinates` (`UT3CorewiseTangent`, `UT3CorewiseCotangent`) | `corewise_vectors.py:423` (+ `__post_init__` `:414`) | 21 (6) | `masks` is a `UT3Masks`; `dB` a supercore; `shape` fits; the stack ends with the masks' stack; masks fit `dB`; `dG` fits both | inline |
| `LeastSquaresBatch.check` (frontend) | `fitting.py:472` | 7 (1) | a packed batch's mode sizes against `shape`; then unpack and delegate | calls the backend `check` |
| `LeastSquaresBatch.check` (backend) | `backend/optimization/fitting.py:228` | 18 (0) | sample, `y`, full weight, block weight | calls `packing.check_vectors` / `check_index` / `check_<kind>_data` / `check_<kind>_full_weight`, `jets._read_block_weight` |

Totals (counted):

- The 15 `validate()` bodies are **313 code lines, 237 of them check statements**.
- The two `_check_coordinates` add 40 lines.
- The largest are `T3Frame` (81), `TuckerTensorTrain` (48) and `UniformTuckerTensorTrain` (31).

Two message styles sit side by side in these methods (read):

- **Older:** `'Inconsistent T3Frame.\n' + str(rLl) + ' = rL_left != rL_right = ' + str(rLr)`. Used by `TuckerTensorTrain`, `T3Frame`, `T3Weights`, `T3FrameWeights`, `UT3Frame`; about 32 occurrences of `'Inconsistent '` in the four files.
- **Newer, from the redesign:** `'%s: %s %s[%d] has shape %s; the frame\'s slot needs %s'`, with the class name as prefix. Used by `_check_coordinates`, the corewise classes and `PackedVectors`.

### 1.2 Are the same shape facts restated? Yes, and across the frontend/backend line

All read.

| Shape fact | Stated in |
|---|---|
| **A T3's cores fit** | `TuckerTensorTrain.validate` (`tucker_tensor_train.py:919`); `_CorewiseCoordinates.validate` for `(dB, dG)` (`corewise_vectors.py:97`); by comparing core shapes in `_require_at_point` (`:771`) and `_check_same` (`:174`). Uniform: `UniformTuckerTensorTrain.validate` (`uniform_tucker_tensor_train.py:522`), `_UniformCorewiseCoordinates.validate` (`corewise_vectors.py:423`), the mask half again in `UT3Weights.validate` (`:1916`). **Backend: nowhere.** The engine's `_check_stacks` checks the stack `C` on each core and nothing between cores (ran: rows R1, R2) |
| **A frame's four families fit** | `T3Frame.validate` (`tangent_vectors.py:381`); `UT3Frame.validate` (`uniform_tangent_vectors.py:530`); `padded_frames._frame_stores` (`backend/algebra/padded_frames.py:99`); `ManifoldGeometryOps.require_frame_structure` (`backend/optimization/geometry.py:508`) and its uniform twin (`:1040`, 21 check lines); the engine's `frame_form` (`backend/sampling/sampling_variables.py:2197`) and `_check_stacks` (`:1338`, the stack only) |
| **Two frames have the same structure** | `_require_same_frame` (`tangent_vectors.py:1172`); `_require_same_frame_structure` (`uniform_tangent_vectors.py:668`); `_cores_allclose` (`tangent_vectors.py:795`); and a fourth time inline in `fitting._require_at_frame` (`fitting.py:693`, 16 check lines) |
| **Coordinates or centers fill a frame's holes** | `_check_coordinates`, ragged (`tangent_vectors.py:1134`) and uniform (`uniform_tangent_vectors.py:742`); the engine's `_read_K` (`sampling_variables.py:1232`) and `_check_stacks`' `trailing` dictionary (`:1386`); the same four core shapes a third time in the engine's `_shape` (`:1490`); `tv_align_padded_frame` (`backend/algebra/padded_frames.py:658`); `utv_align_padded_frame` (`backend/algebra/uniform_padded_frames.py:714`); `tv_operations._check_lift_lengths` (`:495`, lengths only) |
| **Weights fit a T3 or a frame** | `T3Weights.validate`; `_require_t3_weights_consistent` (`tucker_tensor_train.py:5323`); `_check_weights_pair` (`uniform_tucker_tensor_train.py:2181`); `_check_fw_pair` (`tangent_vectors.py:2202`); `_check_ufw_pair` (`uniform_tangent_vectors.py:2258`); backend predicates `t3_weights_consistent`, `fv_weights_consistent` |

The plan's sentence that a T3's shape "is restated in `TuckerTensorTrain.validate`, in the engine's `_check_stacks`, and in hundreds of comments" still holds in spirit. Two things changed:

- The corewise classes are a new second statement of the T3 pattern.
- "Coordinates fill a frame's holes" is stated in four places, where the plan's `check_fv_pair` was one.

## 2. Structural preconditions of functions

### 2.1 How they are written

Read; call counts are by name over `t3toolbox/` (counted). A structural precondition is a call to a small helper whose last argument names the caller, raising in every mode.

| Precondition | Helper(s) | Where | Calls |
|---|---|---|---|
| a boundary argument is `'ones'`, `None` or an array | `tt_boundary_is_open` | `backend/algebra/tt_operations.py:34` | 26 |
| a closing vector fits its leg | `tt_boundary_vector`; uniform `ut3_boundary_vector`; the engine's `_check_boundary` | `tt_operations.py:53`; `backend/algebra/ut3_masking.py:117`; `backend/sampling/sampling_variables.py:1641` | 10; 9; 1 |
| **each boundary leg open or of size 1** | `fv_require_legs_open_or_size_one` | `backend/algebra/fv_operations.py:172` (public, backend) | 16 (11 backend sites, 5 frontend) |
| an end core that must stay orthogonal is not closed over a wide leg | `tt_require_open_or_size_one`; `require_left_orthogonality_kept` | `tt_operations.py:80`; `backend/algebra/fv_conversions.py:168` | 5; 2 |
| the optimizers work at boundary size 1 (stated as a limitation) | `_require_boundary_legs_of_size_one` | `backend/optimization/geometry.py:268` | 3 |
| a `PackedVectors` has no place for an open right leg (a limitation) | `_require_right_leg_closed` | `uniform_tucker_tensor_train.py:331` | 6 |
| open legs contracted between two operands have one size | inline | `t3_linalg.py:208`; `tt_operations.py:241`; `ut3_linalg.py:141` | |
| **same stack**, frontend | `_check_same_frame`; `_check_same`; `_require_at_point` | `tangent_vectors.py:1287`, uniform `:1237`; `corewise_vectors.py:174`, `:507`; `:771` | 20; 11; 3 |
| **same stack**, backend | inline `'stack_shape mismatch: %s vs %s'`; `'the pieces have different stacks'`; the engine's `_check_stacks`, `_read_K` | `t3_linalg.py:71`, `:221`, `:288`; the five `*_concatenate` | |
| **a vector where a vector is needed**; one layer per call | `_require_type`; `_layer`; the `other_type=` of `_check_same_frame` / `_check_same`; `_require_at_point(..., cls)`; `_require_pieces`; `_refuse_tensor_arithmetic` | `manifold.py:105`, `:139`; `tangent_vectors.py:776`; `corewise_vectors.py:60` (frontend only) | `_require_type` 39 |
| the vector is at this base point's frame | `_require_at`; `_require_same_frame` | `manifold.py:157`; `tangent_vectors.py:1172`, uniform `:682` | 7; 5 |
| the frame is of this geometry's form | `_require_frame_form`; `_require_point_cores`; `_require_aux`; `require_frame_structure` | `backend/optimization/geometry.py:234`, `:254`, `:281`, `:508`, `:1040` | 6; 2; 2 |
| the layer of a sampling function | `_require_layout` | `sampling_variables.py:2255` | 37 |
| masks are host arrays, not tracers | `require_concrete_masks` | `backend/base/common.py:802` | 31 |

`measure.out.txt` lists all 109 helper definitions matching `require_*`, `_require_*`, `_check_*`, `check_*`, `_read_*`, `validate*`, with call counts.

**150 functions take a parameter whose only use is to name something in a message** (`who`, `name`, `what`, `where`, `caller`, `needs`, `op`, `op_name`, `function`). Eleven public algebra functions grew a `who=` argument so a backend refusal can carry the frontend method's name:

- five `tv_` functions (`tv_operations.py:137`, `:199`, `:393`, `:441`, `:865`);
- four `utv_` functions (`utv_operations.py:455`, `:520`, `:571`, `:619`);
- `fv_lift_factors` and `ufv_lift_factors`.

### 2.2 Three representative bodies, verbatim

`backend/algebra/fv_operations.py:172`:

```python
def fv_require_legs_open_or_size_one(
        frame:           typ.Tuple,                                        # ragged (D, U, L, R), or uniform frame .data
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']],
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']],
        who:             str,                                              # the caller, for the message
) -> None:
    if len(frame) == 6:                                               # uniform: (D, U, L, R, shape, masks), HOST masks
        left_size = int(np.max(np.asarray(frame[5][2])[0].sum(axis=-1), initial=0))
        right_size = int(np.max(np.asarray(frame[5][3])[-1].sum(axis=-1), initial=0))
    else:
        left_size, right_size = int(frame[2][0].shape[-3]), int(frame[3][-1].shape[-1])
    for side, boundary, size in (('left', left_boundary, left_size), ('right', right_boundary, right_size)):
        if tt_operations.tt_boundary_is_open(boundary):
            continue
        if not isinstance(boundary, str):
            raise ValueError(
                '%s takes no closing vector (%s_boundary is an array): the coordinate metric and the gauge need each '
                'boundary leg open or of size 1, and closing a leg is a change of frame. Close the point first: %s'
                % (who, side, _CLOSE_THE_POINT_FIRST))
        if size > 1:
            raise ValueError(
                "%s: the %s boundary leg has size %d, and %s_boundary='ones' would close it with ones, which the "
                'coordinate metric and the gauge cannot see through. Pass %s_boundary=None for the metric of the '
                'tensor with that leg open, or close the point first: %s'
                % (who, side, size, side, side, _CLOSE_THE_POINT_FIRST))
```

`manifold.py:105`:

```python
def _require_type(obj, cls, who: str, what: str) -> None:
    """Structural, every mode: ``obj`` is a ``cls``."""
    if not isinstance(obj, cls):
        raise TypeError('%s: %s must be a %s, got %s' % (who, what, cls.__name__, type(obj).__name__))
```

`tangent_vectors.py:1287`:

```python
    def _check_same_frame(self, other, who: str, other_type: typ.Optional[type] = None) -> None:
        other_type = type(self) if other_type is None else other_type
        if type(other) is not other_type:
            raise TypeError('%s takes a %s, not a %s' % (who, other_type.__name__, type(other).__name__))
        _require_same_frame(self.frame, other.frame, who)
        if self.stack_shape != other.stack_shape:
            raise ValueError('%s: different stacks K + C: %s and %s' % (who, self.stack_shape, other.stack_shape))
```

### 2.3 Do they share a style of message?

Partly. Three styles coexist (read).

| Style | Shape of the message | Where |
|---|---|---|
| the redesign's | `'<who>: <what is wrong, with the sizes>. <the way out>'`, with `who` a parameter | the boundary helpers, `manifold.py`, `corewise_vectors.py`, `_check_coordinates`, `geometry.py`'s `_require_*` |
| the engine's and packing's | `'sampling_variables: every X must have ..., read off D[0]: V[1] has shape S, where C = ..., so ... is expected'`, the fix after a `;` | `sampling_variables.py` (54 messages with that prefix), `packing.py`, `jets.py` |
| the old one | `'Inconsistent T3Frame.\n... = rL_left != rL_right = ...'`, or no prefix: `'stack_shape mismatch: () vs (3,)'` | the big `validate()` methods, `t3_linalg.py` |

Not every new helper follows the first style. `tt_boundary_vector` and `tt_boundary_is_open` (36 calls between them) name neither the function nor the argument: `"a boundary argument is an array, None or 'ones'; got the string 'open'"` (ran, row N24).

## 3. The backend

### 3.1 Per folder

Counted (`backend_publics.py`; `-v` lists every function). "Public" means in the module's `__all__`, or without a leading underscore where there is none. A function counts under a kind if it raises such a message itself or calls a named helper of that kind one level down.

| Folder | Public functions | With any check | Check length, stack or shape agreement between arguments | Other kinds |
|---|---|---|---|---|
| `algebra` | 288 | 109 | **31** | boundary argument 42 (the only check for 21); mask guard 26 (the only check for 19); sharing 22; option or scalar 8; container 8 |
| `base` | 59 | 16 | 8 (`corewise_add/sub/dot/stack_dot`, `truncated_svd`, `jet_contract`) | `contract`'s own string errors |
| `sampling` | 91 | 80 | 11 directly | 37 go through the engine entry and inherit its checks; the rest call `packing`'s and `jets`' helpers |
| `optimization` | 16 top-level (most of the folder is classes, which this count does not see) | 7 | 1 | the `_require_*` of `geometry.py` and `optimizers.py` |
| `reference` | 38 | 0 directly | 0 | all 38 call the private `_setting` (`sampling_definitions.py:273`, 46 check lines of 78), a hand-written reader of its own |

**Is "the algebra backend is nearly unchecked" still true?** For the question the matcher answers, yes. The 31 algebra functions that check agreement are:

- `t3_add`, `t3_inner_product`, `t3_mult` (the stack only);
- the five `*_concatenate` and four `*_segment`;
- the stack sums (an axis in range);
- the `ranks.py` functions (lengths of rank sequences);
- the padded-frame builders, which do check a frame thoroughly;
- `ut3_corewise_from_t3` and `tree_zip`.

Outside the padded-frame builders, no public algebra function checks that a T3's own cores fit, that a frame's families fit, or that coordinates fit a frame. Ran: replay rows 21, 22, 28, 34 to 40, 47 to 52 and 58 to 60 are as they were.

What is new in `algebra` is the boundary family, about 66 to 98 check lines.

**One fix at the bottom helped without anyone adding a check to a public function.** `ragged_scan` and `ragged_map` now refuse sequences of unequal length (`backend/base/common.py:145`, `_common_length`). That is what stops `t3_apply` with a short `tt_cores` (ran, row 14). The message is `ragged_scan: the sequences have different lengths [2, 3]`: structural, naming neither the function called nor the argument.

### 3.2 The engine's entry

Read and counted. `sampling_variables` (`backend/sampling/sampling_variables.py:2425`) and the readers it calls come to **215 check lines of 445 body lines**.

| Function | `:line` | Check / body | What it checks |
|---|---|---|---|
| `frame_form` | `:2197` | 22 / 27 | the frame is a tuple; the layout and the count of stores (2, 4 or 6); each other store's container |
| `_require_layout` | `:2255` | 7 / 9 | a typed function's layer, naming its twin |
| `_closure_facts` | `:1991` | 23 / 36 | the kind, the names asked for, which arguments those names need |
| `_require_ragged_engine_sample` | `:2275` | 19 / 19 | ragged: the sample's container, an index's count `d`, each member an array with an axis |
| `_require_uniform_engine_arguments` | `:2320` | 27 / 44 | uniform: every per-mode argument one packed array, every direction one supercore; each refusal names the packer or converter with this frame's widths |
| `_read_K` | `:1232` | 12 / 29 | every `V[i]`, `H[i]`, `D_dot[i]`, `G_dot[i]` has the prefix `K + C` and its core's number of axes |
| `_check_stacks` | `:1338` | 36 / 68 | `C` as the prefix of every core of every store and center; the core sizes of directions and centers against the stores'; `W` and `N_i` on every input; uniform: the masks' `C`, the packed sample's `d` and `N` |
| `_check_boundary` | `:1641` | 4 / 7 | a boundary vector has shape `(r,)`, `C + (r,)` or `W + C + (r,)` |
| `_check_data_space` | `:1436` | 2 / 11 | `y` and the full weight against `z`'s shape, via `packing._check_against_z` |
| `_check_form`, `_check_held` | `:1526`, `:1574` | 19 / 21, 2 / 2 | every held variable against the shape the tables give |
| `sampling_variables` itself | `:2425` | 35 / 121 | calls the above; the container of `y` and the weights; an open leg with held chains |

`_check_stacks`' docstring calls it "a removable check, pending O-18".

**What the entry does not check** (ran): that a store's cores chain, or that the four stores have one length, beyond what falls out of an `IndexError`.

- Rows R1, R2: a number is returned.
- Row N3: an `IndexError` inside `_check_stacks`' own lambda at `:1388`.
- Rows 3, 13: `IndexError`.

**The tables `_SHAPES` and `_KIND_SHAPES`** (`:883`, `:929`; read).

- `_SHAPES` maps each of the engine's 41 *variables* (`xi`, `mu`, `nu`, `eta`, `z`, `r`, the tildes, the dots, the blocks) to a triple `(index, jet sizes, size)`:
  - index: by bond, site or mode;
  - jet sizes: the box `F`, the input's (`'leaf'`), or absent (`'none'`, a block);
  - size: the name of the last axis's size (`'rL'`, `'nD'`, `'N'`), or for a block the core it stands for.
- `_KIND_SHAPES` overrides five entries for the apply and entries kinds, whose `z` is one array with no mode edge.
- `_shape(name, i, setting)` (`:1470`) turns an entry into a tuple of integers.

They are already used to check shapes, but for **one class of input only: the held variables** (`held=`). `_check_held` compares each against `_expected(name, setting)`.

The primary inputs (stores, sample, centers, coordinates, `y`, weights, boundary) are checked by the hand-written functions above, which do not read the tables:

- `_check_stacks` has its own `trailing` dictionary (`:1386`) for the six direction names.
- `_check_data_space` rebuilds `z`'s shape itself (`:1450` to `:1455`) and does not call `_shape('z', ...)`.

So the engine holds a small declarative shape language for its outputs and intermediates, and checks its inputs by hand beside it.

### 3.3 The packing checkers

Read and counted. `backend/sampling/packing.py` has **172 check lines of 258 body lines (67%)**, the most check-dense file in the library.

| Function | `:line` | Check / body | What it checks |
|---|---|---|---|
| `_require_input_jets` (behind `check_vectors`) | `:499` | 24 / 27 | a tuple or list; `d` arrays; each with at least `m + 1` axes and jet sizes >= 1; one `W`; each mode size `N_i` |
| `check_index`, `_require_index_members` | `:586`, `:405` | 6 / 7, 8 / 13 | `d` members, integer dtype, one shape `W` exactly |
| `_check_data` (behind the six `check_<kind>_data` / `_full_weight`) | `:641` | 23 / 39 | containers, the count, then `_check_against_z` |
| `_check_against_z` | `:882` | 19 / 33 | exactly `z`'s shape, except that an axis of a named stack may be 1, with one pattern of size-1 axes across the `d` arrays |
| `pack_vectors`, `unpack_vectors`, `pack_index`, `unpack_index` | `:216`, `:339`, `:434`, `:471` | 24 / 36, 14 / 17, 6 / 9, 7 / 8 | their own arguments |

"Checkers, not guarantees" still holds. `check_probe_data`, `check_apply_data`, `check_probe_full_weight` and `check_apply_full_weight` have 0 call sites by name; they are reached through `LeastSquaresBatch.check` by lookup.

`_check_against_z` is shared by the checkers, the engine and the oracle. It is the one place where a single statement of a shape rule serves three callers.

## 4. The size of the problem now

### 4.1 `raise` sites by area

Counted: every `ast.Raise`. The library has no `assert`.

| Area | `raise` sites | Largest files |
|---|---|---|
| frontend | 232 | `uniform_tucker_tensor_train` 38, `corewise_vectors` 37, `tucker_tensor_train` 36, `tangent_vectors` 33, `fitting` 32, `uniform_tangent_vectors` 31, `manifold` 16 |
| `backend/sampling` | 166 | `sampling_variables` 63, `packing` 49, `jets` 31, `data_preparation` 13 |
| `backend/algebra` | 129 | `uniform_padded_frames` 21, `ranks` 18, `padded_frames` 12, `fv_operations` 11 |
| `backend/optimization` | 79 | `optimizers` 36, `geometry` 19, `fitting` 10 |
| `backend/base` | 61 | `contractions` 30, `common` 13, `corewise` 10 |
| `backend/reference` | 29 | `sampling_definitions` 29 |
| **all** | **696** | `ValueError` 486, `TypeError` 177, `NotImplementedError` 11, `RuntimeError` 7, other 15 |

### 4.2 Share of body lines that is checking

Counted. The predicate is the old tool's (`dev/validator/tools/validation_dominated.py`, copied into `measure.py`): a check statement is a `raise`, a call to a helper named like a checker, or an `if`/`for` whose body is those.

The kinds come from `structural_share.py`, which reads the string literals of raise messages and the helper names. It is a regex, good to a few points. Its body total (14,840) differs from `measure.py`'s (14,807) by how nested functions are walked.

| Area | Body lines | All checks | lengths, stacks, ranks, sizes | container, layer, type | boundary | numerical (safe mode) | sharing | options, scalars | unclassified |
|---|---|---|---|---|---|---|---|---|---|
| frontend | 3,511 | 1,171 (**33.4%**) | 491 (14.0%) | 329 (9.4%) | 23 | 136 (3.9%) | 26 | 24 | 142 |
| `backend/sampling` | 2,282 | 756 (**33.1%**) | 218 (9.6%) | 378 (16.6%) | 10 | 0 | 6 | 50 | 94 |
| `backend/optimization` | 1,820 | 334 (18.4%) | 79 (4.3%) | 53 (2.9%) | 15 | 0 | 12 | 72 | 103 |
| `backend/base` | 1,025 | 185 (18.0%) | 56 (5.5%) | 31 (3.0%) | 0 | 0 | 42 (mostly `contract`'s groups) | 17 | 39 |
| `backend/reference` | 608 | 86 (14.1%) | 26 (4.3%) | 28 (4.6%) | 9 | 0 | 0 | 7 | 16 |
| `backend/algebra` | 5,594 | 567 (**10.1%**) | 269 (4.8%) | 38 (0.7%) | 66 | 0 | 94 | 51 | 49 |
| **all** | 14,840 | 3,099 (**20.9%**) | 1,139 (7.7%) | 857 (5.8%) | 123 | 136 | 180 | 221 | 443 |

Reading it:

- Checking that states a **shape relation** is about 1,100 lines, 8% of the code.
- Checking the **container or the layer** is another 850. In the sampling layer it is the larger half, and those messages carry fixes a shape pattern does not produce.
- The frontend has few body lines because its files are mostly docstrings; a third of what is not docstring is checking.
- The old 19% was one figure for everything. Split, the algebra backend is at 10% and the two layers a user meets first are at 33%.

### 4.3 The functions most dominated by checking

Counted. There are two lists, because the plain ratio list is almost all dedicated checkers.

**By ratio, body of at least 10 lines:**

| Check / body | Function |
|---|---|
| 19 / 19 | `_require_ragged_engine_sample`, `backend/sampling/sampling_variables.py:2275` |
| 17 / 18 | `_require_packed`, `uniform_tucker_tensor_train.py:343` |
| 13 / 14 | `check_mode_scales`, `backend/sampling/data_preparation.py:1029` |
| 11 / 12 | `_check_pinned_operands`, `backend/base/linalg.py:836` |
| 11 / 12 | `_UniformCorewiseCoordinates._check_same`, `corewise_vectors.py:507` |
| 11 / 12 | `UT3FrameWeights.validate`, `uniform_tangent_vectors.py:2091` |
| 10 / 11 | `_read_kind_and_order`, `backend/optimization/fitting.py:70` |
| 10 / 11 | `_read_full_weight`, `backend/sampling/jets.py:423` |
| 19 / 21 | `_check_form`, `backend/sampling/sampling_variables.py:1526` |
| 43 / 48 | `TuckerTensorTrain.validate`, `tucker_tensor_train.py:919` |

`t3_concatenate` scores 18 / 18 but is an artifact of the predicate: an `if/elif` chain whose first branch raises is counted whole. Its real checking is two raises.

**Functions that do work, are not named as checkers, and are at least half checking, by check lines:**

| Check / body | Function |
|---|---|
| 32 / 38 | `_probe_pairs`, `backend/sampling/jets.py:446` |
| 28 / 32 | `TuckerTensorTrain.inner`, `tucker_tensor_train.py:2442` |
| 26 / 35 | `affine_jet`, `backend/sampling/jets.py:1769` |
| 26 / 41 | `ut3_unscale_modes`, `backend/sampling/data_preparation.py:893` |
| 25 / 47 | `pack_batch`, `backend/optimization/uniform_fitting.py:39` |
| 24 / 36 | `pack_vectors`, `backend/sampling/packing.py:216` |
| 23 / 36 | `_closure_facts`, `backend/sampling/sampling_variables.py:1991` |
| 18 / 29 | `prepare_batch`, `fitting.py:1118` |
| 17 / 26 | `TuckerTensorTrain.__add__`, `tucker_tensor_train.py:1979` |
| 14 / 17 | `unpack_vectors`, `backend/sampling/packing.py:339` |

89 functions have a body of at least 10 lines that is at least half checking (95 on 2026-12-03). By check lines overall, the largest are `T3Frame.validate` (69), `_setting` in the reference (46), `TuckerTensorTrain.validate` (43), `_check_stacks` (36) and `sampling_variables` (35).

## 5. The mistakes, replayed

Ran: `replay_today.py` calls the library function for each recorded mistake on the recorded inputs (same seeds). It classifies automatically:

- `SILENT-WRONG`: returned, and an oracle says wrong;
- `silent`: returned, no oracle objection;
- `LIB-RAISE`: the innermost frame is a `raise` statement in `t3toolbox`;
- `OPAQUE`: the exception comes from numpy or Python.

I then read every row.

**The old prototype scripts never called the library.** `dev/validator/prototype/replay_mistakes.py` and `replay_extras.py` called the prototype matcher. The library's behaviour was recorded by `experiments/exp_mistakes.py` and `exp_followups.py`. I took the 56 mistakes and their ids from `replay_rows.json` and made library calls of them.

Names adapted:

- modules moved to `backend/{algebra,sampling}/`;
- "variations" are coordinates;
- `t3_orthogonal_representations` returns `(frame, centers)`, and the centers stand in for the old `var` (same shapes);
- `tv_retract(frame, centers, coordinates)`.

**Dropped:** rows 43, 44, 45. They were variants of 41, 42, 38 under another prototype contract, not library calls. No row's function is gone.

### 5.1 Tally

| Class | 2026-12-03 | Today | Rows today |
|---|---|---|---|
| silently wrong | 5 | **3** | 22, 36, 73 |
| silently right (a permissive path) | 7 | **6** | 8, 9, 41, 42, 70, 71 |
| opaque error (numpy's or Python's, or a library message that misleads) | 23 | **22** | 3, 4, 13, 17, 21, 26, 28, 29, 34, 35, 38, 39, 40, 47, 48, 50, 51, 52, 58, 59, 60, 69 |
| weak error (the library's, naming neither function nor argument) | 6 | **8** | 2, 14, 23, 24, 25, 30, 31, 32 |
| good message | 15 | **17** | 5, 6, 7, 12, 16, 18, 19, 54, 55, 56, 61, 64, 65, 66, 67, 74, 75 |
| controls passing | 18 of 18 | 15 of 16 | row 63 (`ut3_apply` with a ragged `ww`) is now a refusal, by design of the packing arc |

Five rows changed class:

| Row | Mistake | Then | Now |
|---|---|---|---|
| 14 | `t3_apply`, `tt_cores` short | silently wrong | weak: `ValueError: ragged_scan: the sequences have different lengths [2, 3]` (`backend/base/common.py:149`) |
| 29 | `t3_inner_product`, `d = 3` against `d = 2` | silently wrong | opaque, **by accident**: numpy's `dimensions in operand 0 for collapsing index 't' don't match (2 != 1)`, raised where the truncated chain is closed with ones (`t3_linalg.py:235`) |
| 2 | `t3_probe`, `ww` short | opaque (`IndexError`) | weak: `ragged_map: the sequences have different lengths [3, 2]` |
| 64 | `ut3_apply`, ragged `ww` with a wrong width | opaque | good, for another reason: a ragged `ww` is refused whole, naming `packing.pack_vectors(ww, N=6)` |
| 74 | a ragged point to `ut3_apply` | silently right | good refusal (`_require_layout`), naming `apply.t3_apply` |

### 5.2 The four `zip` truncations and the broadcast

All ran.

| Call | Still returns a number? | What happens |
|---|---|---|
| `t3_apply((B, G[:2]), ww)` (row 14) | **no** | `ValueError: ragged_scan: the sequences have different lengths [2, 3]`; likewise the other way round (row 14b) |
| `t3_add(x, y)`, `d = 3` and `d = 2` (row 22) | **yes** | a T3 with 2 Tucker and 2 TT cores |
| `t3_inner_product(x, y)`, `d = 3` against `d = 2` (row 29) | **no on the recorded input; yes in general** | the recorded input raises numpy's einsum error, because `x`'s bond after two cores has size 2 and the closing vector size 1. With that bond of size 1 (row 29b) it returns `-0.662` |
| `t3_to_dense((B[:2], G))` (row 36) | **yes** | shape `(4, 5)`; `(B, G[:2])` likewise (row 36b) |
| `apply.t3_apply((B, G), ww)` with `G[1]` of left rank 1 against `G[0]`'s right rank 2 (row R1) | **yes, it still broadcasts** | returns three numbers |

On the same mismatched cores as R1:

- `t3_probe` returns arrays (R2);
- `t3_inner_product` returns a number (R4);
- `t3_to_dense` raises numpy's `cannot reshape array of size 10 into shape (2,10)` (R3).

Of the four truncations: one is closed (by a fix two levels down, not a check in `t3_apply`), one is closed by luck on one input, and two are open. The broadcast is open.

### 5.3 Mistakes natural to the new objects, on raw backend tuples

All ran (rows N1 to N26; N20 is a control). The frontend column is from `frontend_new_objects.py`, also ran.

| Row | Mistake on raw tuples | What the backend does | The same through the frontend |
|---|---|---|---|
| N1 | a frame whose `L` has 2 cores (`d = 3`), to `tv_to_dense` | returns, and the value is right (the last left core is not read) | `T3Frame(...)` raises: `All core sequences must have length d=3` |
| N2 | a frame whose `U` has 2 cores, to `tv_to_dense` | opaque: `IndexError: tuple index out of range` (`fv_conversions.py:115`) | raises at construction |
| N3 | a frame whose `R` has 2 cores, to `tv_probe` | opaque: `IndexError` inside `_check_stacks`' own lambda (`sampling_variables.py:1388`) | raises at construction |
| N4 | a frame whose `D` has 2 cores, to `tv_orthogonal_gauge_projection` (the Riesz map) | **silently wrong**: returns 2 Tucker and 3 TT coordinates | raises at construction |
| N5 | coordinates with `V` of 2 members | **silently wrong**: `tv_to_dense` drops the third Tucker term (off by 32) | `T3Tangent: the frame has d=3 sites; the coordinates have len(V)=2, len(H)=3` |
| N6 | coordinates given as `(H, V)` | opaque: numpy broadcast error | refused by `_check_coordinates` |
| N7, N8 | coordinates, or centers, of another point's ranks | opaque: numpy einsum / broadcast errors (`tv_operations.py:153`, `:988`) | `T3Tangent: coordinates V[1] has shape (2, 5); the frame's slot needs (3, 5)` |
| N9 | a base point `(frame, centers)` where the frame goes | opaque: `not enough values to unpack (expected 4, got 2)` | a `TypeError` from the class |
| N10, N12 | tangents with stacks `K = (2,)` and `K = (3,)`, to `corewise_add` and the backend geometry's `inner` | opaque: numpy broadcast error (`base/corewise.py:68`, `:266`) | `+: different stacks K + C: (2,) and (3,)` |
| N11, N13 | stacks `K = (1,)` and `K = (3,)` | **silent**: broadcasts, returns the stack `(3,)` | refused: `different stacks K + C: (1,) and (3,)` |
| N14 | the backend metric on coordinates at two frames of other ranks | opaque: numpy broadcast error | refused (`_require_same_frame`) |
| N15 | coordinates with `K = (2,)` at a frame with `C = (3,)` | opaque: numpy `shape mismatch: objects cannot be broadcast` | refused |
| N16, N17, N18 | **a wide boundary leg (sizes 2, 3) to a metric function with the default `'ones'`**: `tv_orthogonal_gauge_projection`, `tv_oblique_gauge_projection`, `ManifoldGeometryOps.riesz` | **good refusal, in the backend** (message below) | the same message with `ManifoldGeometry.inner` as `who` |
| N19 | the same frame's coordinates to `ManifoldGeometryOps.inner(a, b)` | **silent**: returns the coordinate dot (the metric with both legs open); the member takes no boundary argument, so it cannot ask | `MANIFOLD.inner` raises by default and returns with both legs `None` |
| N21, N22 | a closing vector of size 3 for a leg of size 2 | good, in two wordings: `tt_boundary_vector` (no function named) and the engine's `_check_boundary` | |
| N23 | `t3_inner_product` with open legs of sizes 2 and 1 | good: `the open left boundary leg is contracted between the operands, so its sizes must agree; got 2 and 1` (no function named) | |
| N24 | `left_boundary='open'` | good: `a boundary argument is an array, None or 'ones'; got the string 'open'` (no function, no argument named) | |
| N25 | `fv_concatenate` over a seam whose ranks disagree | good: names the function, the seam and the basis | |
| N26 | a frame whose `U` has 2 cores, to `tv_gauge_residual` | returns, and the value is right (the last up core is not read) | raises at construction |

The N16 refusal reads: `tv_orthogonal_gauge_projection: the left boundary leg has size 2, and left_boundary='ones' would close it with ones, which the coordinate metric and the gauge cannot see through. Pass left_boundary=None ... or close the point first: ...`

Tally of the 25:

- good refusal: 8;
- opaque: 10;
- silently wrong: 2;
- silent with the right value: 2;
- silent broadcast, or a choice made unasked: 3 (N11, N13, N19).

**The pattern.** The redesign's new preconditions are checked well on raw tuples, because they were written as backend helpers (N16 to N18, N21 to N25). The old facts about objects are checked only by the classes. So on raw tuples, "a frame's families fit" and "coordinates fill the holes" behave as the T3 facts did on 2026-12-03: mostly an opaque numpy error, and a silent truncation where a `zip` meets a short family.

## 6. The open wrong answers: what a shape check at entry would close

Sources: the promoted set and table 1b of `dev/refactor/08_ROADMAP.md` section 1, and S1 to S19 of `dev/howdoi/LIBRARY_FINDINGS.md`. "Ran" refers to `findings_rerun.out.txt` or the replay.

Verdicts:

- **yes**: a check of shapes, lengths or containers at entry refuses the input.
- **yes, type**: an `isinstance` or dtype check does it; nothing about shapes.
- **partly**: structural, but not a shape equality (a relation between sizes, or the content of a host mask).
- **no, values**: only the numbers can tell.
- **no, not input**: the input is fine; the function, a default or a document is wrong.

### 6.1 The promoted set (20)

| # | What | Status today | Verdict |
|---|---|---|---|
| A | uniform tangent's `to_ut3().norm()` is 0 | fixed 2026-12-12 (the notes) | closed |
| B | `ut3_norm` / `ut3_inner` wrong on unsquashed input | fixed 2026-12-12 (the notes) | closed |
| C | float32: `allclose` rejects correct results | not re-run | no, not input |
| 3 | `x + u`, `x * u` with a tangent builds object-dtype cores | **ran: still so** | yes, type |
| 4 | `X * x`, dense on the left, returns an object array of T3s | **ran: still so** | no, not input (numpy dispatches element by element; the cure is `__array_ufunc__`, not a check) |
| 6 | uniform `inner` does not check the stack | **ran: still so** (`(4,)` returned; ragged raises) | **yes** |
| 11 | uniform `rank_adjustment_sweep` changes the tensor | not re-run | no, not input |
| 24 | `jet_contract` wrong when `order` exceeds an operand's jet length | not re-run | yes (a jet axis's size against `order`), if refusing is the cure wanted |
| 30 | `align_padded` with non-minimal old ranks gives a non-orthogonal frame | not re-run | partly: integers only, but an inequality against the structurally minimal ranks |
| 31 | `from_vector` reads the start of a too-long vector | **ran: still so** | partly: one line (a length against a sum of products of sizes), not something a pattern states |
| 32 | `assume_orthogonal` with a wide boundary leg | fixed by the redesign (the notes): raises | closed, by a boundary precondition |
| 33 | a gradient of other ranks through `tree_map` / optax | not re-run | no, not input of ours (jax's function) |
| 82 | `from_t3` with a width below a rank truncates | fixed 2026-12-06 | closed |
| 83 | `randn` with rank sequences of the wrong length | **ran: still so** (shape `(10, 11)`) | **yes** (lengths `d`, `d + 1`) |
| 84 | `x + ux` returns a broken T3 | **ran: still so** | yes, type |
| 85 | `MANIFOLD.frame(ux)` | **ran: closed by the redesign**; `MANIFOLD.base_point(ux)` returns a `UT3BasePoint` | closed |
| 12a | a docs page states something false | not re-read | no, not input |
| 2 | `x / y` raises a misleading `TypeError` | **ran: still so** | yes, type (a message, not a wrong answer) |
| 14 | `stack` of different ranks fails inside numpy | **ran: still so** (`inhomogeneous shape`) | **yes** |
| 22 | `safety.frames_equal` raises on frame objects | **ran: still so** | yes, type (or accept the object) |

Of the 15 still open: 4 yes by shape (6, 14, 83, 24), 4 yes by type (2, 3, 22, 84), 2 partly (30, 31), 5 no (C, 4, 11, 33, 12a).

### 6.2 Table 1b (16)

| Defect | Status today | Verdict |
|---|---|---|
| `tt_squash_tails` turns float32 into float64 | not re-run | no, not input |
| a float32 numpy frame is refused by every safe-mode precondition | not re-run | no, not input |
| numpy's SVD never returns on a core containing `inf` | not re-run | no, values |
| `T3Frame.to_t3` reads `(D, R)` | superseded: the point is now centers; `to_t3` is on the base point (read, `tangent_vectors.py:951`) | closed by the redesign |
| the trust-region radius ties with CG's first step | not re-run | no, not input |
| `(x - y).norm()` loses accuracy across gauges | not re-run | no, not input |
| mixed forms in `t3_absorb_tucker_into_tt` | not re-run | **yes** (container) |
| the four `zip` truncations | **ran**: two open, one open on some inputs, one closed | **yes** |
| the engine does not check a point's cores against each other | **ran: still so** (R1, R2) | **yes** |
| complex cores accepted, `norm` then wrong | **ran: still so** (1177 against 1829) | yes, type (a dtype) |
| `assume_orthogonal=True` does not check orthogonality | not re-run | no, values |
| `ut3_apply` with garbage padding and all-True masks | **ran: still so** (row 73) | no, values |
| the uniform twin of `fv_share_tucker_coordinates_corewise` averages slices of different real widths | not re-run | partly: structural, but in the content of host masks |
| the Newton display's `x_norm` reads padding | not re-run | no, not input |
| a jax entries index out of range reads a zero column | not re-run | no, values |
| `rescale_direction`: a 0-d float32 `length` | not re-run | no, not input |

Of the 15 still open: 3 yes by shape or container, 1 yes by dtype, 1 partly, 10 no.

### 6.3 S1 to S19

| # | What | Verdict |
|---|---|---|
| S1 | a shared companion from another base point is accepted | no, values (the same shapes at another point); it needs an identity |
| S2 | `truncated_svd` floors the rank at 1 (**ran: still so**) | no, not input |
| S3 | the alignment loop can stop after the truncating pass | no, not input |
| S4 | `contract('XaY,XaY->', a, a)` raises as underdetermined (**ran: still so**) | no, not input (a rule of the interpreter) |
| S5 | `left_orthogonalize_tt_cores()` then `is_left_orthogonal()` is False | no, not input |
| S6 | `T3Weights.is_consistent_with` and `t3_weighted_norm` disagree on unstacked weights for a stacked tensor (**ran: the checker says False**) | no, not input: two shape rules disagree. Writing one pattern would force the decision; that is the plan's "broadcasting exception" case, not a missing check |
| S7 | the uniform `U` store differs between `jit` and eager | no, not input |
| S8 | `adam` differs between the layers | no, not input |
| S9 | unsafe mode on a non-orthonormal frame | no, values |
| S10 | rank continuation reduces to minimal ranks on a corewise geometry | no, not input |
| S11 | fourteen false signature comments on the SVD functions, two return shapes among them | no at entry (the plan's comment lint in signature-check mode would see the two return shapes; that is the lint, not the matcher) |
| S12 | the regularizer's guard gives a stale reason | no, not input |
| S13 | a `c` of the wrong shape to `probe_transpose` names an internal variable (**ran: still so**: `the held JtJp_seed[0] has shape ...`) | **yes**: a check at the method's entry that names `c` |
| S14 | the uniform `from_point` on wide legs speaks of minimal rank | no: the check exists, its words are wrong |
| S15 | uniform tangent at `d = 1` is not implemented and says little | no: a refusal exists, its words are thin |
| S16 | docstrings still say masks are "canonically a prefix" | no, not input |
| S17 | the dense reference calls the library's dense functions | no, not input |
| S18 | the safe-mode tolerance is chosen by "is this jax" | no, not input |
| S19 | the backend uniform geometry reads masks from two places | partly: a structural check, but on the content of host masks, not on shapes |

Of 19: 1 yes (S13), 1 partly (S19), 17 no.

### 6.4 The honest total

| List | Open | yes, by shape or container | yes, by a type or dtype check | partly | no |
|---|---|---|---|---|---|
| promoted set | 15 | 4 | 4 | 2 | 5 |
| table 1b | 15 | 3 | 1 | 1 | 10 |
| S1 to S19 | 19 | 1 | 0 | 1 | 17 |
| **all** | **49** | **8** | **5** | **4** | **32** |

A shape matcher at entry would close **8 of the 49**. A plain type or dtype check, which needs no matcher, closes 5 more.

The 8 are:

- the uniform `inner`'s stack (6);
- `stack` of different ranks (14);
- `randn`'s rank lengths (83);
- `jet_contract`'s jet length (24, if refusing is the cure);
- the mixed-form `t3_absorb_tucker_into_tt`;
- the `zip` truncations;
- the engine's unchecked bond chain;
- the name in `probe_transpose`'s refusal (S13).

Three of those are silent wrong answers: the truncations, the bond chain, and the uniform `inner`.

Two things the tables cannot show:

- The matcher's larger effect in the 2026-12-03 replay was never on wrong answers. It was on the opaque errors, and 22 of those are still there.
- None of the redesign's own findings (S1 to S19) is a shape mistake. What that arc found wrong concerned values, identity and defaults.

## 7. Pinned messages

Counted over `tests/**/*.py` (101 files).

| | Count |
|---|---|
| `assertRaisesRegex` | **455**, in 56 files |
| `assertRaises(` with no regex | 316, in 52 files |
| `assertWarnsRegex` | 4 |
| reads of `.exception` (a message examined by hand) | 32, in 13 files |
| `pytest.raises`, `match=` | 0 (the tests are `unittest`) |

So roughly **490 assertions depend on message text**, against 316 that depend on the exception's type alone.

By family (`assertRaisesRegex` per file):

| Family | Files and counts |
|---|---|
| padded frames and starts | `backend/test_padded_start` 27, `backend/test_padded_frame` 25, `backend/test_uniform_padded_frame` 18, `test_aligned_padded_frame_frontend` 11 |
| sampling and the engine | `test_sampling_graph` 21, `test_sampling_definitions` 17, `test_sampling_uniform` 12, `test_frontend_sampling` 10, `test_sampling_variables` 7, `test_sampling_boundary` 7, and eight more files of 1 to 5 |
| packing, jets, data | `test_packed_frontend` 20, `test_packing` 19, `test_data_preparation` 16, `test_ragged_sequences` 11, `test_jet_contract` 10 |
| optimizers and fitting | `test_optimizers_frontend` 20, `backend/test_uniform_fitting` 8, `backend/test_optimizers` 7, `test_fitting` 7, `test_oracle_data_space` 7, `test_least_squares_oracle` 6 |
| the redesign's objects and boundaries | `test_corewise_vectors` 14, `test_boundary_arguments_ut3` 13, `test_boundary_rule_frames` 11, `test_uniform_base_point_cotangent` 7, `test_genuine_end_cores` 6 |
| dispatch | `test_dispatch` 19 |
| the interpreter | `test_contractions_interpreter` 10 |

**What convention do they pin?** Two, very unequal in number (read).

- **Almost all pin a keyword or short phrase from the middle of the message**, as a substring: `'boundary=None'`, `'real slots'`, `'tied filters'`, `'of the type of z'`, `'old block must fit'`, `'inconsistent'`.
  - A minority pin a prefix naming the function: `'dense_probe: ww\\[1\\] has the jet sizes'`, `'pack_batch: packs a ragged batch, once'`.
  - No rule says the prefix is pinned.
- **One file pins "the words before the first `;`" exactly**: `tests/test_ragged_sequences.py`.
  - Stated in its module docstring, lines 6 to 8.
  - Built by `_refusal_rows` at `:215`, a written-out table of (call, exception, words).
  - Compared with `assertEqual` on `message.split(';')[0]` at `:475`, `:643`, `:836`.
  - Each refusal's named fix is then run.

**Is the order of checks pinned?** In that one file, deliberately. Its docstring says the table has "rows whose answer would differ if the order of the checks (the container, the count, the members) were another". I found no other test that states an order, though any test feeding an input wrong in two ways pins one implicitly. `packing`'s docstrings also state orders in prose ("read before `shape`").

**Is there a written convention for refusal wording?** Not as a page. `docs/contributor/` has 27 pages and no section on how to word a refusal. What exists is scattered:

| Where | What it says |
|---|---|
| `backend/sampling/packing.py`, module docstring ("Errors, the rule of the sampling layer") | a wrong container is a `TypeError`; a wrong count, shape, size or dtype a `ValueError` |
| `docs/contributor/numerical_contract_catalog.md:107` | "A good message names the way out (the unchecked variant, or unsafe mode)" |
| project `CLAUDE.md`, "Errors and checks" | "A default that would give a wrong answer raises and names the choices" |
| `dev/validator/DECISIONS.md` item 8; `PLAN.md` 4.3 | the maintainer's rule for the matcher: a message helps the user who meets it and names the fix where it is clear; a reviewed message is replaced only by a better one; "a test of a refusal pins the first line" |
| `tests/test_ragged_sequences.py` | the only executable statement of "the words before the first `;`" |

The `TypeError` / `ValueError` split is followed in the sampling layer and in the redesign's code. The old algebra checks use `ValueError` throughout.

## 8. Where the questions rest on something that is not so

1. **"About 17 `validate()` methods."** There are 15, on 15 classes of which 4 are private bases, so they serve 19 public classes. With the two `LeastSquaresBatch.check` methods that is 17 checkers of objects.
2. **`_SHAPES` and `_KIND_SHAPES` are not tables of input shapes.** They describe the engine's variables. They check inputs only for held variables; the primary inputs are checked by hand beside them (3.2).
3. **"The four `zip` truncations" are no longer one case.**
   - `t3_apply` is closed, by `ragged_scan` refusing unequal lengths: a fix in `base/common.py` that no note I read connects to this list.
   - `t3_inner_product` is closed on the recorded input only, by an accident of the boundary closing.
   - `t3_add` and `t3_to_dense` are open.
4. **The prototype replay scripts did not record what the library did.** They ran the prototype matcher. The library's behaviour is in `experiments/exp_mistakes_output.txt` and `exp_followups_output.txt`.
5. **"The backend offers the checkers and runs none of them itself"** (project guide) describes the numerical checks. For structural preconditions of functions the backend now runs them, with the frontend passing its own name in as `who=`. The best-worded structural checks in the library, the boundary family, live in the algebra backend.
6. **The plan undercounts what the matcher replaces in the frontend.** "13 `validate()` methods become matches" misses the two corewise classes. It also misses that, since the redesign, the checks of "same stack", "same frame structure", "at this point" and "the right class" live in about fifteen `_require_*` / `_check_*` helpers outside `validate()` (section 2), about as many lines again.
7. **`ut3_apply` no longer takes a ragged sample, and a ragged point given to it is refused.** Two of the five "permissive inputs a strict pattern would start refusing" (plan section 7; survey E, false positives 3 and 5) are gone. The library refuses them itself, with messages that name the packer and the twin.

## Files in `/tmp/claude-1000/s/175156383156/scratchpad/scout2/`

**Replay (question 5)**
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/replay_today.py`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/replay_today.out.txt`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/replay_today_rows.json`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/frontend_new_objects.py`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/frontend_new_objects.out.txt`

**Open findings re-run (question 6)**
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/findings_rerun.py`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/findings_rerun.out.txt`

**Measurement (questions 2, 3, 4)**
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/measure.py`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/measure.out.txt`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/measure.json`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/structural_share.py`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/structural_share.out.txt`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/backend_publics.py`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/backend_publics.out.txt`

**`validate()` bodies (question 1)**
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/dump_validate.py`
- `/tmp/claude-1000/s/175156383156/scratchpad/scout2/validate_bodies.txt`