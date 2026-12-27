# The old uniform modules against `t3toolbox/uniform/`

Branch `uniform-masks`, commit dc3fade99, 2026-12-27. Read-only: nothing in the repository was changed.
**[run]** marks what was verified by running both sides (scripts `c1.py` ... `c7.py` beside this file). Everything else is from reading. The full test suites were not run.
Line references in the "New" columns: `ttt` = `uniform/tucker_tensor_train.py`, `tv` = `uniform/tangent_vectors.py`, `ts` = `uniform/tangent_sampling.py`, `cv` = `uniform/corewise_vectors.py`, `mf` = `uniform/manifold.py`.

## The short answer

The computations agree. On T3s with ranks that vary over a stack, wide legs and a stack `K`, these gave identical bits in old and new: `base_point`, `randn` (default), `retract`, `to_ut3`, `gauged`, `inner`, `normalized`, `reverse`, `segment`, `squash_tails`, `sum_tangents`, `t3svd`, `minimal_ranks`, the dimension, and `from_t3tangent` [run]. Rank 0, one mode, legs of size 3 and 2, and norms of 1e200 and 1e-200 work too [run]. The numerical preconditions that the geometries state are the same, member by member (compared by script from the signatures).

What is lost is one block of functionality (augmented frames), saving, a few conversions of core-space vectors, jax registration of the geometries, and a check that bundling gave for free.

Of 373 public names, properties, fields and special methods of the old uniform classes and functions:

| Verdict | Count |
|---|---|
| same | 207 |
| different | 69 |
| missing, a one-line combination | 29 |
| missing, real functionality | 12: 8 are `save`/`load`, 4 the augmented frames |
| not applicable (`.data`, `.masks`) | 8 |
| shared: the new package imports it from the old file | 48 names, all of `PackedVectors`, `UT3Masks`, `UT3FrameMasks` |

The members that `UT3Tangent` and `UT3Cotangent` share, and those that the two core-space classes share, are counted once.

## Findings, most important first

### Functionality that would be lost

| # | What | Where | Deliberate? |
|---|---|---|---|
| 1 | **The augmented frames.** `UT3BasePoint.augmented`, `UT3BasePoint.at_augmented_frame`, `UT3Tangent.align_augmented`, `ufv_aligned_augmented_frame`. The arithmetic is in the backend (`uniform_augmented_frames`). What exists only in the old frontend file: bringing target ranks given per mode to one per stack element before the backend lowers those no manifold has, with a warning (`_manifold_ranks` :2626); the zero tensor's empty frame, the refusal of a stack that mixes zero and nonzero points, and the tied check (`_old_base_point` :2642); wrapping a frontend projection for the loop and its cache for jit (`_projection_on_data` :2688). `fitting.augmented_start` does not go through these methods: it calls the backend | `uniform_tangent_vectors.py` :1352, :1420, :2333, :2695 | Yes, for now: unit README, "Not there yet: the augmented frames ..., which belong with fitting" |
| 2 | **Saving anything but a T3.** Frames, points, tangents, cotangents and core-space vectors have no `save`/`load`. The backend's `ufv_save`/`ufv_load` with `kind=` do it [run] | :642, :1120, :1751; `corewise_vectors.py` :671 | Frames and tangents: yes, same README line. Core-space vectors: not mentioned |
| 3 | **The geometries are not jax pytrees.** `jax.jit(f)(MANIFOLD, v)` works with the old geometries and raises `TypeError` with the new; `static_argnums` or closing over works [run]. The old registration is `manifold.py` :1655-1662; `uniform/manifold.py` has none | `uniform/manifold.py`, end of file | Nothing says so |
| 3b | **Masks cannot cross a `jit` boundary.** `UT3Masks` is not a pytree: as a traced argument it is refused, and a jitted function cannot return the pair that most functions return, e.g. `jit(lambda z: ut3.squash_tails(z, m))` raises. The old object carried its masks through as static data. Closing over the masks, or `static_argnums`, works, and rebuilt equal masks do not recompile [run] | `uniform_tucker_tensor_train.py` :411 | Partly: README lists "letting jax trace the masks" as a later step |
| 3c | **Core-space vectors**: no `allclose`, `stack`, `unstack`, `to_t3corewisetangent`, nor either conversion of a covector. Tangents and cotangents at a frame have all of these. Each can be combined from others, but with a stack `K` the combination needs masks repeated over `K`, for which there is no public function but `UT3Masks.stack((masks,) * k)` [run] | table of `corewise_vectors.py` below | Nothing says so |

### Behaviour a user would notice

| # | What | Evidence |
|---|---|---|
| 4 | **The results of the transposes and Hessians hold numbers at slots that are not in use.** All nine new functions (`*_corewise_transpose`, `*_corewise_hessian`, `tangent_*_transpose`) return what the engine gives; the old methods set the padding to zero (`_cotangent` :1650, `_masked_coordinates` in `uniform_tangent_vectors.py` :928). This happens with clean input too: the last TT core gets values at the unused slots of the right leg, larger than typical gradient entries (a probe transpose on clean data: up to 29795 outside, 0 before). Every new function reads through the masks, so the slots in use are right. But code that reads the raw arrays, such as an external optimizer (optax, scipy), a norm of the raw arrays, or a max, now sees them, and a `COREWISE` step carries them into the padding of the next point [run]. | [run] `c4.py`. Consistent with `STATEMENT.md`, principle 7 ("Junk slots can hold anything"); the docstrings of these functions do not say it |
| 5 | **A core-space vector made at a point of other ranks is no longer detected.** Same widths, other masks: the old `pushforward`, `COREWISE.retract`, `+`, `coordinate_dot`, `pair` and the six `*_corewise_tangent`/`hessian` raise `ValueError`; the new ones compute. Inherent: a new vector holds no masks. In the same way `ut3.norm(x, masks_of_another_T3)` gives a wrong number (41.32 for 54.45) | [run] `c6.py`. The README names this worry; `None` must be written, but a wrong set of masks of the right widths is not noticed. On the manifold the safe-mode orthonormality check will usually notice wrong masks |
| 6 | **`randn` leaves the raw draw in the padding.** `MANIFOLD.randn(entrywise=True)` and `COREWISE.randn` returned zero padding by default and had `zero_padding=False` for the raw draw; the option is gone and the behaviour is that of `False`. The numbers at the slots in use are the same | [run] raw squared norm 113.2 for a true 74.1 |
| 7 | **`shared(COREWISE, s).inner` and `.norm` no longer check that the groups fit.** Groups of modes of sizes 4 and 5 raise `ValueError` in the old, give a number in the new (`uniform/manifold.py` :552, :568) | [run] |
| 8 | **`project_ambient`: `'open'` replaces `'ones'`.** The old default `'ones'` meant "slot `k` of `z` meets slot `k` of the frame"; the new default `'open'` means the same, and each version refuses the other's word. A search-and-replace of callers has to know this | [run] `c2.py`, `c7.py` |
| 9 | Renamed arguments: `tangent_stack_shape=` is `stack=` in every `randn` and `zeros`; `stack_frame`/`unstack_frame` are `stack`/`unstack`; `shared_data=` is last in `project_ambient` | reading |
| 10 | `zeros` takes the dtype of the frame or point; the old gave float64 at float32 (an improvement) | [run] |
| 11 | The residuals `orthogonality_residual` and `consistency_residual` were kept on the object after the first use; the new functions compute them at every call. A caller that asks repeatedly at one frame pays each time (whether the safe-mode checker itself used the kept value was not traced) | reading |
| 12 | `t3toolbox.uniform` is not reachable after `import t3toolbox` alone [run], none of its names are in `t3toolbox/__init__.py`, and no page of `docs/` mentions the package | search |

### What looks like a bug in the new code

| # | What | Where |
|---|---|---|
| B1 | `ut3.corewise_equal(x, other, ...)` raises `AttributeError` if `other` is not a `UT3Supercores`, against its docstring: "`False` on any mismatch, never an error". The old one returns `False` [run] | ttt:544 |
| B2 | `from t3toolbox.uniform import *` replaces Python's `sum` by the tensor sum, since `sum` is in `__all__` [run] | ttt:43, :571 |
| B3 | `UT3Supercores.stack` and `.concatenate` accept objects of other classes with the same attributes: two old `UniformTuckerTensorTrain` stack into a `UT3Supercores`, their masks dropped without a word [run]. `UT3FrameSupercores.stack`/`.concatenate` give `AttributeError` for a wrong class; `_AtFrame` has the named refusal | ttt:253, :309; tv:156, :169 |
| B4 | `ut3.load` refuses a file of another object with old names and an old way out: "not a UniformTuckerTensorTrain; load it with UT3Frame.load" [run] | ttt:419 (text in the backend) |
| B5 | `UT3Masks.stack` of masks of different widths gives numpy's "inhomogeneous shape" error; the arrays' `stack` names the problem and the way out [run] | `uniform_tucker_tensor_train.py` :561 |
| B6 | `stack_tangents(())` gives `IndexError`, `UT3Supercores.stack(())` too [run] (the old ones were no better) | tv:996, ttt:309 |

Not a difference: `jax.grad` through `MANIFOLD.retract` is nan in both [run].

### Refusals: what the messages lost

| Call | Old | New |
|---|---|---|
| ragged object given to a uniform function | names both layers and the conversion each way | "x must be a UT3Supercores; got a TuckerTensorTrain" [run] |
| `x * v`, `x + v`, `v * x` with a core-space vector | "a corewise vector or covector is not a tensor. The point with the cores x + v is COREWISE.retract(x, v); the tensor of v at x is x.pushforward(v)" | `x * v` talks of the elementwise product of two tensors; `x + v` of `direct_sum`; only `v + x` names `pushforward` [run] |
| `x + 1.0`, `sum([x, y])` | says what was given, that the ragged layer adds numbers, and how to close the legs with two environments joined | one text for all: `direct_sum`, `squash_tails` [run] |
| `x / y` | named | Python's own message, about `float` and `UT3Supercores` [run] |
| `project_ambient(..., left_boundary=vector)` | "to close them first, squash it (z.squash_tails(a, b))" | a shape message [run] |
| a frame that is not orthonormal | names `base_point` and `orthogonal_representations` as the way out | better in one way (says the size of the deviation and asks whether the masks are this frame's), but no longer says how to make one [run] |
| samples in the wrong form | - | the same, with the way out (`_sample_notes` is shared) [run] |

### Docstring content that explains something a user needs, and is not in the new code

| Content | Old place |
|---|---|
| Diagram of a padded slice with `T`/`F` masks along both bonds; which slots of each store are real | `UT3Frame` :211 |
| Network diagram of the left-canonical point and the layout of the centers | `UT3BasePoint` :984 |
| When two coordinate arrays are the same vector, and the same covector | `UT3Tangent` :1910, `UT3Cotangent` :2426 |
| Purpose, fixed point, jit advice and compile time of the aligned frame | `ufv_aligned_augmented_frame` :2695 |
| The three projections by type; the metric counts the boundary legs in, and how to get the metric with a leg closed | `ManifoldGeometry` `manifold.py` :311 |
| A retraction above minimal rank is of first order, may leave redundant ranks | `ManifoldGeometry.retract` :525 |
| The corewise Gauss-Newton Hessian is singular; Newton needs a regularizer | `CorewiseGeometry` :1282 |
| Uniform truncates by rank only: why there is no `rtol`/`atol` (kept, shorter, in the new `t3svd`) | `t3svd` :2200 |
| `np.tile(a, k)` and `np.concatenate([a, a])`: closing a direct sum in one environment | `direct_sum`, `direct_sum_stack` :1080, :1149 |
| Why `jax.grad` of `norm` is finite on padded trains; the float32 range without orthogonalization | `norm` :1229 |
| What to use instead of a truncating conversion | `from_t3` :751 |
| Ranks that vary over the stack, by example; the deliberate absence of `from_canonical`, `from_tensor_train` (a comment) | `randn` :2512, :2553 |
| Worked examples: 80 docstrings with doctests in the four old files (the ragged half of the two two-layer files included, and `PackedVectors`), 23 in the new package | throughout |

### What the new package imports from the old files

These have to move before the old files can go: `PackedVectors`, `UT3Masks`, `_require_packed`, `_require_right_leg_closed`, `_sample_notes` from `uniform_tucker_tensor_train.py` (with what they use: `_NO_OPEN_RIGHT_LEG`, `_packed_fix`, `_repack`, `_given_where_packed`, `_packed_already`, `_real_slots`, `_map_leaf_pairs`), and `UT3FrameMasks` from `uniform_tangent_vectors.py`. `safety.py` :394-404 and `backend/base/type_patterns.py` know both sets of classes by name. The ragged classes the new code uses (`T3CorewiseTangent` in `corewise_vectors.py`, `tangent_vectors.py`) stay.

### Checks that changed place

Six public functions of the new package do not call `match_types` in their own body: `zeros`, `ones`, `randn`, `load`, `corewise_equal`, `stack_tangents` (found by script). For the constructors the backend refuses most of the same inputs under its own name. The old methods `zeros`, `ones`, `randn` and `narrowed`, `widened` did; the old `load` did not. This is the subject of the separate audit.

## Who still uses the old modules

Modules of the library that import them (outside docstrings), and files elsewhere:

| Old module | Library modules | Tests that import it | Examples that import it |
|---|---|---|---|
| `uniform_tucker_tensor_train` | `__init__`, `optimizers`, `manifold`, `fitting`, `uniform_tangent_vectors`, `corewise_vectors`, `experimental/weights`, and in `uniform/`: `tucker_tensor_train`, `tangent_sampling`, `corewise_vectors` | 71 files | 3 |
| `uniform_tangent_vectors` | `__init__`, `optimizers`, `manifold`, `fitting`, `safety`, `experimental/weights`, `uniform/tangent_vectors` | 42 | 1 |
| `corewise_vectors` (both layers) | `__init__`, `manifold`, `tucker_tensor_train`, `fitting`, `uniform_tucker_tensor_train`, `uniform/corewise_vectors` | 13 | 0 |
| `manifold` (both layers) | `__init__`, `optimizers`, `fitting`; docstrings of most others | 66 | 19 |

Naming an old uniform class anywhere in the text, through `t3toolbox` too: 80 test files, 56 example files (54 of them in `examples/howdoi/`; `fit_hilbert_uniform_newton_cg.py` and `fit_hilbert_uniform_probe_derivatives_newton_cg.py` are the two full fits), 47 pages of `docs/` (most: `howdoi/ragged_uniform.md`, `create.md`, `errors.md`, `stacking.md`, `arithmetic.md`, `ranks.md`, `orthogonalize.md`, `tangent_vectors.md`; also `api_reference.rst`, `boundary_legs.md`, `aligned_augmented_frame.md`, `glossary.md`). In the library, the heaviest users are `fitting.py`, `manifold.py`, `experimental/weights.py` and `optimizers.py`.

## Part 1: every public name

Fields and dunder methods included; private helpers are not. "Missing, one line" gives the line. For the three shared classes only the class is listed.

### uniform_tucker_tensor_train.py

same 52; different 30; missing, one line 1; not applicable 2; shared 31

| Old name, line | Verdict | New | Notes |
|---|---|---|---|
| `PackedVectors` :60 | shared | - | imported by the new package from the old file; all 11 members with it. Its docstring example and message texts name `UniformTuckerTensorTrain` |
| `UT3Masks` :411 | shared | - | imported by the new package; its movers (`direct_sum` ... `stack`) were added for the new package. Checks only that it can be copied: a mask pair with inconsistent `d`, or of integers, is accepted when made and refused where first used [run] |
| `UniformTuckerTensorTrain` :569 | different | `UT3Supercores` ttt:50 | the arrays and `shape`; masks apart |
| `UniformTuckerTensorTrain.tucker_supercore` :581 | same | `UT3Supercores.tucker_supercore` ttt:57 |  |
| `UniformTuckerTensorTrain.tt_supercore` :582 | same | `UT3Supercores.tt_supercore` ttt:58 |  |
| `UniformTuckerTensorTrain.shape` :583 | same | `UT3Supercores.shape` ttt:59 |  |
| `UniformTuckerTensorTrain.masks` :584 | not applicable | - | the caller holds them |
| `UniformTuckerTensorTrain.supercores` :588 | same | `UT3Supercores.supercores` ttt:75 |  |
| `UniformTuckerTensorTrain.data` :596 | not applicable | - | `(*x.supercores, x.shape, masks.data)` |
| `UniformTuckerTensorTrain.d` :618 | same | `UT3Supercores.d` ttt:83 |  |
| `UniformTuckerTensorTrain.n` :623 | same | `UT3Supercores.n` ttt:93 |  |
| `UniformTuckerTensorTrain.N` :628 | same | `UT3Supercores.N` ttt:88 |  |
| `UniformTuckerTensorTrain.r` :633 | same | `UT3Supercores.r` ttt:98 |  |
| `UniformTuckerTensorTrain.stack_shape` :638 | same | `UT3Supercores.stack_shape` ttt:103 |  |
| `UniformTuckerTensorTrain.uniform_structure` :643 | same | `UT3Supercores.uniform_structure` ttt:108 |  |
| `UniformTuckerTensorTrain.tucker_ranks` :651 | same | - | `masks.tucker_ranks` (shared `UT3Masks`) |
| `UniformTuckerTensorTrain.tt_ranks` :656 | same | - | `masks.tt_ranks` |
| `UniformTuckerTensorTrain.structure` :661 | missing, one line | - | `(x.shape, masks.tucker_ranks, masks.tt_ranks, x.stack_shape)`; it was the argument `manifold_dim(x.structure)` takes |
| `UniformTuckerTensorTrain.size` :671 | same | `UT3Supercores.size` ttt:113 |  |
| `UniformTuckerTensorTrain.data_size` :676 | same | `data_size` ttt:580 | function of `x, masks`; a doctest is gone |
| `UniformTuckerTensorTrain.validate` :695 | different | `UT3Supercores.validate` ttt:61 | the arrays only; that masks fit is checked at each call |
| `UniformTuckerTensorTrain.__post_init__` :701 | same | `UT3Supercores.__post_init__` ttt:65 |  |
| `UniformTuckerTensorTrain.__repr__` :705 | same | `UT3Supercores.__repr__` ttt:69 |  |
| `UniformTuckerTensorTrain.apply_masks` :711 | same | `apply_masks` ttt:431 |  |
| `UniformTuckerTensorTrain.to_dense` :720 | same | `to_dense` ttt:440 |  |
| `UniformTuckerTensorTrain.from_t3` :751 | different | `from_t3` ttt:351 | returns a pair. The docstring no longer says that padding never truncates and what to use to reduce ranks |
| `UniformTuckerTensorTrain.to_t3` :777 | same | `to_t3` ttt:366 |  |
| `UniformTuckerTensorTrain.reverse` :791 | same | `UT3Supercores.reverse` ttt:217 | also on the masks |
| `UniformTuckerTensorTrain.segment` :805 | different | `UT3Supercores.segment` ttt:226 | `start`, `stop` are optional now. An empty piece is refused alike [run] |
| `UniformTuckerTensorTrain.concatenate` :842 | different | `UT3Supercores.concatenate` ttt:253 | the seam is checked by `UT3Masks.concatenate` only; on the arrays alone two pieces that do not fit join without a word [run]. Pieces of another class are accepted if they have the attributes [run] |
| `UniformTuckerTensorTrain.squash_tails` :870 | same | `squash_tails` ttt:594 |  |
| `UniformTuckerTensorTrain.unscale_modes` :908 | different | `UT3Supercores.unscale_modes` ttt:170 | same result [run]; the arrays are not masked first; the worked example and the Raises section are gone. No new test |
| `UniformTuckerTensorTrain.__mul__` :961 | different | `UT3Supercores.__mul__` ttt:132 | same values; messages differ (see "Refusals") |
| `UniformTuckerTensorTrain.__rmul__` :995 | same | `UT3Supercores.__rmul__` ttt:151 |  |
| `UniformTuckerTensorTrain.__array_ufunc__` :996 | same | `UT3Supercores.__array_ufunc__` ttt:152 |  |
| `UniformTuckerTensorTrain.__truediv__` :998 | different | `UT3Supercores.__truediv__` ttt:154 | has no check of its own: `x / y` gives Python's "unsupported operand type(s) for /: 'float' and ..." instead of a named refusal [run] |
| `UniformTuckerTensorTrain.allclose` :1013 | same | `allclose` ttt:508 |  |
| `UniformTuckerTensorTrain.corewise_equal` :1051 | different | `corewise_equal` ttt:544 | **raises `AttributeError`** where the second operand is of another class or `None`; the old one returns `False`. The new docstring says "never an error" [run] |
| `UniformTuckerTensorTrain.__neg__` :1064 | same | `UT3Supercores.__neg__` ttt:161 |  |
| `UniformTuckerTensorTrain.__add__` :1072 | different | `UT3Supercores._refuse_sum` ttt:164 | refused on both; one message for all operators (see "Refusals") |
| `UniformTuckerTensorTrain.direct_sum` :1080 | same | `UT3Supercores.direct_sum` ttt:180 | also on the masks; the example with one environment (`np.concatenate([a, a])`) is gone |
| `UniformTuckerTensorTrain.__sub__` :1128 | different | `UT3Supercores._refuse_sum` ttt:164 | as `__add__` |
| `UniformTuckerTensorTrain.__radd__` :1135 | different | `UT3Supercores._refuse_sum` ttt:164 | as `__add__` |
| `UniformTuckerTensorTrain.__rsub__` :1142 | different | `UT3Supercores._refuse_sum` ttt:164 | as `__add__` |
| `UniformTuckerTensorTrain.direct_sum_stack` :1149 | same | `UT3Supercores.direct_sum_stack` ttt:204 | also on the masks; the remark on `np.tile(a, k)` is gone |
| `UniformTuckerTensorTrain.inner` :1182 | same | `inner` ttt:469 |  |
| `UniformTuckerTensorTrain.norm` :1229 | same | `norm` ttt:453 | the docstring lost: `jax.grad` through it is finite on padded trains; the float32 range 1e-19..1e19 |
| `UniformTuckerTensorTrain.entries` :1263 | same | `entries` ttt:887 | the Raises section (TypeError, ValueError, IndexError) is gone; the refusals are the same [run] |
| `UniformTuckerTensorTrain.apply` :1329 | same | `apply` ttt:921 | as `entries` |
| `UniformTuckerTensorTrain.probe` :1392 | same | `probe` ttt:961 | as `entries`; it no longer names the backend call that does return an open right leg (the error does) |
| `UniformTuckerTensorTrain.apply_corewise_transpose` :1469 | different | `apply_corewise_transpose` cv:457 | **not masked**: see finding 4 |
| `UniformTuckerTensorTrain.entries_corewise_transpose` :1548 | different | `entries_corewise_transpose` cv:426 | not masked: finding 4 |
| `UniformTuckerTensorTrain.probe_corewise_transpose` :1586 | different | `probe_corewise_transpose` cv:504 | not masked: finding 4 |
| `UniformTuckerTensorTrain.pushforward` :1668 | different | `pushforward` cv:243 | a direction made at a point of other ranks is not detected: finding 5 |
| `UniformTuckerTensorTrain.pushforward_boundaries` :1713 | same | `pushforward_boundaries` cv:293 | its worked example is gone |
| `UniformTuckerTensorTrain.probe_corewise_tangent` :1750 | different | `probe_corewise_tangent` cv:386 | as `pushforward` |
| `UniformTuckerTensorTrain.probe_corewise_hessian` :1809 | different | `probe_corewise_hessian` cv:624 | findings 4 and 5 |
| `UniformTuckerTensorTrain.apply_corewise_tangent` :1873 | different | `apply_corewise_tangent` cv:351 | as `pushforward` |
| `UniformTuckerTensorTrain.apply_corewise_hessian` :1915 | different | `apply_corewise_hessian` cv:582 | findings 4 and 5 |
| `UniformTuckerTensorTrain.entries_corewise_tangent` :1969 | different | `entries_corewise_tangent` cv:322 | as `pushforward` |
| `UniformTuckerTensorTrain.entries_corewise_hessian` :2005 | different | `entries_corewise_hessian` cv:545 | findings 4 and 5 |
| `UniformTuckerTensorTrain.sum` :2052 | different | `sum` ttt:571 | no `axis`: the old one had it only to refuse (`NotImplementedError` naming `to_t3().sum(axis)`); the new docstring says to convert |
| `UniformTuckerTensorTrain.down_orthogonalize_tucker_cores` :2069 | same | `down_orthogonalize_tucker_cores` ttt:636 |  |
| `UniformTuckerTensorTrain.up_orthogonalize_tt_cores` :2084 | same | `up_orthogonalize_tt_cores` ttt:658 |  |
| `UniformTuckerTensorTrain.left_orthogonalize_tt_cores` :2099 | same | `left_orthogonalize_tt_cores` ttt:680 |  |
| `UniformTuckerTensorTrain.right_orthogonalize_tt_cores` :2114 | same | `right_orthogonalize_tt_cores` ttt:702 |  |
| `UniformTuckerTensorTrain.is_left_orthogonal` :2129 | same | `is_left_orthogonal` ttt:724 |  |
| `UniformTuckerTensorTrain.is_right_orthogonal` :2140 | same | `is_right_orthogonal` ttt:734 | lost: "verify before `t3svd(assume_orthogonal=True)`" |
| `UniformTuckerTensorTrain.minimal_ranks` :2150 | same | `minimal_ranks` ttt:844 |  |
| `UniformTuckerTensorTrain.oversampled_ranks` :2165 | same | `oversampled_ranks` ttt:869 | same values, with and without `sharing` [run]; no new test |
| `UniformTuckerTensorTrain.has_minimal_ranks` :2188 | same | `has_minimal_ranks` ttt:858 |  |
| `UniformTuckerTensorTrain.t3svd` :2200 | same | `t3svd` ttt:749 | same options; returns four values, the masks second; same bits [run] |
| `UniformTuckerTensorTrain.has_shared_tucker_factors` :2249 | same | `has_shared_tucker_factors` ttt:829 |  |
| `UniformTuckerTensorTrain.rank_adjustment_sweep` :2281 | same | `rank_adjustment_sweep` ttt:801 | the worked example (what the other direction leaves) is gone |
| `UniformTuckerTensorTrain.widened` :2337 | same | `UT3Supercores.widened` ttt:264 | also on the masks |
| `UniformTuckerTensorTrain.narrowed` :2368 | different | `UT3Supercores.narrowed` ttt:277 | the arrays alone are cut without a check, slots in use too; `UT3Masks.narrowed` refuses. The old refusal names the edge and the way out (`t3svd`); the new one the last slot in use [run] |
| `UniformTuckerTensorTrain.unstack` :2405 | same | `UT3Supercores.unstack` ttt:304 |  |
| `UniformTuckerTensorTrain.stack` :2411 | different | `UT3Supercores.stack` ttt:309 | an empty tree gives `IndexError` (old `ValueError`, neither helpful); objects of another class are accepted if they have the attributes, e.g. two old `UniformTuckerTensorTrain` [run] |
| `UniformTuckerTensorTrain.contains_jax` :2437 | same | `UT3Supercores.contains_jax` ttt:119 |  |
| `UniformTuckerTensorTrain.to_jax` :2440 | same | `UT3Supercores.to_jax` ttt:122 |  |
| `UniformTuckerTensorTrain.to_numpy` :2446 | same | `UT3Supercores.to_numpy` ttt:125 |  |
| `UniformTuckerTensorTrain.copy` :2451 | same | `UT3Supercores.copy` ttt:128 |  |
| `UniformTuckerTensorTrain.zeros` :2463 | different | `zeros` ttt:375 | no `match_types` of its own: refusals name `ut3_zeros`, and `stack_shape=3` gives "'int' object is not iterable" [run] |
| `UniformTuckerTensorTrain.ones` :2490 | different | `ones` ttt:387 | as `zeros` |
| `UniformTuckerTensorTrain.randn` :2512 | different | `randn` ttt:397 | as `zeros`; the example of ranks that vary over the stack is gone |
| `UniformTuckerTensorTrain.save` :2559 | same | `save` ttt:409 | same file format: each layer loads the other's files [run] |
| `UniformTuckerTensorTrain.load` :2585 | different | `load` ttt:419 | no `match_types`. The refusal of another object's file names old classes: "a saved UT3Frame, not a UniformTuckerTensorTrain; load it with UT3Frame.load" [run] |

### uniform_tangent_vectors.py

same 108; different 19; missing, one line 17; missing, real 10; not applicable 4; shared 17

| Old name, line | Verdict | New | Notes |
|---|---|---|---|
| `UT3FrameMasks` :52 | shared | - | imported by the new package from the old file; its ranks and movers were added for the new package. It has no `widened`/`narrowed`; nor had the old frame |
| `UT3Frame` :211 | different | `UT3FrameSupercores` tv:46 | the docstring lost the layout diagram of a padded slice, the table of which slots are real, and the example |
| `UT3Frame.down_tucker_supercore` :257 | same | `UT3FrameSupercores.down_tucker_supercore` tv:51 |  |
| `UT3Frame.up_tt_supercore` :258 | same | `UT3FrameSupercores.up_tt_supercore` tv:52 |  |
| `UT3Frame.left_tt_supercore` :259 | same | `UT3FrameSupercores.left_tt_supercore` tv:53 |  |
| `UT3Frame.right_tt_supercore` :260 | same | `UT3FrameSupercores.right_tt_supercore` tv:54 |  |
| `UT3Frame.shape` :261 | same | `UT3FrameSupercores.shape` tv:55 |  |
| `UT3Frame.masks` :262 | not applicable | - |  |
| `UT3Frame.data` :265 | not applicable | - |  |
| `UT3Frame.d` :288 | same | `UT3FrameSupercores.d` tv:80 |  |
| `UT3Frame.N` :292 | same | `UT3FrameSupercores.N` tv:85 |  |
| `UT3Frame.nD` :296 | same | `UT3FrameSupercores.nD` tv:90 |  |
| `UT3Frame.nU` :300 | same | `UT3FrameSupercores.nU` tv:95 |  |
| `UT3Frame.rL` :304 | same | `UT3FrameSupercores.rL` tv:100 |  |
| `UT3Frame.rR` :308 | same | `UT3FrameSupercores.rR` tv:105 |  |
| `UT3Frame.stack_shape` :312 | same | `UT3FrameSupercores.stack_shape` tv:110 |  |
| `UT3Frame.uniform_structure` :317 | missing, one line | - | `(f.d, f.N, f.nD, f.nU, f.rL, f.rR, f.stack_shape)`; `UT3Supercores` does have it |
| `UT3Frame.coordinate_shapes` :323 | missing, one line | - | `(f.d, f.nU, f.N), (f.d, f.rL, f.nD, f.rR)`; the backend's `ufv_coordinate_shapes(f.supercores)` includes the stack |
| `UT3Frame.down_ranks` :331 | same | - | `masks.down_ranks` |
| `UT3Frame.up_ranks` :335 | same | - | `masks.up_ranks` |
| `UT3Frame.left_ranks` :339 | same | - | `masks.left_ranks` |
| `UT3Frame.right_ranks` :343 | same | - | `masks.right_ranks` |
| `UT3Frame.structure` :347 | missing, one line | - | the shape, the four ranks of the masks, the stack |
| `UT3Frame.size` :362 | missing, one line | - | `math.prod(f.shape)` |
| `UT3Frame.data_size` :367 | missing, one line | - | `sum(a.size for a in f.supercores)`. It counted the padding, where a T3's does not |
| `UT3Frame.apply_masks` :371 | same | `frame_apply_masks` tv:671 |  |
| `UT3Frame.orthogonality_residual` :381 | different | `frame_orthogonality_residual` tv:680 | computed at each call; the old one was kept on the frame (`cached_property`), so repeated safe-mode checks paid once |
| `UT3Frame.is_orthogonal` :387 | same | `frame_is_orthogonal` tv:689 |  |
| `UT3Frame.minimal_ranks` :397 | same | `frame_minimal_ranks` tv:735 |  |
| `UT3Frame.has_minimal_ranks` :410 | same | `frame_has_minimal_ranks` tv:749 |  |
| `UT3Frame.has_numerically_minimal_ranks` :421 | missing, one line | - | `ut3.frame_is_orthogonal(f, m) & ut3.frame_has_minimal_ranks(f, m)` |
| `UT3Frame.tangent_space_dimension` :435 | same | `tangent_space_dimension` tv:760 |  |
| `UT3Frame.allclose` :445 | different | `frame_allclose` tv:699 | one set of masks for both, so frames of other masks are not refused; the example and the remark on `atol=None` are gone (`atol` is a float, default 0) |
| `UT3Frame.from_t3frame` :476 | same | `from_t3frame` tv:441 |  |
| `UT3Frame.to_t3frame` :492 | same | `to_t3frame` tv:458 |  |
| `UT3Frame.reverse` :502 | same | `UT3FrameSupercores.reverse` tv:128 |  |
| `UT3Frame.squash_tails` :521 | same | `frame_squash_tails` tv:772 |  |
| `UT3Frame.segment` :545 | same | `UT3FrameSupercores.segment` tv:140 |  |
| `UT3Frame.concatenate` :571 | different | `UT3FrameSupercores.concatenate` tv:156 | the seam is checked by the masks only; a piece of another class gives `AttributeError` where the old one names the class and the conversion [run] |
| `UT3Frame.random_orthogonal` :597 | same | `random_orthogonal_frame` tv:609 | its example is gone |
| `UT3Frame.random_orthogonal_like` :619 | missing, one line | - | `ut3.random_orthogonal_frame(f.shape, m.down_ranks, np.concatenate([m.left_ranks[:-1], m.right_ranks[-1:]]), f.stack_shape, use_jax=f.contains_jax)` [run]. The rule for the TT ranks is the private `_tensor_tt_ranks`, tv:730 |
| `UT3Frame.save` :642 | missing, real | - | no file format for a frame; deliberate for now (unit README, "Not there yet"). The backend `ufv_save` / `ufv_load` do it [run] |
| `UT3Frame.load` :647 | missing, real | - | as `save` |
| `UT3Frame.supercores` :655 | same | `UT3FrameSupercores.supercores` tv:70 |  |
| `UT3Frame.contains_jax` :666 | same | `UT3FrameSupercores.contains_jax` tv:115 |  |
| `UT3Frame.to_jax` :670 | same | `UT3FrameSupercores.to_jax` tv:118 |  |
| `UT3Frame.to_numpy` :674 | same | `UT3FrameSupercores.to_numpy` tv:121 |  |
| `UT3Frame.copy` :678 | same | `UT3FrameSupercores.copy` tv:124 |  |
| `UT3Frame.__repr__` :682 | same | `UT3FrameSupercores.__repr__` tv:65 |  |
| `UT3Frame.validate` :687 | different | `UT3FrameSupercores.validate` tv:57 | the arrays only |
| `UT3Frame.__post_init__` :694 | same | `UT3FrameSupercores.__post_init__` tv:61 | now also makes `shape` Python ints |
| `UT3Frame.unstack` :697 | same | `UT3FrameSupercores.unstack` tv:164 |  |
| `UT3Frame.stack` :704 | different | `UT3FrameSupercores.stack` tv:169 | refuses different widths by name (the old one only different shapes); another class gives `AttributeError` [run] |
| `UT3Frame.probe_transpose` :721 | different | `tangent_probe_transpose` ts:232 | **not masked**: finding 4. The worked example is gone |
| `UT3Frame.apply_transpose` :799 | different | `tangent_apply_transpose` ts:179 | not masked: finding 4 |
| `UT3Frame.entries_transpose` :847 | different | `tangent_entries_transpose` ts:143 | not masked: finding 4 |
| `UT3BasePoint` :984 | different | `UT3BasePointSupercores` tv:342 | the docstring lost the network diagram and the layout of `Vc`, `Hc` |
| `UT3BasePoint.frame` :1029 | same | `UT3BasePointSupercores.frame` tv:347 |  |
| `UT3BasePoint.centers` :1030 | same | `UT3BasePointSupercores.centers` tv:348 |  |
| `UT3BasePoint.__post_init__` :1035 | same | `_AtFrame.__post_init__` tv:196 |  |
| `UT3BasePoint.validate` :1040 | same | `UT3BasePointSupercores.validate` tv:355 |  |
| `UT3BasePoint.tucker_centers` :1045 | missing, one line | - | `p.centers[0]` |
| `UT3BasePoint.tt_centers` :1049 | missing, one line | - | `p.centers[1]` |
| `UT3BasePoint.d` :1053 | same | `_AtFrame.d` tv:202 |  |
| `UT3BasePoint.shape` :1057 | same | `_AtFrame.shape` tv:207 |  |
| `UT3BasePoint.stack_shape` :1061 | same | `_AtFrame.stack_shape` tv:212 |  |
| `UT3BasePoint.data` :1065 | not applicable | - |  |
| `UT3BasePoint.to_jax` :1089 | same | `_AtFrame.to_jax` tv:220 |  |
| `UT3BasePoint.to_numpy` :1093 | same | `_AtFrame.to_numpy` tv:223 |  |
| `UT3BasePoint.copy` :1097 | same | `_AtFrame.copy` tv:226 |  |
| `UT3BasePoint.contains_jax` :1102 | same | `_AtFrame.contains_jax` tv:217 |  |
| `UT3BasePoint.size` :1106 | missing, one line | - | `math.prod(p.shape)` |
| `UT3BasePoint.data_size` :1111 | missing, one line | - | a sum of `.size` |
| `UT3BasePoint.__repr__` :1115 | same | `UT3BasePointSupercores.__repr__` tv:359 |  |
| `UT3BasePoint.save` :1120 | missing, real | - | as the frame's |
| `UT3BasePoint.load` :1126 | missing, real | - | as the frame's |
| `UT3BasePoint.to_ut3` :1131 | same | `base_point_to_ut3` tv:625 |  |
| `UT3BasePoint.as_tangent` :1160 | same | `UT3BasePointSupercores.as_tangent` tv:362 |  |
| `UT3BasePoint.consistency_residual` :1182 | different | `base_point_consistency_residual` tv:649 | not cached; example gone |
| `UT3BasePoint.is_consistent` :1204 | same | `base_point_is_consistent` tv:658 |  |
| `UT3BasePoint.unstack` :1212 | same | `_AtFrame.unstack` tv:254 |  |
| `UT3BasePoint.stack` :1217 | same | `_AtFrame.stack` tv:260 |  |
| `UT3BasePoint.reverse` :1225 | same | `_AtFrame.reverse` tv:230 |  |
| `UT3BasePoint.squash_tails` :1246 | same | `base_point_squash_tails` tv:804 |  |
| `UT3BasePoint.segment` :1272 | same | `_AtFrame.segment` tv:234 |  |
| `UT3BasePoint.concatenate` :1299 | same | `_AtFrame.concatenate` tv:244 | a wrong class is refused by name; the way to convert is not |
| `UT3BasePoint.allclose` :1310 | different | `base_point_allclose` tv:714 | as the frame's |
| `UT3BasePoint.from_t3basepoint` :1330 | same | `from_t3basepoint` tv:480 |  |
| `UT3BasePoint.to_t3basepoint` :1344 | same | `to_t3basepoint` tv:496 |  |
| `UT3BasePoint.augmented` :1352 | missing, real | - | finding 1 |
| `UT3BasePoint.at_augmented_frame` :1420 | missing, real | - | finding 1 |
| `_UniformCoordinatesAtFrame.frame` :1531 | same | `UT3TangentSupercores.frame` tv:376 |  |
| `_UniformCoordinatesAtFrame.coordinates` :1532 | same | `UT3TangentSupercores.coordinates` tv:377 |  |
| `_UniformCoordinatesAtFrame.__post_init__` :1539 | same | `_AtFrame.__post_init__` tv:196 |  |
| `_UniformCoordinatesAtFrame.validate` :1544 | same | `UT3TangentSupercores.validate` tv:384 |  |
| `_UniformCoordinatesAtFrame.tucker_coordinates` :1549 | missing, one line | - | `v.coordinates[0]` |
| `_UniformCoordinatesAtFrame.tt_coordinates` :1553 | missing, one line | - | `v.coordinates[1]` |
| `_UniformCoordinatesAtFrame.d` :1557 | same | `_AtFrame.d` tv:202 |  |
| `_UniformCoordinatesAtFrame.shape` :1561 | same | `_AtFrame.shape` tv:207 |  |
| `_UniformCoordinatesAtFrame.frame_stack_shape` :1565 | missing, one line | - | `v.frame.stack_shape` |
| `_UniformCoordinatesAtFrame.tangent_stack_shape` :1570 | same | `_Coordinates.tangent_stack_shape` tv:284 |  |
| `_UniformCoordinatesAtFrame.stack_shape` :1576 | same | `_AtFrame.stack_shape` tv:212 |  |
| `_UniformCoordinatesAtFrame.data` :1581 | not applicable | - |  |
| `_UniformCoordinatesAtFrame.to_jax` :1617 | same | `_AtFrame.to_jax` tv:220 |  |
| `_UniformCoordinatesAtFrame.to_numpy` :1621 | same | `_AtFrame.to_numpy` tv:223 |  |
| `_UniformCoordinatesAtFrame.copy` :1625 | same | `_AtFrame.copy` tv:226 |  |
| `_UniformCoordinatesAtFrame.contains_jax` :1630 | same | `_AtFrame.contains_jax` tv:217 |  |
| `_UniformCoordinatesAtFrame.size` :1634 | missing, one line | - | `math.prod(v.shape)` |
| `_UniformCoordinatesAtFrame.data_size` :1639 | missing, one line | - | a sum of `.size` |
| `_UniformCoordinatesAtFrame.__repr__` :1643 | same | `_Coordinates.__repr__` tv:280 |  |
| `_UniformCoordinatesAtFrame.__add__` :1665 | different | `tangent_add` tv:972, `cotangent_add` tv:1135 | `+` is refused and names the function; deliberate (commit c02327d68) |
| `_UniformCoordinatesAtFrame.__sub__` :1673 | different | `_Coordinates._refuse_sum` tv:322 | refused: `tangent_add(u, -v, masks)` |
| `_UniformCoordinatesAtFrame.__mul__` :1681 | same | `_Coordinates.__mul__` tv:300 |  |
| `_UniformCoordinatesAtFrame.__rmul__` :1691 | same | `_Coordinates.__rmul__` tv:309 |  |
| `_UniformCoordinatesAtFrame.__array_ufunc__` :1692 | same | `_Coordinates.__array_ufunc__` tv:310 |  |
| `_UniformCoordinatesAtFrame.__truediv__` :1694 | different | `_Coordinates.__truediv__` tv:312 | a wrong divisor gets Python's message [run] |
| `_UniformCoordinatesAtFrame.__neg__` :1703 | same | `_Coordinates.__neg__` tv:319 |  |
| `_UniformCoordinatesAtFrame.zeros` :1717 | different | `_Coordinates.zeros` tv:289 | `stack=` for `tangent_stack_shape=`; the dtype of the frame, where the old one gave float64 at a float32 frame [run] |
| `_UniformCoordinatesAtFrame.zeros_like` :1732 | missing, one line | - | `type(v).zeros(v.frame, v.tangent_stack_shape)` |
| `_UniformCoordinatesAtFrame.unit` :1741 | different | `tangent_unit` tv:855 | tangents only. For a covector: `ut3.UT3CotangentSupercores(f, ut3.tangent_unit(f, index, m).coordinates)` [run] |
| `_UniformCoordinatesAtFrame.save` :1751 | missing, real | - | as the frame's |
| `_UniformCoordinatesAtFrame.load` :1757 | missing, real | - | as the frame's |
| `_UniformCoordinatesAtFrame.reverse` :1766 | same | `_AtFrame.reverse` tv:230 |  |
| `_UniformCoordinatesAtFrame.segment` :1787 | same | `_AtFrame.segment` tv:234 |  |
| `_UniformCoordinatesAtFrame.concatenate` :1812 | same | `_AtFrame.concatenate` tv:244 |  |
| `_UniformCoordinatesAtFrame.sum_tangents` :1823 | same | `_Coordinates.sum_tangents` tv:328 |  |
| `_UniformCoordinatesAtFrame.unstack_tangents` :1844 | same | `_Coordinates.unstack_tangents` tv:335 |  |
| `_UniformCoordinatesAtFrame.unstack_frame` :1849 | same | `_AtFrame.unstack` tv:254 | name: `unstack` |
| `_UniformCoordinatesAtFrame.stack_tangents` :1855 | same | `stack_tangents` tv:996 | a function of the tree and the masks |
| `_UniformCoordinatesAtFrame.stack_frame` :1870 | same | `_AtFrame.stack` tv:260 | name: `stack` |
| `UT3Tangent` :1910 | different | `UT3TangentSupercores` tv:371 | the docstring lost the layout, what "the same vector" means, and the example |
| `UT3Tangent.coordinates` :1940 | same | `UT3TangentSupercores.coordinates` tv:377 |  |
| `UT3Tangent.to_ut3` :1948 | same | `tangent_to_ut3` tv:897 | lost: where the size of the coordinates is held (the last core) |
| `UT3Tangent.to_ut3_boundaries` :1976 | same | `tangent_to_ut3_boundaries` tv:930 | example gone |
| `UT3Tangent.to_dense` :2007 | same | `tangent_to_dense` tv:945 |  |
| `UT3Tangent.squash_tails` :2021 | same | `tangent_squash_tails` tv:865 |  |
| `UT3Tangent.gauged` :2047 | same | `gauged` tv:1017 |  |
| `UT3Tangent.gauge_residual` :2078 | same | `gauge_residual` tv:1042 |  |
| `UT3Tangent.is_gauged` :2088 | same | `is_gauged` tv:1051 |  |
| `UT3Tangent.coordinate_dot` :2101 | same | `tangent_coordinate_dot` tv:1071 | example gone |
| `UT3Tangent.coordinate_norm` :2127 | same | `tangent_coordinate_norm` tv:1082 |  |
| `UT3Tangent.normalized` :2133 | same | `normalized` tv:1091 |  |
| `UT3Tangent.allclose` :2157 | same | `tangent_allclose` tv:1101 |  |
| `UT3Tangent.probe` :2190 | same | `tangent_probe` ts:97 |  |
| `UT3Tangent.apply` :2251 | same | `tangent_apply` ts:57 |  |
| `UT3Tangent.entries` :2295 | same | `tangent_entries` ts:23 |  |
| `UT3Tangent.align_augmented` :2333 | missing, real | - | finding 1 |
| `UT3Tangent.to_t3tangent` :2391 | same | `to_t3tangent` tv:521 |  |
| `UT3Tangent.from_t3tangent` :2410 | same | `from_t3tangent` tv:505 | same bits and masks [run] |
| `UT3Cotangent` :2426 | different | `UT3CotangentSupercores` tv:390 | the docstring lost when two coordinate arrays are the same covector, and the example |
| `UT3Cotangent.coordinates` :2454 | same | `UT3CotangentSupercores.coordinates` tv:394 |  |
| `UT3Cotangent.pair` :2461 | same | `tangent_pair` tv:1124 | example gone |
| `UT3Cotangent.coordinate_dot` :2490 | same | `cotangent_coordinate_dot` tv:1146 |  |
| `UT3Cotangent.allclose` :2500 | same | `cotangent_allclose` tv:1157 |  |
| `UT3Cotangent.to_t3cotangent` :2522 | same | `to_t3cotangent` tv:546 |  |
| `UT3Cotangent.from_t3cotangent` :2528 | same | `from_t3cotangent` tv:530 |  |
| `ut3_orthogonal_representations` :2542 | same | `orthogonal_representations` tv:558 | same bits and masks [run] |
| `ut3svd_orthogonal_representations` :2571 | same | `t3svd_orthogonal_representations` tv:592 |  |
| `ufv_aligned_augmented_frame` :2695 | missing, real | - | finding 1 |

### corewise_vectors.py

same 20; different 7; missing, one line 9; missing, real 2; not applicable 2

| Old name, line | Verdict | New | Notes |
|---|---|---|---|
| `_UniformCorewiseCoordinates.coordinates` :452 | same | `_CorewiseCoordinates.coordinates` cv:46 |  |
| `_UniformCorewiseCoordinates.shape` :456 | same | `_CorewiseCoordinates.shape` cv:50 |  |
| `_UniformCorewiseCoordinates.masks` :457 | not applicable | - |  |
| `_UniformCorewiseCoordinates.__post_init__` :459 | same | `_CorewiseCoordinates.__post_init__` cv:56 |  |
| `_UniformCorewiseCoordinates.validate` :465 | same | `_CorewiseCoordinates.validate` cv:52 |  |
| `_UniformCorewiseCoordinates.tucker_coordinates` :472 | missing, one line | - | `v.coordinates[0]` |
| `_UniformCorewiseCoordinates.tt_coordinates` :476 | missing, one line | - | `v.coordinates[1]` |
| `_UniformCorewiseCoordinates.data` :480 | not applicable | - |  |
| `_UniformCorewiseCoordinates.d` :495 | same | `_CorewiseCoordinates.d` cv:67 |  |
| `_UniformCorewiseCoordinates.stack_shape` :499 | same | `_CorewiseCoordinates.stack_shape` cv:72 |  |
| `_UniformCorewiseCoordinates.contains_jax` :504 | same | `_CorewiseCoordinates.contains_jax` cv:77 |  |
| `_UniformCorewiseCoordinates.data_size` :508 | missing, one line | - | a sum of `.size` |
| `_UniformCorewiseCoordinates.__repr__` :529 | same | `_CorewiseCoordinates.__repr__` cv:62 |  |
| `_UniformCorewiseCoordinates.to_jax` :537 | same | `_CorewiseCoordinates.to_jax` cv:83 |  |
| `_UniformCorewiseCoordinates.to_numpy` :541 | same | `_CorewiseCoordinates.to_numpy` cv:86 |  |
| `_UniformCorewiseCoordinates.copy` :545 | same | `_CorewiseCoordinates.copy` cv:89 |  |
| `_UniformCorewiseCoordinates.__add__` :575 | different | `_CorewiseCoordinates.__add__` cv:111 | other masks are not detected: finding 5 |
| `_UniformCorewiseCoordinates.__sub__` :590 | different | `_CorewiseCoordinates.__sub__` cv:114 | as `__add__` |
| `_UniformCorewiseCoordinates.__mul__` :605 | different | `_CorewiseCoordinates.__mul__` cv:117 | same values; the refusal of a tensor lost its explanation ("Refusals") |
| `_UniformCorewiseCoordinates.__rmul__` :617 | same | `_CorewiseCoordinates.__rmul__` cv:125 |  |
| `_UniformCorewiseCoordinates.__array_ufunc__` :618 | same | `_CorewiseCoordinates.__array_ufunc__` cv:126 |  |
| `_UniformCorewiseCoordinates.__truediv__` :620 | different | `_CorewiseCoordinates.__truediv__` cv:128 | no message of its own |
| `_UniformCorewiseCoordinates.__neg__` :629 | same | `_CorewiseCoordinates.__neg__` cv:134 |  |
| `_UniformCorewiseCoordinates.allclose` :636 | missing, one line | - | for vectors: `d, a, b = (ut3.coordinate_norm(w, m) for w in (u - v, u, v)); d <= rtol * np.maximum(a, b)`. For covectors `coordinate_norm` refuses the class, so they must be re-wrapped first |
| `_UniformCorewiseCoordinates.zeros` :660 | different | `_CorewiseCoordinates.zeros` cv:93 | `stack=`; the dtype of `x`, where the old one gave float64 [run] |
| `_UniformCorewiseCoordinates.save` :671 | missing, real | - | `ut3.save(file, ut3.UT3Supercores(*v.coordinates, v.shape), masks)` works for `K = ()` but the file is then tagged as a T3 |
| `_UniformCorewiseCoordinates.load` :679 | missing, real | - | as `save`; the refusal of a file of another class goes with it |
| `_UniformCorewiseCoordinates.unstack` :688 | missing, one line | - | through `ut3.UT3Supercores(*v.coordinates, v.shape).unstack()`, re-wrapping each leaf [run] |
| `_UniformCorewiseCoordinates.stack` :696 | missing, one line | - | through `UT3Supercores.stack` alike; tangents at a frame do have both |
| `UT3CorewiseTangent` :733 | different | `UT3CorewiseTangentSupercores` cv:139 | layout table and example gone |
| `UT3CorewiseTangent.coordinates` :759 | same | `UT3CorewiseTangentSupercores.coordinates` cv:142 |  |
| `UT3CorewiseTangent.coordinate_dot` :764 | same | `coordinate_dot` cv:174 | the example that shows that padding does not count is gone |
| `UT3CorewiseTangent.to_t3corewisetangent` :798 | missing, one line | - | `T3CorewiseTangent(ut3.to_t3(ut3.UT3Supercores(*w.coordinates, w.shape), masks).data)`; with a stack `K` the masks must first be repeated over it, `ut3.UT3Masks.stack((masks,) * k)` [run] |
| `UT3CorewiseTangent.from_t3corewisetangent` :804 | same | `from_t3corewisetangent` cv:225 | argument order `(v, x, masks)`; example gone |
| `UT3CorewiseTangent.coordinate_norm` :832 | same | `coordinate_norm` cv:191 |  |
| `UT3CorewiseCotangent` :839 | different | `UT3CorewiseCotangentSupercores` cv:149 | example gone |
| `UT3CorewiseCotangent.coordinates` :860 | same | `UT3CorewiseCotangentSupercores.coordinates` cv:152 |  |
| `UT3CorewiseCotangent.pair` :865 | same | `pair` cv:208 |  |
| `UT3CorewiseCotangent.to_t3corewisecotangent` :881 | missing, one line | - | as `to_t3corewisetangent` |
| `UT3CorewiseCotangent.from_t3corewisecotangent` :887 | missing, one line | - | through `from_t3corewisetangent`, wrapping the ragged covector as a vector and the result back [run] |

### manifold.py

same 27; different 13; missing, one line 2

| Old name, line | Verdict | New | Notes |
|---|---|---|---|
| `manifold_dim` :50 | missing, one line | - | not a uniform function; it takes three sequences and stays with the ragged module: `t3m.manifold_dim((x.shape, m.tucker_ranks, m.tt_ranks))` |
| `ManifoldGeometry` :311 | different | `UT3ManifoldGeometry` mf:61 | one layer; the table of the three projections and the paragraph on the metric with boundary legs are gone; the example is a gradient step |
| `ManifoldGeometry.base_point` :374 | same | `UT3ManifoldGeometry.base_point` mf:88 |  |
| `ManifoldGeometry.riesz` :394 | same | `UT3ManifoldGeometry.riesz` mf:100 | of the argument, its example is gone |
| `ManifoldGeometry.inner` :437 | same | `UT3ManifoldGeometry.inner` mf:110 | says that `tangent_coordinate_dot` is cheaper on gauged vectors; that the tensors are those with their legs is gone |
| `ManifoldGeometry.norm` :479 | same | `UT3ManifoldGeometry.norm` mf:123 |  |
| `ManifoldGeometry.retract` :525 | same | `UT3ManifoldGeometry.retract` mf:133 | same bits [run]. Lost: on a frame above minimal rank it is of first order, the result may have redundant ranks, and `t3svd` removes them |
| `ManifoldGeometry.project_ambient` :588 | different | `UT3ManifoldGeometry.project_ambient` mf:159 | the default boundary word is `'open'` (it was `'ones'` with the same meaning) and `'ones'` is refused [run]; no `method=`, no dense `z` (the old one refused both on this layer); a vector as boundary gets a shape message without the way out (`squash_tails`) [run] |
| `ManifoldGeometry.transport` :669 | same | `UT3ManifoldGeometry.transport` mf:189 | lost: close other legs first with `squash_tails` |
| `ManifoldGeometry.randn` :742 | different | `UT3ManifoldGeometry.randn` mf:220 | `stack=` for `tangent_stack_shape=`; **no `zero_padding=`**, and with `entrywise=True` the padding holds the raw draw where the old default was zero [run] |
| `SharedManifoldGeometry` :791 | different | `UT3SharedManifoldGeometry` mf:269 | says to read the ragged class for what a tied vector is |
| `SharedManifoldGeometry.sharing` :819 | same | `UT3SharedManifoldGeometry.sharing` mf:286 |  |
| `SharedManifoldGeometry.__post_init__` :821 | same | `_Sharing.__post_init__` mf:238 |  |
| `SharedManifoldGeometry.__eq__` :834 | same | `_Sharing.__eq__` mf:252 |  |
| `SharedManifoldGeometry.__hash__` :837 | same | `_Sharing.__hash__` mf:255 |  |
| `SharedManifoldGeometry.__repr__` :840 | same | `UT3SharedManifoldGeometry.__repr__` mf:288 |  |
| `SharedManifoldGeometry.groups` :843 | missing, one line | - | `t3toolbox.backend.algebra.sharing.validate_sharing(geom.sharing, shape)`; the new `_groups` is private and asks for the mask |
| `SharedManifoldGeometry.base_point` :891 | same | `UT3SharedManifoldGeometry.base_point` mf:291 | the same refusal of a group whose masks differ [run] |
| `SharedManifoldGeometry.shared_frame_data` :914 | same | `UT3SharedManifoldGeometry.shared_frame_data` mf:318 |  |
| `SharedManifoldGeometry.riesz` :934 | same | `UT3SharedManifoldGeometry.riesz` mf:328 |  |
| `SharedManifoldGeometry.inner` :962 | same | `UT3SharedManifoldGeometry.inner` mf:341 |  |
| `SharedManifoldGeometry.norm` :979 | same | `UT3SharedManifoldGeometry.norm` mf:350 |  |
| `SharedManifoldGeometry.retract` :1034 | same | `UT3SharedManifoldGeometry.retract` mf:358 |  |
| `SharedManifoldGeometry.project_ambient` :1090 | different | `UT3SharedManifoldGeometry.project_ambient` mf:393 | the default and `method=` as on the manifold; `shared_data` is last |
| `SharedManifoldGeometry.transport` :1140 | same | `UT3SharedManifoldGeometry.transport` mf:422 |  |
| `SharedManifoldGeometry.randn` :1196 | different | `UT3SharedManifoldGeometry.randn` mf:455 | `stack=`; no `zero_padding=` (the result is projected, so zero in the padding either way) |
| `SharedManifoldGeometry.project_tied` :1235 | same | `UT3SharedManifoldGeometry.project_tied` mf:469 | example gone |
| `CorewiseGeometry` :1282 | different | `UT3CorewiseGeometry` mf:495 | lost: why a Gauss-Newton Hessian is singular here and Newton needs a regularizer |
| `CorewiseGeometry.sharing` :1323 | same | `UT3CorewiseGeometry.sharing` mf:511 |  |
| `CorewiseGeometry.__post_init__` :1325 | same | `_Sharing.__post_init__` mf:238 |  |
| `CorewiseGeometry.__eq__` :1342 | same | `_Sharing.__eq__` mf:252 |  |
| `CorewiseGeometry.__hash__` :1345 | same | `_Sharing.__hash__` mf:255 |  |
| `CorewiseGeometry.__repr__` :1348 | same | `UT3CorewiseGeometry.__repr__` mf:513 |  |
| `CorewiseGeometry.base_point` :1373 | same | `UT3CorewiseGeometry.base_point` mf:516 | returns the pair |
| `CorewiseGeometry.riesz` :1395 | same | `UT3CorewiseGeometry.riesz` mf:528 |  |
| `CorewiseGeometry.inner` :1437 | different | `UT3CorewiseGeometry.inner` mf:552 | shared: **no check that the groups fit the vector**. With `sharing=(0, 0, 1)` on mode sizes (4, 5, 6) the old one raises `ValueError`, the new one returns a number [run] |
| `CorewiseGeometry.norm` :1467 | different | `UT3CorewiseGeometry.norm` mf:568 | as `inner` [run] |
| `CorewiseGeometry.retract` :1493 | different | `UT3CorewiseGeometry.retract` mf:583 | a direction made at a point of other ranks is not detected: finding 5 |
| `CorewiseGeometry.randn` :1568 | different | `UT3CorewiseGeometry.randn` mf:617 | `stack=`; **no `zero_padding=`**: the padding holds the raw draw where the old default was zero [run] |
| `MANIFOLD` :1617 | different | `MANIFOLD` mf:630 | not a jax pytree: finding 3. Prints as `ut3.MANIFOLD` |
| `COREWISE` :1618 | different | `COREWISE` mf:631 | as `MANIFOLD` |
| `shared` :1621 | same | `shared` mf:634 | an old geometry is refused by name [run]; its example is gone |
### Private helpers of the old files that carry logic

| Helper | In the new code |
|---|---|
| `_squashed` :158, `_unstacked_over_frames` :167, `_packed_frame` :1482, `_ragged_coordinates` :1499, `_flatten_leaves` :1515, `_supercores_allclose` :197, `_noise` :959 | in the new files or in the backend |
| `_manifold_ranks` :2626, `_old_base_point` :2642, `_projection_on_data` :2688, `_X_OLD_NOTES` | no equivalent; go with the augmented frames |
| `_with_padding` :969 | gone with `zero_padding=` |
| `_require_at_point`, `corewise_vectors.py` :905 | the uniform half has no equivalent; `match_types` checks shapes and stacks, masks cannot be |
| `_layer`, `_layer_of`, `_CONVERSIONS`, `manifold.py` :115-151 | not applicable to a one-layer geometry; the conversion hints go with it |
| `_require_tied_vector`, `manifold.py` :1008 | inline in the new shared `retract` |
| `_full_masks`, `_coordinate_masks`, `corewise_vectors.py` :513, :520 (cached) | `_masks_over_the_stack` cv:158, computed at each call |

## Part 2: the tests

The new code is tested by `tests/test_ut3.py` (57 test methods) and `tests/test_ut3_manifold.py` (17): dense ground truth written as loops over the slots in use, junk of size 1e3 everywhere else, masks with gaps, ranks that vary over the stack, stacks `(), (2,), (2, 3)` and `K`. That is stronger input than most old tests use, so agreement with dense is well covered. `_properties.py` also reads the new objects, and one test of `test_properties.py` (:446) uses them.

This part is from test names, docstrings, counts of names in each file, and reading `test_ut3*.py` in full. The bodies of the old tests were not all read; "share" is an estimate from how often each file names old classes as against backend functions.

### What no test of the new code checks

| # | Property | Where it is checked for the old classes |
|---|---|---|
| 1 | Rebuilt but equal masks do not recompile | `test_dispatch.TestDispatch.test_mask_rebuild_does_not_recompile` (I checked the new `norm` by hand: one trace) |
| 2 | `jax.grad` through `norm` and `inner` is finite on padded trains | `test_uniform_weighted.TestUniformNormGradients`; the backend half in `test_uniform_chain_functions.TestNormAndInnerOfAMaskedChain` |
| 3 | Every new function under `jit`. Covered: `norm`, `to_dense`, `t3svd`, `reverse`, one transpose with `pair`, `tangent_to_dense`, `orthogonal_representations`, one Gauss-Newton product per geometry. Not: `retract`, `project_ambient`, `transport`, `entries`, `probe`, Hessians, `stack`, boundary arguments that are traced | `test_dispatch` (`jit_uniform`, `jit_uniform_geometry`, `jit_uniform_probing`, `jit_uniform_derivatives`, `jit_uniform_boundary_arguments`, `jit_stack_and_stack_tangents`), `test_uniform_manifold` `jit_*` |
| 4 | A geometry as an argument of `jit` (fails now, finding 3) | `test_dispatch.test_jit_geometry_as_arg` |
| 5 | A tensor of rank 0, and one mode (`d = 1`), through frames, tangents, retraction (they work [run]) | `test_uniform_manifold.TestDoubledRankToDense.test_the_zero_tensor`, `.test_one_mode`; `test_genuine_end_cores._Closed.test_the_zero_tensor_has_unit_end_cores`, `.test_a_stack_mixing_a_zero_and_a_nonzero_point`; `test_uniform_tucker_tensor_train.TestUniformGarbageAndDegenerate.test_d1_degenerates_to_vector`; `test_anchor_tangent_geometry.TestOnceWrongAnswers` |
| 6 | Numerically rank-deficient points: the frame stays orthonormal and loses no direction | `test_uniform_tangent_vectors.TestPadSafeFrame` |
| 7 | Norms whose square is not representable | `test_uniform_tucker_tensor_train.test_t3svd_at_any_norm`, `test_genuine_end_cores.test_norms_whose_square_is_not_representable` (work [run]) |
| 8 | `sharing=` in `minimal_ranks`, `has_minimal_ranks`, `oversampled_ranks`, `rank_adjustment_sweep`, `frame_minimal_ranks`, `tangent_space_dimension` (the T3 ones agree with the old [run]); grouped `t3svd` beyond one unstacked lossless case | `test_sharing.TestUniformShared`, `.TestTiedArithmeticAndCounts` |
| 9 | Rank caps per stack element in `t3svd`; constructors with ranks per stack element, one number, or bad ranks; `use_jax=` | `test_uniform_tucker_tensor_train.test_t3svd_per_stack_max_ranks`, `.test_randn_per_stack_element_ranks`, `.test_randn_scalar_rank_spec`, `.test_constructor_bad_rank_spec_raises`; `test_dispatch.test_jax_out_uniform_ctors` |
| 10 | Exact output masks against the ragged ranks, for `t3svd`, sweeps, orthogonalizations, the T3 of a tangent, `retract` (new: ranks are bounded or read in a few cases) | `test_uniform_tucker_tensor_train.TestExactOutputMasks`, `test_uniform_manifold.TestExactMasks` |
| 11 | `inner` with a matrix between the legs, with `'open'` at two widths, slots that differ at a closed leg; `norm` with an open leg; `allclose` with boundary arguments. New: `inner('open')` refused for other slots, nothing on its value | `test_uniform_legs.TestWhereTwoLegsMeet`, `test_uniform_direct_sum.TestAllclose`, `test_boundary_arguments_ut3.TestInnerAndNorm` |
| 12 | `use_orthogonalization=False` | `test_uniform_tucker_tensor_train` `test_inner`, `test_norm` |
| 13 | Sampling with a closing vector per sample or per stack element, a `BoundaryMessage`, an open leg in a Hessian, an open right leg in `entries`/`apply`; jets in the Hessians and the corewise transposes; `compiled=`; jets of different sizes by mode | `test_sampling_boundary`, `test_sampling_messages`, `test_uniform_legs.test_messages`, `.test_transposes`, `test_dispatch.test_the_sampling_methods_take_compiled`, `test_packed_frontend.TestEveryUniformMethod`, `test_uniform_probing.TestUT3CorewiseTransposeDerivatives` |
| 14 | The transformation laws of the sampling types (inputs, jets, covectors) on the frontend | `test_transposes_typed`, `test_sampling_typed`, `test_laws_from_comments` |
| 15 | `unscale_modes` and `oversampled_ranks` are not called by any new test (agree with the old [run]) | `test_data_preparation.TestRescaleCoordinates`, `test_aligned_augmented_frame_frontend.test_oversampled_ranks` |
| 16 | A core-space vector at a point of other masks is refused (gone, finding 5); the groups fit the vector in every shared corewise member (gone in two, finding 7) | `test_corewise_vectors.test_a_vector_of_other_masks_is_refused`, `.TestGroupsWithUnequalTuckerRanks` |
| 17 | The covector of a transpose is zero outside the slots in use (gone, finding 4) | `test_uniform_probing.TestTransposesOnTheRealSlots`, `.test_transpose_exact_masks` |
| 18 | `==` raises for two different objects of each class, `hash` raises | `test_equality_semantics.TestExplicitEqOperator` (its list of classes has no new class) |
| 19 | Default tolerances follow the precision (float32) | `test_equality_semantics.test_the_default_rtol_follows_the_precision`, `test_scale_by_stack_of_numbers` partly |
| 20 | The gauge residual does not depend on scale; near-cancelling differences; ungauged operands of `inner` against ragged | `test_uniform_manifold.TestUniformGaugeResidualIsRelative`, `.TestUniformNoGaugePrecondition` |
| 21 | An `x` and a `z`, or a tangent and a new frame, padded to different mode widths `N` | `test_uniform_manifold.test_frames_and_tensors_padded_to_different_mode_widths`, `test_two_paddings` |
| 22 | A right leg wider than the padding of the left cores, through `retract` (works [run]) | `test_uniform_tangent_vectors.TestRetractAtWideLegs` |
| 23 | Members of the shared manifold against the ragged ones; the spectrum `svd_s`; the tied dimension (new: orthogonality and adjointness in dense, no comparison) | `test_sharing.TestUniformSharedTangent`, `.TestUniformSharedTangentStacked`, `.TestSharedManifoldDimGroundTruth` |
| 24 | Saving and loading frames, points, tangents, covectors; a file of another class is refused | `test_uniform_tangent_vectors.TestSaveLoad`, `test_uniform_base_point_cotangent.TestSaveLoadRefusesAnotherClass` |
| 25 | Padded widths never depend on ranks (new: that they settle in a loop) | `test_uniform_widths.TestWidths` |
| 26 | A chain cut in two: every operation on the pieces, joined, is the operation on the whole (new: three such tests) | `test_uniform_legs.TestCutting`, `test_boundary_rule_frames.TestUniformCutJoin` |

Two source-scanning tests read all modules and so reach the new files too: `test_comment_checks`, `test_import_graph` (which name the package). `test_dispatch`, `docs` and how-do-I examples do not.

### File by file

Counts: tests / names of old uniform frontend classes, `PackedVectors` and masks / backend names `ut3_*`, `utv_*`, `ufv_*`. "Port" means the property is worth having on the new classes.

| File | Counts | What it tests | Through the old classes | Suggestion |
|---|---|---|---|---|
| `test_uniform_tucker_tensor_train.py` | 66/93/27 | the bundled T3 against ragged and dense | nearly all | mostly covered. Port: 5, 7, 9, 10, 12. Drop: `data`, `structure`, the holder's validation |
| `test_uniform_tangent_vectors.py` | 89/169/77 | frame, point, tangent: layout, conversions, stacks, files, checkers, deficient points | about 3/4 | half covered. Port: 6, 22, 24, the mixed-stack checkers. Drop: `data_layout`, names of stores, cached residual |
| `test_uniform_manifold.py` | 108/183/122 | vector space, exact masks, gauge, projections, geometries against ragged | about 2/3 | mostly covered. Port: 3, 5, 10, 20, 21. `zero_padding` drops |
| `test_uniform_base_point_cotangent.py` | 29/68/6 | point, covector, one geometry for both layers, guards | nearly all | mostly covered. Port: 23, 24. `TestOneLayerPerCall` drops with the two-layer geometry |
| `test_corewise_vectors.py` | 29/45/10 | core space, both layers | half (the rest ragged) | ragged half stays. Port: 16 as far as it can hold, between the layers (3c) |
| `test_uniform_probing.py` | 35/77/21 | sampling of tangents and corewise, with jets, junk, exact masks | nearly all | plain cases covered. Port: jets in transposes (13); 17 is a changed promise |
| `test_uniform_legs.py` | 45/41/44 | legs of any width and slots, chains cut in two | half | port 11, 13, 26: the richest file on legs. Its fits (`TestAFitLeavesTheSlotOfALeg`) wait for fitting |
| `test_boundary_arguments_ut3.py` | 26/8/19 | boundary arguments against `einsum` | most, through methods | port 11; the rest covered |
| `test_boundary_rule_frames.py` | 21/20/4 | the metric counts legs in; squash; cut and join; both layers | uniform half | port the uniform half (its cases run over a layer object) |
| `test_genuine_end_cores.py` | 24/19/10 | every core orthonormal, end cores included; zero, deficient, huge | uniform half | port 5, 7; the rest partly covered |
| `test_anchor_tangent_geometry.py` | 17/11/5 | definitions against dense, both layers | uniform half | covered but for `d = 1` and the lift (backend) |
| `test_frame_edge_cases.py` | 15/12/12 | once-wrong inputs: open legs, stacks, axis outside `K`, higher ranks | most | port the stack and index cases; the padded points wait for finding 1 |
| `test_uniform_direct_sum.py` | 11/6/3 | sums and `allclose` | most | port `allclose` with legs (11) |
| `test_uniform_widths.py` | 15/3/48 | widths come from widths | little; mostly backend | stays; port 25 for the frontend |
| `test_uniform_chain_functions.py` | 54/16/161 | backend functions of the chain against dense | little | stays; protects the new code. `TestTheMethodsMask` covered by junk in the new tests |
| `test_packed_frontend.py` | 38/158/8 | `PackedVectors`, all its uses, refusals, batches | `PackedVectors` is shared; methods and fits old | class tests stay. `TestEveryUniformMethod`, `TestTheRefusals`: port to the new functions. Batches wait for fitting |
| `test_frontend_sampling.py` | 12/25/4 | each method is its backend function; refusals | half | port the uniform rows |
| `test_transposes_typed.py`, `test_sampling_typed.py`, `test_laws_from_comments.py` | 32 together | transformation laws | the uniform rows | port (14): replacing rows of tables |
| `test_sampling_boundary.py`, `test_sampling_messages.py`, `test_sampling_functions.py`, `test_sampling_uniform.py` | 70 together | the engine with legs and messages, backend functions | little | stay; add 13 to the new tests |
| `test_sharing.py` | 84/47/64 | sharing, both layers | about 1/4 uniform frontend | port 8, 23; optimizer runs wait for fitting |
| `test_equality_semantics.py` | 16/28/6 | named equality; `==` refused; padding not read | most | port 18, 19 (a list of classes) |
| `test_scale_by_stack_of_numbers.py` | 6/5/9 | one number per stack element | a third | covered but for `jit` |
| `test_two_paddings.py` | 4/3/1 | two objects at two widths | all | port 21 |
| `test_dispatch.py` | 154/129/197 | jax dispatch and compile counts | the uniform tests, about a quarter | port 1, 3, 4; most of the rest is backend, engine, fits |
| `test_properties.py`, `test_properties_of_returns.py`, `test_properties_of_uniform_returns.py`, `test_properties_of_frames_and_tangents.py` | 32 together | stated properties hold | half | test mode reads the new signatures when the suite runs under it; the refusals of `TestTheGeometriesRefuse` in unsafe mode: port |
| `test_data_preparation.py` | 29/35/16 | rescaling, block norms | `unscale_modes` only | port two tests (15) |
| `test_point_from_centers.py` | 15/3/35 | the point is read from the centers, junk in end cores | little | stays |
| `test_uniform_weighted.py`, `test_weighted.py` | 63 together | edge weights (experimental) | weights on the old classes | wait for `experimental/weights`; 2 is worth porting now |
| `test_aligned_augmented_frame_frontend.py`, `backend/test_uniform_augmented_frame.py`, `backend/test_augmented_start.py` | 78 together | augmented frames | the first through the methods, the others backend | first: port with finding 1; others stay |
| `test_fitting.py`, `test_optimizers_frontend.py`, `test_least_squares_oracle.py`, `test_oracle_data_space.py`, `test_corewise_value_and_gradient.py`, `test_plan*.py`, `test_optimizer_results.py`, `test_block_sums.py`, `oracle_sweeps/` | - | fits, through old uniform starts and batches | starts and results | wait for fitting |
| `test_jax_absent.py` | 5/6/4 | jax asked for on a machine without it | constructors | port the constructors |
| `test_ragged_sequences.py`, `test_ragged_twins.py`, `test_jets.py`, `test_packing.py`, `test_type_patterns_named.py`, `test_tucker_tensor_train_arguments.py`, `test_engine_data_space.py` | - | the ragged layer, packing, the type language, with some uniform cases | few names | stay; rename their uniform cases when the old classes go |
| `backend/`: `test_edge_cases`, `test_frame_consistency`, `test_uniform_curvature`, `test_uniform_fitting`, `test_geometry`, `test_newton_system`, `test_optimization_point_from_centers`, `test_zero_reference`, `test_*_returns`, `test_retraction_scale` | - | backend functions | use old classes to build inputs and to read results | stay and protect the new code; their builders have to move |
| helpers `_properties.py`, `_corewise.py`, `_fits.py`, `_derivative_data.py`, `_frames_as_data.py`, `_masking_caller.py`, `_junk.py` | - | shared by the above | build old objects | move with the classes |

### Limits of this audit

- The new code was compared by reading in full and by the scripts named above, on small T3s. jit was tried on `norm`, `squash_tails` and the geometries only.
- For Part 2 the suggestions rest on names, docstrings and counts for the old files. Before a file is dropped, its bodies deserve a look for cases its names do not show.
