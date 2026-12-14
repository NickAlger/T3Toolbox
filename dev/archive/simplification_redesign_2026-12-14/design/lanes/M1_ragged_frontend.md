# M1: the ragged frontend under the design

Area: `t3toolbox/frame_variations_format.py` (fvf), `t3toolbox/manifold.py` (man), `t3toolbox/shared_geometry.py` (sg),
`t3toolbox/__init__.py`. Line numbers are of the files as they are on `graded-messages` today (2026-12-09).
`SharedFrameData` is not in these files: it is `backend/algebra/sharing.py:453`.

Members were listed by an `ast` walk (`m1_members.py` beside this report), plus the two module-level helpers the walk
missed inside `if jax_available:` blocks (`sg:416`, `sg:419`). Every row below was read.

"Callers" counts are grep counts (approximate; docstrings included unless said otherwise). `lib` = `t3toolbox/`,
`tests`, `docs+ex` = `docs/*.md`, `docs/howdoi`, `docs/contributor`, `examples`.

---

## 1. Mapping table

### 1.1 `frame_variations_format.py`: module level

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `__all__` fvf:38 | exports | inside | drops `T3Variations`, `T3FrameWeights`, `fv_absorb_weights`, `fv_to_t3`, `check_fw_pair`; adds `T3BasePoint` (and `T3Cotangent` if it lives here, gap G7) | list | – |
| `check_fv_pair` fvf:1177 | structural check: coordinates fit a frame's slots; frame stack is the suffix of the coordinates' stack | leaves (§9: backend helper at the frontend) | its body becomes the private structural check run by `T3Tangent.validate`, `T3Cotangent.validate`, and (with "stack exactly `C`") `T3BasePoint.validate` | compares `frame.coordinate_shapes` against the arrays' trailing shapes; the `len` check stays | man:163; fv_operations, safety docstrings; tests |
| `fv_to_t3` fvf:1267 | one slot term of a frame with coordinates, as a T3 | leaves (§9: backend helper) | backend `fv_conversions.fv_to_t3(index, frame.data, coordinates)` + `t3_broadcast_to_common_stack` | – (backend `fv_conversions.py:96-118` slices `LL[:ii]`, `RR[ii+1:]`: hazard H21) | fvf doctests only (lib 0) |
| `t3_orthogonal_representations` fvf:1350 | the orthogonal representation of `x` | signature | `t3_orthogonal_representations(x: TuckerTensorTrain, already_left_orthogonal: bool = False) -> T3BasePoint` | `squash_tails=` removed (§9); wraps `(frame, centers)` as `T3BasePoint(T3Frame(*frame), centers)` instead of `(T3Frame, T3Variations)`; the docstring's diagrams name right cores by site `(R1, R2, R3)` (fvf:1388), which no longer equals the store index | lib 63 (most backend namesakes); tests/docs many; `examples/fit_hilbert_from_apply_derivatives.py:193` |
| `t3svd_orthogonal_representations` fvf:1591 | the orthogonal representation in the T3-SVD gauge, with the singular values | signature | `t3svd_orthogonal_representations(x, **t3svd_kwargs) -> (T3BasePoint, T3Weights)` | returns two things instead of three; docstring and doctest are written around `T3FrameWeights` (fvf:1621-1623), which leaves | `tucker_tensor_train.py`, `ut3_svd.py` docstrings; tests |
| `_structurally_zero` fvf:1709 | "any Tucker or interior TT rank 0" | same | same | none | fvf:1726; `backend/optimization/geometry.py` has its own copy (geometry.py:256) |
| `_old_frame_data` fvf:1717 | the old point's frame data, after tie check and minimal-rank reduction | inside | `_old_base_point_data(x_old, sharing, who) -> (frame_data, centers or None)` (rename is optional) | returns the old centers too (today `t3_orthogonal_representations(x_old)[0].data` drops them, fvf:1736); the zero tensor gives `(fv_empty_frame(...), None)` and `fv_empty_frame` builds `d−1` left/right cores | fvf:346, fvf:1882; `uniform_frame_variations_format.py` (twin) |
| `fv_aligned_padded_frame` fvf:1739 | the aligned padded frame at larger ranks | signature | `fv_aligned_padded_frame(x_old, tucker_ranks, tt_ranks, hint, project=None, …) -> (T3BasePoint, movements)` | after the backend loop, pairs the frame with `padded_frames._fv_padded_centers(old_centers, frame)` (padded_frames.py:262); a user `project(frame_data, hint)` callback now receives the `d−1` layout | `tucker_tensor_train.py`, geometry.py (backend namesake), docs |
| pytree registration fvf:1685-1703 | `T3Frame`, `T3Variations`, `T3FrameWeights` as zero-aux pytrees | inside | `T3Frame`: children `self.data` (four tuples, lengths `d, d, d−1, d−1`), aux `None`. `T3Variations` registration goes. `T3FrameWeights` moves with its class. `T3BasePoint` registered here if it lives here (§4) | – | jax |

### 1.2 `T3Frame` (fvf:52-796)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| class docstring fvf:55-154 | | inside | | diagrams and text about the carriers (fvf:72-85, 89-108, 118-121) and the doctest with `d` left/right cores (fvf:146-153) all rewritten | – |
| field `down_tucker_cores` fvf:155 | `D[i]`, `i = 0…d−1` | same | `typ.Tuple[NDArray, ...]  # len=d, elm_shape=C+(nD[i], N[i])` | none | – |
| field `up_tt_cores` fvf:156 | `U[i]` | same | `# len=d, elm_shape=C+(rL[i−1], nU[i], rR[i])` | comment only (bond notation, gap G14) | – |
| field `left_tt_cores` fvf:157 | `L` store | inside | `# len=d−1, elm_shape=C+(rL[e−1], nD[e], rL[e])`: left core at site `e` | length `d−1` | – |
| field `right_tt_cores` fvf:158 | `R` store | inside | `# len=d−1, elm_shape=C+(rR[e], nD[e+1], rR[e+1])`: right core at site `e+1` | length `d−1`, index shifted against the sites | – |
| `d` fvf:161 | number of sites | same | | reads `len(D)`, unaffected | many |
| `shape` fvf:165 | `N` | same | | | many |
| `down_ranks` fvf:169 | `nD` | same | | | many |
| `up_ranks` fvf:173 | `nU` | same | | | many |
| `left_ranks` fvf:177 | `rL` over bonds `0…d` | inside | SPEC: `len=d−1`: `tuple(L.shape[-1] for L in left)` | today `(L[0] left leg, …, L[d−1] left leg, L[d−1] right leg)`; see hazard H1 and gap G14 (I recommend keeping length `d+1`) | man:212, man:598, fvf:394, fvf:432, fvf:670, `uniform_manifold.py:185, 417, 542` |
| `right_ranks` fvf:181 | `rR` over bonds `0…d` | inside | SPEC: `len=d−1`: `tuple(R.shape[-3] for R in right)` | as above (H2) | fvf:432; `uniform_manifold.py:543` |
| `stack_shape` fvf:185 | `C` | same | | | many |
| `structure` fvf:190 | `(shape, nD, nU, rL, rR, C)` | inside | same tuple | the `rL`, `rR` entries change length (G14) | man:245, man:1078; uniform twin |
| `variation_shapes` fvf:206 | the slot shapes | renamed | `coordinate_shapes -> (tucker: len=d of (nU[i], N[i]), tt: len=d of (rL[i−1], nD[i], rR[i]))` | `zip(left_ranks[:-1], down_ranks, right_ranks[1:])` becomes `zip((1,)+left_ranks, down_ranks, right_ranks+(1,))` under the SPEC's `d−1` ranks (H3); doctest fvf:226-241 | lib 13 (man:326, 369, 384, 1178, 1403; fvf:1077, 1114, 1242, 1659; `fv_operations`) |
| `data` fvf:250 | `(D, U, L, R)` | same | | | many |
| `to_jax` / `to_numpy` / `copy` fvf:258/262/266 | housekeeping | same | | | |
| `contains_jax` fvf:271 | housekeeping | same | | | |
| `size` fvf:276 | `prod(shape)` | undecided | not in SPEC §3.1's list; nothing says it leaves | keep (a frame has a shape) | |
| `data_size` fvf:281 | stored entries | same | | | |
| `__repr__` fvf:285 | | inside | | prints `left_ranks` (length change) | |
| `orthogonality_residual` fvf:291 | max deviation from orthonormal, per `C` | inside | `-> NDArray  # shape=C` | backend `fv_frame_orthogonality_residual` (fv_operations.py:191) stops exempting `L[d−1]`, `R[0]`: every core of all four stores | `_require_orthogonal_frame` (man:1113) |
| `padded` fvf:301 | hint-free padded frame of `x_old` | moves | `T3BasePoint.padded(x_old, tucker_ranks, tt_ranks, sharing=None, seed=ZERO_FRAME_SEED) -> T3BasePoint` | see §3.2 | lib 13, tests 18, docs+ex 30 |
| `is_orthogonal` fvf:349 | `orthogonality_residual <= atol` | inside | same signature | docstring loses the carrier exemption (fvf:353-358) | man:617, 1113, 1254, 1273; many tests |
| `minimal_ranks` fvf:388 | structural minimal ranks | leaves (§9 one-liner) | `TuckerTensorTrain.get_minimal_ranks(f.shape, f.down_ranks, f.left_ranks)` today; under the SPEC's `d−1` ranks it is `…, (1,)+f.left_ranks+(1,))`, no longer a one-liner (G11, H9) | | man:588 |
| `has_minimal_ranks` fvf:397 | structural minimality of the four rank stores | inside | same | backend `ranks.frame_has_minimal_ranks` gets `d−1` left/right ranks (H10) | man:607 |
| `has_numerically_minimal_ranks` fvf:435 | `is_orthogonal & has_minimal_ranks` | leaves (§9 one-liner) | `f.is_orthogonal(atol) & f.has_minimal_ranks` | | man:612 |
| `validate` fvf:465 | structural consistency | inside | same | lengths `d, d, d−1, d−1`; stack check per store; the rank chain over `d−1` cores; the boundary-rank-1 rule on four legs (`L[0]` left, `R[d−2]` right, `U[0]` left, `U[d−1]` right); the per-site loop re-indexed (H11-H14); `d = 1` has empty `L`, `R` (G15) | `__post_init__`, man:161 |
| `__post_init__` fvf:572 | runs `validate` | same | | | |
| `unstack` fvf:575 | `C` unstack | same | | doctest (fvf:585-590) has `d` left/right cores | |
| `stack` fvf:609 | `C` stack | same | | doctest | |
| `from_t3` fvf:640 | frame of `x` | leaves (§9 retyped) | `t3_orthogonal_representations(x).frame` | | lib 7, tests 47, docs+ex 19 |
| `random_orthogonal` fvf:646 | frame of a random T3 | leaves (§9 one-liner) | `t3_orthogonal_representations(TuckerTensorTrain.randn(shape, n, r, stack_shape=C, use_jax=…)).frame` | | man:1191; tests 20 |
| `random_orthogonal_like` fvf:668 | the same, structure of `frame` | leaves (§9 one-liner) | as above with `frame.shape, frame.down_ranks, …`; passes `frame.left_ranks` as TT ranks today (H16) | | |
| `save` fvf:673 / `load` fvf:678 | `.npz` round trip | inside | same | at `d = 1` the two empty families write no keys and `load_core_families` (common.py:509-521) infers two families: `f[2]` raises (G15) | |
| `reverse` fvf:687 | mode reversal | inside | same | backend `fv_frame_reverse` (fv_operations.py:163): new `L[e]` = old `R[d−2−e]` transposed, new `R[e]` = old `L[d−2−e]` transposed; exact, no carrier | man:346 |
| `allclose` fvf:693 | today: same BASE POINT via `to_t3()` | signature (meaning changes) | `allclose(other: T3Frame, rtol=None, atol=None) -> NDArray  # shape=C` | compares the cores, norm-based per `C` element, not the point (G8). Tests encode the old meaning: `tests/test_frame_variations_format.py:498-506` | tests |
| `corewise_equal` fvf:708 | bitwise | leaves (§9 bitwise) | `allclose`, or `np.array_equal` on `.data` | | man:460 |
| `to_t3` fvf:715 | the point, right-canonical `(D, R)` | leaves (§9: concerns the point) | `T3BasePoint.to_t3()` | | lib 7+ |
| `to_dense` fvf:726 | the same, dense | leaves (§9) | `x.to_t3().to_dense()` | | |
| `orthogonalize` fvf:730 | re-orthogonalize the point | leaves (§9) | `t3_orthogonal_representations(x.to_t3())` | | lib 0 |
| `consistency_residual` fvf:744 | `‖T(D,L) − T(D,R)‖` | leaves (§9) | `T3BasePoint.consistency_residual` (a different quantity, §3.2) | | `fitting.py` (is_consistent), tests 67 |
| `is_consistent` fvf:767 | its bool | leaves (§9) | `T3BasePoint.is_consistent` | | |
| – | `Jᵀ` of probe at this frame | new (moved from `T3Tangent.probe_transpose` man:752) | `probe_transpose(self, ww: Sequence[NDArray], c: Sequence[NDArray], order=(), sum_over_samples=True) -> T3Cotangent` | wraps `(V, H)` as a `T3Cotangent` | §3.4 |
| – | `Jᵀ` of apply | new (from man:927) | `apply_transpose(self, ww, c: NDArray, order=(), sum_over_samples=True) -> T3Cotangent` | | |
| – | `Jᵀ` of entries | new (from man:973) | `entries_transpose(self, index, c: NDArray, sum_over_samples=True) -> T3Cotangent` | | |

### 1.3 `T3Variations` (fvf:802-1174): leaves as a class (§9: coordinates are plain arrays)

Every member, and where it goes.

| today | what it is | fate | under the design | callers |
|---|---|---|---|---|
| the class | `(V, H)` with a split-agnostic `K + C` stack | leaves (§9) | coordinates: the plain tuple `(V, H)` held by `T3Tangent` / `T3Cotangent` | lib 298, tests 149, docs+ex 88 |
| field `tucker_variations` fvf:835 | `V` | moves, renamed | `T3Tangent.tucker_coordinates`, `T3Cotangent.tucker_coordinates` | |
| field `tt_variations` fvf:836 | `H` | moves, renamed | `.tt_coordinates` on both | |
| `d` fvf:839 | | moves | `T3Tangent.d`, `T3Cotangent.d` (read from the frame) | |
| `shape` fvf:843 | `N` read off `V` | moves | `.shape` on both (from the frame) | |
| `stack_shape` fvf:847 | `K + C`, split-agnostic | leaves | `tangent_stack_shape + frame_stack_shape`. Reason: SPEC §3.3 says "no `stack_shape`: ambiguous"; §9 lists no row for it (G10) | |
| `variation_shapes` fvf:858 | the arrays' own trailing shapes | leaves | `frame.coordinate_shapes` is what they must equal; the comparison is inside `validate` | fvf:1243 |
| `data` fvf:883 | `(V, H)` | moves | `T3Tangent.coordinates`, `T3Cotangent.coordinates` (and the second half of `.data`) | |
| `to_jax`/`to_numpy`/`copy`/`contains_jax`/`size`/`data_size`/`__repr__` fvf:889-918 | housekeeping | merges | into the tangent's and cotangent's housekeeping | |
| `validate` fvf:920, `__post_init__` fvf:973 | `V`, `H` lengths and one stack | merges | into `T3Tangent.validate` / `T3Cotangent.validate` | |
| `unstack` fvf:976 / `stack` fvf:1007 | split-agnostic stack | leaves (meaningless once `K` and `C` are told apart at construction) | `unstack_tangents` / `unstack_frame` and their inverses on both classes | |
| `zeros` fvf:1037 | zero arrays of given shapes | merges | `T3Tangent.zeros(frame, K)`, `T3Cotangent.zeros(frame, K)` (backend `fv_variations_zeros`) | man:369 |
| `randn` fvf:1050 | i.i.d. Gaussian arrays (ungauged) | undecided (G9) | SPEC gives no home. Replacement: `T3Tangent.from_vector(frame, rng.standard_normal(n))` | man:1178, man:1403 |
| `unit` fvf:1059 | one entry 1 | merges | `T3Tangent.unit(frame, index)`; nothing for a cotangent (SPEC silent) | man:383 |
| `zeros_like` fvf:1075 | | leaves (§9 `*_like`) | `T3Tangent.zeros(v.frame, v.tangent_stack_shape)` | |
| `allclose` fvf:1079 | coordinate compare | merges | `T3Cotangent.allclose` (coordinates); `T3Tangent.allclose` compares vectors instead (D) | |
| `corewise_equal` fvf:1104 | bitwise | leaves (§9 bitwise) | `np.array_equal` on `.coordinates` | man:461 |
| `randn_like` fvf:1112 | | leaves (§9 `*_like`) | see `randn` | |
| `to_vector` fvf:1116 / `from_vector` fvf:1121 | flatten | merges | on both classes (`t3_to_vector`, `fv_variations_from_vector`) | man:312, man:325 |
| `save` fvf:1133 / `load` fvf:1138 | | merges | into the tangent's / cotangent's | |
| `reverse` fvf:1147 | `V` reversed, `tt_reverse(H)` | merges | into `T3Tangent.reverse`, `T3Cotangent.reverse` | man:346 |
| `sum_stack` fvf:1153 | sum over any stack axes | merges / leaves | the `K` part is `sum_tangents`; summing over `C` adds coordinates in different frames, which the redesign makes meaningless | |
| `__add__`, `__sub__`, `__mul__`, `__rmul__`, `__neg__` fvf:1158-1174 | corewise arithmetic | merges | into the tangent's and cotangent's, with the same-frame check | |

### 1.4 `T3FrameWeights` and the weight functions (fvf): leave (§9 experimental)

All move to the experimental folder under their own item. Listed in §5 with their dependencies.

| today | fate |
|---|---|
| `T3FrameWeights` fvf:1444-1588 and every member: fields 1463-1466, `data` 1469, `allclose` 1472, `corewise_equal` 1494, `d` 1502, `down_ranks`/`up_ranks`/`left_ranks`/`right_ranks` 1506-1519, `stack_shape` 1522, `validate` 1525, `__post_init__` 1538, `is_consistent_with` 1541, `reciprocal` 1546, `sqrt` 1550, `reverse` 1555, `concatenate` 1560, `kronecker` 1564, `unstack` 1568, `stack` 1574, `from_t3weights` 1580 | leaves (§9 experimental). `is_consistent_with` reads `tangent.variations` (fvf:1543), which no longer exists: it must take `tangent.coordinates` when it moves. |
| `check_fw_pair` fvf:1630 | leaves (§9 experimental; also listed as a backend helper). Reads `frame.variation_shapes` (fvf:1659): `coordinate_shapes`. |
| `fv_absorb_weights` fvf:1675 | leaves (§9 experimental). Builds a `T3Variations`. |
| its pytree registration fvf:1699-1703 | moves with the class |

### 1.5 `manifold.py`: module level

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `__all__` man:39 | | inside | adds `T3Cotangent`, `T3CorewiseTangent`, `T3CorewiseCotangent` if they live here (G7) | | |
| `manifold_dim` man:49 | dimension of the (shared) manifold | same | | its doctest uses `frame.variation_shapes` and `MANIFOLD.randn(frame)` (man:85-88) | man:598; tests; docs |
| `_frame_core_shapes` man:1094 | core shapes per store | same | | length-agnostic | man:405 |
| `_require_orthogonal_frame` man:1100 | safe-mode ORTH check | same | | the message names `ManifoldGeometry.frame` / `T3Frame.random_orthogonal` (both leave) | man:1217, 1234, 1301, 1322; sg:243, 326, 355 |
| `_flatten_tangents` man:1476 | flatten a tree of tangents | inside | also used for cotangents | `isinstance` check widens | man:1047, 1075 |
| `_operand_gauge_scale` man:1494 | recorded-scale plumbing | leaves (§9 recorded gauge scale) | – | | man:1509, 1530 |
| `_record_gauge_scale` man:1500 | | leaves (§9) | – | | |
| `_record_sum_gauge_scale` man:1506 | | leaves (§9) | – | | man:429, 438; `uniform_manifold.py:275, 281` |
| `_record_scaled_gauge_scale` man:1515 | | leaves (§9) | – | | man:443; `uniform_manifold.py:296, 301` |
| `_record_stacked_gauge_scale` man:1524 | | leaves (§9) | – | | man:1064; `uniform_manifold.py:833` |
| `MANIFOLD` man:1466 | the singleton | inside | `MANIFOLD = ManifoldGeometry()` with `sharing` defaulting to none | | lib, everywhere |
| `COREWISE` man:1467 | | inside | `COREWISE = CorewiseGeometry()` | | |
| pytree of `T3Tangent` man:1551-1555 | children `(frame, variations)` objects | inside | children `(frame, (V, H))`, aux `None` | §6 | jax |
| pytree of the geometries man:1565-1568 | zero leaves, aux `None` | inside | zero leaves, aux = the sharing partition | §6 | jax |

### 1.6 `T3Tangent` (man:108-1086)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| class docstring man:109-146 | | inside | | its doctest builds `T3Tangent(frame, variations)` from the centers (man:135-136), which is `2d·x` | |
| field `frame` man:147 | | same | `frame: T3Frame` | | |
| field `variations` man:148 | `T3Variations` | renamed / signature | `coordinates: typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]]  # (V: len=d, elm_shape=K+C+(nU[i], N[i]); H: len=d, elm_shape=K+C+(rL[i−1], nD[i], rR[i]))` | the constructor takes a tuple | `.variations` in lib: man 56, `uniform_manifold.py` 48, sg 15, fitting 2; tests 295; docs+ex 146 |
| – | | new | `tucker_coordinates`, `tt_coordinates` properties | | |
| `__post_init__` man:150 | | same | | | |
| `validate` man:153 | frame + variations + pair | inside | `frame.validate()` + the structural pair check (§1.1 `check_fv_pair`) on the raw arrays | | |
| `align_padded` man:165 | one alignment pass | same (SPEC §7) | `align_padded(old_tucker_ranks, old_tt_ranks, tucker_ranks=None, tt_ranks=None, sharing=None, update=…) -> (T3Frame, NDArray  # shape=C)` | reads `self.coordinates`; returns a frame, not a base point (G19) | fvf docstrings; `padded_frames` |
| `__repr__` man:210 | | inside | | prints `frame.left_ranks` as `tt_ranks` (H27) | |
| `d`, `shape` man:216/220 | | same | | | |
| `frame_stack_shape` man:224 | `C` | same | | | |
| `tangent_stack_shape` man:229 | `K` | inside | | reads `V[0].shape[:-2]` minus `C` | |
| `stack_shape` man:239 | `K + C` | leaves | `v.tangent_stack_shape + v.frame_stack_shape`. SPEC §3.3 removes it; §9 has no row (G10) | lib uses it inside the class (man:416, 479, 489, 1262, 1280) | |
| `structure` man:244 | `frame.structure` | leaves (§9 one-liner) | `v.frame.structure` | | man:1078 |
| `data` man:248 | `(frame, variations)` objects | signature | `-> (frame.data, (V, H))`: plain arrays (SPEC §2) | | |
| `to_jax`/`to_numpy`/`copy`/`contains_jax`/`size`/`data_size` man:251-276 | housekeeping | inside | | operate on the coordinate tuple | |
| `to_dense` man:282 | the dense vector; `include_shift` adds the point | signature | `to_dense(self) -> NDArray  # shape=K+C+N` | `include_shift` removed (§9); calls `tv_to_dense(frame.data, coordinates)` | include_shift: lib 25, tests 13, docs+ex 21 |
| `to_t3` man:295 | doubled-rank T3; `include_shift` | signature | `to_t3(self) -> TuckerTensorTrain` | as above; `tv_to_t3` loses `include_shift` | |
| `to_vector` man:309 | flatten | inside | | `t3_to_vector(coordinates)` | |
| `from_vector` man:315 | unflatten | signature? | SPEC writes `from_vector(frame, vec)`; today `from_vector(flat, frame, tangent_stack_shape=())` (G13) | | |
| `save` man:329 / `load` man:335 | 4 frame + 2 coordinate families | inside | | the frame families have lengths `d, d, d−1, d−1`; loading builds `T3Tangent(T3Frame(f[0..3]), (f[4], f[5]))` | |
| `reverse` man:341 | | inside | | `frame.reverse()`; coordinates reversed as `T3Variations.reverse` did | |
| `sum_tangents` man:348 | sum over `K` | inside | | builds the tuple, not a `T3Variations` | |
| `zeros` man:358 | zero tangent | inside | `zeros(frame: T3Frame, stack_shape: Tuple[int,...] = ()) -> T3Tangent` (SPEC writes `zeros(frame, K)`; the keyword name is undecided, G13) | `fv_variations_zeros(frame.coordinate_shapes, K + C, use_jax)` | man:390; fitting; tests |
| `unit` man:373 | unit coordinate | inside | `unit(frame, index) -> T3Tangent` | `fv_variations_unit` | |
| `zeros_like` man:388 | | leaves (§9 `*_like`) | `T3Tangent.zeros(v.frame, v.tangent_stack_shape)` | | lib 20 (counts include `T3Variations.zeros_like`), tests 30 |
| `_check_same_tangent_space` man:396 | same-frame guard + stack check | inside | (private; a name like `_check_same_frame` would fit better: your call) | compares `2d−1` edge pairs, no carriers, so tangents at `x` and `2x` combine; stack compare on `K + C` without `stack_shape` | man:427, 436, 477, 545, 1251; `uniform_manifold.py` |
| `__add__` / `__sub__` man:423/431 | | inside | | drop `_record_sum_gauge_scale` | |
| `__mul__` / `__rmul__` man:440/445 | | inside | | drop `_record_scaled_gauge_scale` | |
| `__truediv__` man:447 | | same | | | |
| `corewise_equal` man:454 | bitwise | leaves (§9 bitwise) | `np.array_equal` on `.data`, or `allclose` | | lib 56 (all classes), tests 47 |
| `__neg__` man:463 | | same | | | |
| `corewise_inner` man:466 | coordinate dot | renamed | `coordinate_dot(self, other: T3Tangent) -> NDArray  # shape=K+C` | same-frame check stays | lib 20, tests 57, docs+ex 47 |
| `corewise_norm` man:482 | coordinate norm | renamed | `coordinate_norm(self) -> NDArray  # shape=K+C` | | lib 32, tests 106 |
| `absorb_weights` man:491 | | leaves (§9 experimental) | | | |
| `weighted_norm` man:525 | | leaves (§9 experimental) | | | |
| `weighted_inner` man:538 | | leaves (§9 experimental) | | | |
| `normalized` man:550 | per-element `v / ‖v‖_coord` | leaves (§9 one-liner) | stated as `v / v.coordinate_norm()`, but `/` takes a scalar only (man:449) and `*` does not broadcast a `K+C` array against the cores: for a stacked tangent there is no one-line replacement (G11) | | tests 5, docs+ex 8 |
| `allclose` man:559 | coordinate compare at the same frame | inside (meaning changes, D) | `allclose(other, rtol=None, atol=0.0) -> NDArray  # shape=K+C` | same frame; then compares `self.gauged()` and `other.gauged()`; needs an orthonormal frame (safe-mode check) | tests |
| `minimal_ranks` man:586 | | leaves (§9) | `v.frame` + `get_minimal_ranks` | | |
| `tangent_space_dimension` man:591 | `manifold_dim` at the frame | leaves (§9) | `manifold_dim((v.shape, v.frame.down_ranks, v.frame.left_ranks))` today; with `d−1` ranks it needs `(1,)+…+(1,)` (G11, H28) | | tests 12, docs+ex 19 |
| `has_minimal_ranks` man:601 | | leaves (§9) | `v.frame.has_minimal_ranks` | | |
| `has_numerically_minimal_ranks` man:609 | | leaves (§9) | `v.frame.has_numerically_minimal_ranks(atol)` (itself a §9 leaver: `v.frame.is_orthogonal(atol) & v.frame.has_minimal_ranks`) | | |
| `is_orthogonal` man:614 | | leaves (§9) | `v.frame.is_orthogonal(atol)` | | |
| `_gauge_scale` man:620 | recorded operand scale | leaves (§9) | – | | |
| `gauge_residual` man:631 | gauge violation | inside | `gauge_residual -> NDArray  # shape=K+C` (cached property) | `tv_gauge_residual(frame.data, coordinates)` without `scale=`; judged against the tangent's own size | |
| `is_gauged` man:675 | | inside | | | |
| – | the same vector, gauged | new (from `ManifoldGeometry.project_oblique` man:1221) | `gauged(self) -> T3Tangent` | `_require_orthogonal_frame` + `tv_oblique_gauge_projection(frame.data, coordinates)` | |
| `probe` man:693 | `J` on this vector | inside | | `probing.tv_probe(frame.data, coordinates, ww, order)` | |
| `probe_transpose` man:752 | `Jᵀ` | moves | `T3Frame.probe_transpose(...) -> T3Cotangent` (§3.3) | | |
| `apply` man:836 | | inside | | | |
| `entries` man:881 | | inside | | | |
| `apply_transpose` man:927 | | moves | `T3Frame.apply_transpose` | | |
| `entries_transpose` man:973 | | moves | `T3Frame.entries_transpose` | | |
| `unstack_tangents` man:1003 | `K` unstack | inside | | leaf structure `((None,)*d, (None,)*d)` unchanged | |
| `unstack_frame` man:1020 | `C` unstack | inside | | leaf structure `(((None,)*d,)*4, …)` (man:1029) must become `((None,)*d, (None,)*d, (None,)*(d−1), (None,)*(d−1))` (H29) | |
| `stack_tangents` man:1038 | | inside | | drops `_record_stacked_gauge_scale` | |
| `stack_frame` man:1067 | | inside | | | |

### 1.7 `ManifoldGeometry` (man:1119-1352)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| the class | stateless | signature | `@dataclass(frozen=True) class ManifoldGeometry: sharing: … = None` | the field; value equality; pytree aux (G6) | |
| – | | new | `base_point(self, x: TuckerTensorTrain) -> T3BasePoint` | `t3_orthogonal_representations(x)`; with `sharing`, ties `x` first (G5) | |
| `frame` man:1150 | frame at `x` | leaves (§9 retyped) | `MANIFOLD.base_point(x).frame` | | lib 11, tests 77, docs+ex 196 |
| `randn` man:1158 | `Π` of raw Gaussian coordinates | inside / undecided | SPEC: `randn(frame, K) -> T3Tangent`. Unshared: `riesz` of a raw Gaussian cotangent. With `sharing` it needs the point (G1) | | man:1193, 1200; sg:272; many docs |
| `random_orthogonal` man:1181 | | leaves (§9 one-liner) | `MANIFOLD.randn(t3_orthogonal_representations(TuckerTensorTrain.randn(...)).frame, K)` | | |
| `randn_like` man:1195 | | leaves (§9 one-liner) | `MANIFOLD.randn(v.frame, v.tangent_stack_shape)` | | |
| `project` man:1202 | `Π`, on a `T3Tangent` | leaves (§9 retyped) | `riesz(self, g: T3Cotangent) -> T3Tangent` | `_require_orthogonal_frame` + `tv_orthogonal_gauge_projection`; with `sharing` it needs the companion, hence the point (G1) | man:1179; examples; tests 12 |
| `project_oblique` man:1221 | | leaves (§9 retyped) | `v.gauged()` | | lib 6, tests 7, docs+ex 27 |
| `inner` man:1238 | coordinate dot, safe mode checks orth + gauged | inside | `inner(u: T3Tangent, v: T3Tangent) -> NDArray  # shape=K+C` | same frame; orth check; then `u.gauged().coordinate_dot(v.gauged())`; the gauge check goes (D) | |
| `norm` man:1264 | | inside | `norm(v) -> NDArray` | the same, one operand | |
| `retract` man:1282 | `t3svd(x + p)` with `x` read off the frame | signature | `retract(self, x: T3BasePoint, v: T3Tangent) -> TuckerTensorTrain` | `tv_retract(x.frame.data, x.centers, v.coordinates)`; new same-frame check `x.frame` vs `v.frame` (G17); with `sharing`, the checks and companion of `SharedGeometry.retract` (§1.9) | lib 16, tests 71, docs+ex 54 |
| `project_ambient` man:1305 | `P_T(z)` | same (unshared) / undecided (shared) | `project_ambient(frame: T3Frame, grad, method='contraction') -> T3Tangent` | the shared form needs the point (G1) | fvf docstrings; tests; docs 24 |
| `transport` man:1338 | `project_ambient(new_frame, v.to_t3())` | same (unshared) / undecided (shared) | `transport(v: T3Tangent, new_frame: T3Frame) -> T3Tangent` | as above | |

### 1.8 `CorewiseGeometry` (man:1355-1463)

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| the class | | signature | frozen dataclass with field `sharing` | | |
| – | | new | `base_point(self, x: TuckerTensorTrain) -> TuckerTensorTrain` | returns `x` (tied first when `sharing` is set, G5) | |
| `frame` man:1388 | `(B, G, G, G)` | leaves (§3.6: no corewise frame) | `COREWISE.base_point(x)` | | lib 3, tests 9, docs+ex 11 |
| `randn` man:1395 | raw normal at a frame | signature | `randn(self, x: TuckerTensorTrain, stack_shape=()) -> T3CorewiseTangent` | Gaussian core-shaped arrays; with `sharing`, the per-group mean (from `sg:228-231`) | docs+ex use `COREWISE.randn(frame)` on manifold frames to get raw coordinates (G9) |
| `randn_like` man:1405 | | leaves (§9 one-liner) | | | |
| `project` man:1412 | identity | leaves (§9 retyped) | `riesz(self, g: T3CorewiseCotangent) -> T3CorewiseTangent` | identity re-typed; with `sharing`, the per-group mean (`fv_share_tucker_variations_corewise`) | |
| `inner` man:1419 | coordinate dot with same-frame check | signature | `inner(u: T3CorewiseTangent, v: T3CorewiseTangent) -> NDArray  # shape=K+C` | no frame to compare; a structural shape check only (G26) | |
| `norm` man:1431 | | signature | `norm(v: T3CorewiseTangent) -> NDArray` | | |
| `retract` man:1439 | guesses the frame kind, adds | signature | `retract(self, x: TuckerTensorTrain, v: T3CorewiseTangent) -> TuckerTensorTrain` | the shape guess (man:1453-1460) and the `(D, L)` read (man:1461) go; with `sharing`, tie the sum (G2) | |

### 1.9 `shared_geometry.py`

| today | what it is | fate | under the design | what changes | callers |
|---|---|---|---|---|---|
| `__all__` sg:36 | | inside | `['shared']` if the module stays (G7) | | |
| `_require_tied_factors` sg:44 | safe-mode TIED check on `(B, G)` data | inside | `_require_tied_factors(tucker_cores, sharing, who)` | callers pass a frame's `D` (today they build `(D, L)`, sg:327, 385; `t3_sharing_residual` reads only the Tucker cores) | sg:327, 385 |
| `_require_tied_factors_uniform` sg:60 | the uniform twin | moves (M2) | wherever uniform dispatch lands | builds `(D_sc, L_sc, shape, (masks[0], masks[2]))` (sg:299-300, 381-382) | sg:298, 380 |
| `SharedGeometry` sg:75 | wrapper over a singleton with sharing | leaves (§9: one object per geometry) | `shared(MANIFOLD, s)` etc. | | fitting.py:750, 965, 989-1014; tests |
| `__init__` sg:114 | base must be a singleton; labels hashable; canonical partition | merges | `ManifoldGeometry.__post_init__` / `CorewiseGeometry.__post_init__` (hashability, canonicalization) | G6 | |
| `base_name` sg:138 | which singleton | leaves (meaningless: the class says it) | `type(geom)` | | pytree aux |
| `is_uniform` sg:144 | layer of the base | leaves (meaningless: one geometry serves both layers) | | | fitting.py:750, 990, 996 |
| `_is_manifold_kind` sg:149 | | leaves | `isinstance(geom, ManifoldGeometry)` | | fitting.py:1009 |
| `__eq__` sg:152 / `__hash__` sg:160 | value identity on the canonical partition | merges | the dataclass's own, provided the field holds the canonical partition (G6) | | |
| `__repr__` sg:163 | | merges | dataclass repr | | |
| `groups` sg:166 | validated partition for a shape | merges | backend `validate_sharing(sharing, shape)` called inside the methods | | sg:181, 212-213, 230, 234, 292 |
| `frame` sg:171 | layer check, tie `x` by the mean, base frame | merges | `MANIFOLD(sharing).base_point(x)` / `COREWISE(sharing).base_point(x)` (G5) | | |
| `shared_frame_data` sg:199 | the companion from a frame | undecided (G4) | backend `ManifoldGeometryOps.precompute(frame, centers)` | needs centers | sg:219, 239, 245, 303, 330, 351, 357 |
| `precompute` sg:215 | the fitting hook | undecided (G4) | | | fitting.py (through backend) |
| `project` sg:223 | four-way `is` dispatch: corewise mean / uniform corewise mean / uniform manifold `Π`+tie / manifold `Π`+tie | merges | `riesz` on either geometry with `sharing` | needs centers on the manifold side (G1) | sg:272 |
| `project_oblique` sg:250 | base's, manifold only | leaves (§9 retyped) | `v.gauged()` (it never tied) | | |
| `inner` sg:258 / `norm` sg:263 | base's | merges | the geometry's own `inner` / `norm`; sharing does not touch the metric | | |
| `randn` sg:267 | tied projection of the base draw; uniform `zero_padding` | merges | `randn` with `sharing`; `zero_padding` is a uniform option (M2) | needs the point (G1) | |
| `randn_like` sg:276 | | leaves (§9 one-liner) | | | |
| `retract` sg:282 | four-way dispatch + tied checks | merges | `retract(x, v)` with `sharing` | §2 G2, G3 | fitting.py:966 |
| `project_ambient` sg:342 | tied `P_T` (manifold only) | merges | `project_ambient` with `sharing` | needs the point (G1) | sg:384, 387 |
| `transport` sg:374 | tied check on `new_frame`'s `D`, then tied `project_ambient` | merges | `transport` with `sharing` | needs the new point (G1) | |
| `shared` sg:390 | constructor | inside | `shared(geometry: ManifoldGeometry or CorewiseGeometry, sharing: Sequence) -> same type` = `dataclasses.replace(geometry, sharing=…)` | accepts only the two classes; what `shared` of an already shared geometry does is undecided (G6) | lib 22, tests 49, docs+ex 39 |
| `shared_manifold` sg:401 | | leaves (§9 one-liner) | `shared(MANIFOLD, s)` | | lib 4, tests 34, docs+ex 12 |
| `shared_corewise` sg:406 | | leaves (§9 one-liner) | `shared(COREWISE, s)` | | tests 14, docs+ex 6 |
| `_BASES_BY_NAME` sg:416 | pytree plumbing | leaves | – | | |
| `_labels_from_partition` sg:419 | pytree plumbing: rebuild labels from a partition | leaves or moves | needed only if the field stores labels and the aux the partition (G6) | | |
| pytree of `SharedGeometry` sg:432 | aux `(type, base_name, partition, d)` | merges | the geometries' registration: aux = partition (and `d` if needed) | | |

### 1.10 `__init__.py`

| Before (from these files) | After |
|---|---|
| `T3Frame`, `T3Variations`, `t3_orthogonal_representations`, `t3svd_orthogonal_representations`, `T3FrameWeights`, `fv_absorb_weights` (`__init__.py:30-33`) | `T3Frame`, `T3BasePoint`, `t3_orthogonal_representations`, `t3svd_orthogonal_representations` |
| `T3Tangent`, `MANIFOLD`, `COREWISE` (`:38`) | `T3Tangent`, `T3Cotangent`, `T3CorewiseTangent`, `T3CorewiseCotangent`, `MANIFOLD`, `COREWISE` |
| `shared`, `shared_manifold`, `shared_corewise` (`:40`) | `shared` |
| from other lanes: `UT3Frame`, `UT3Variations`, `ut3_orthogonal_representations`, `ut3svd_orthogonal_representations`, `UT3FrameWeights`, `ufv_absorb_weights`, `UT3Tangent`, `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE` | M2's: `UT3Frame`, `UT3BasePoint`, `UT3Tangent`, `UT3Cotangent`, `UT3CorewiseTangent`, `UT3CorewiseCotangent`, `ut3_orthogonal_representations`, `ut3svd_orthogonal_representations` |
| `T3Weights`, `UT3Weights`, `t3_absorb_weights`, `ut3_absorb_weights`, `t3_weighted_norm`, `t3_weighted_inner`, `ut3_weighted_*` (tensor edge weights) | undecided: §9 names "`T3FrameWeights`, `absorb_weights`, `weighted_inner`, `weighted_norm`"; whether the tensor-level ones go too is not said (G18) |

`__all__` (`__init__.py:59-120`) follows, including the comment block about the four `absorb_weights` (`:76-79`) and the shared
shorthands (`:97-98`). `ManifoldGeometry` and `CorewiseGeometry` are not root exports today and need not be.

---

## 2. Gaps and conflicts

### G1. With sharing set, `riesz`, `project_ambient`, `transport` and `randn` need the point, not only the frame

**Where.** SPEC §3.5 types `riesz(g)` on a cotangent, `project_ambient(frame, z)`, `transport(v, frame)`, `randn(frame, K)`, and says
"with `sharing` set, [they] act on the tied tangent space". Today all four reach the companion `SharedFrameData` through
`shared_frame_data(frame)` (sg:199), which calls `fv_shared_frame_data(frame.data, groups)` (sharing.py:485), whose first step is
`fv_center_factors(frame_data)` (sharing.py:553): it rebuilds the centers by zipping `L` against `R`, carrier included (R11 §1.2:
`fv_center_factors` READS `L(d−1)`). The companion is `S_iᵀ = ⟨U_i, H_i⟩` and the SVD of the stacked `S_iᵀ` per group
(sharing.py:506-510).

**Why it is real and not plumbing.** The tied tangent space `{V_i = S_iᵀ Ḋ, one Ḋ per group}` depends on the point's Tucker
content `S_i` (the Tucker centers are `Vc_i = S_iᵀ D_i`, R11 §3), not only on the tangent space the frame spans. Two points with
the same frame and different `S_i` have different tied subspaces. So a frame with no carriers cannot give the companion; the SPEC's
backend row already says `precompute(frame, centers)` (§4), but the frontend signatures have no place for the centers.

**Options.**
1. The four methods take the base point where they now take a frame: `riesz(x: T3BasePoint, g)`, `project_ambient(x, z)`,
   `transport(v, x_new)`, `randn(x, K)`, on both geometries and whether or not `sharing` is set. This is Manopt's form
   (`M.proj(x, u)`, `M.randvec(x)`), which the session cited for `retract` and `inner`. It also makes geometry-generic code work:
   `p = geom.base_point(x); v = geom.randn(p); y = geom.retract(p, v)` runs for both geometries, since `COREWISE.base_point(x)`
   is `x` and `COREWISE.randn` already takes `x` in the SPEC. Cost: a caller with only a frame must have the point; every
   caller in the library has it.
2. Keep frame signatures; add a `shared_data=` argument that is required when `sharing` is set (today's keyword, sg:223 etc.).
   Two signatures in one, and an argument that is mandatory or meaningless depending on a field.
3. Keep frame signatures; refuse these four on a shared geometry and offer backend functions. Loses a capability.

**Recommendation:** 1. It is the one that matches the mathematics (the tied space is a property of the point). `inner`, `norm` and
`T3Tangent.gauged()` need no point and keep their forms.

### G2. The shared corewise retraction: the frontend and the backend do different things on an untied point

`SharedGeometry.retract` on `COREWISE` (sg:314-325) mean-ties the tangent, adds, and then ties the SUM with
`t3_tie_tucker_factors` (the comment at sg:318-324: "Tie the SUM rather than aliasing one mode's copy of it ... the retraction is
TOTAL"). The backend `CorewiseGeometryOps.retract` (geometry.py:603-609) mean-ties the tangent, adds, and then *aliases* each
group to its first member's array (`t3_alias_tied_tucker_factors`, geometry.py:159-173). On a tied point the two agree; on an
untied point the backend keeps mode `group[0]`'s factor and drops the others. SPEC §4 says the frontend "calls the backend geometry",
so applying it silently changes the frontend's answer.

Options: make the backend tie the sum (then alias, if one array per group is wanted); or keep the frontend's own body. Recommend
the first: the frontend's version is the Euclidean projection of `x + v` onto the tied set, and costs nothing on tied input.

### G3. The shared manifold retraction assumes gauged coordinates, and tangents may now be ungauged (D)

`SharedGeometry.retract` (sg:326-340) requires tied tangent coordinates in safe mode (`fv_tied_variations_residual`, sg:333) and
then builds the tied embedding, which recovers `Ḋ` from the Tucker coordinates (R11 §8.2 lists "the tied embedding recovers `Ḋ`
from tied coordinates" under "require gauged coordinates"; `tv_operations.py:244-253`). The tied subspace `{V_i = S_iᵀ Ḋ}` is
stated in gauged coordinates. Under the decision that no frontend operation requires gauged coordinates, an ungauged tangent that
represents a tied vector fails the safe-mode check, and in unsafe mode it gives a wrong point. The unshared retraction is
gauge-invariant (man:1296), so only the shared one is affected.

Recommend: the shared `retract` gauges `v` first (`v.gauged()`), as `inner` does, and checks the tie on the gauged coordinates.
Cost: one oblique projection per retraction (3.5 ms at `d = 8`, `N = 200`, ranks 20, as measured in the session).

### G4. The companion at the frontend: `shared_frame_data`, `precompute`, and the `shared_data=` keyword

Today the companion is public (`SharedGeometry.shared_frame_data`, sg:199; its `svd_s` is "the group spectrum ... the
continuation/aptness statistic, free at every frame"), and four methods take `shared_data=` to amortize it
(`fitting.py:966` passes the local model's companion to `retract`). The SPEC lists neither the method nor the keyword.

Options: (a) drop both from the frontend: with centers given, the companion is a contraction `⟨U_i, Hc_i⟩` and one small SVD
per group, since the zipper step of `fv_center_factors` is no longer needed (cost not measured); the group spectrum is read
through the backend `precompute(frame, centers).svd_s`. (b) Keep a frontend `precompute(x: T3BasePoint)` and an `aux=` keyword.
Recommend (a), with the cost measured before deciding; (b) if it is not cheap.

### G5. A shared geometry's `base_point` ties the point silently

`SharedGeometry.frame` (sg:171-197) ties an untied `x` by the per-group mean before building the frame ("entering the format is
this method's job"), for both bases. The backend `ManifoldGeometryOps.frame` does not tie (geometry.py:323). The SPEC's
`base_point(x)` does not say. Recommend: `base_point` ties when `sharing` is set, on both geometries (so `COREWISE(sharing)
.base_point(x)` is not the identity there), and the doc says so. It also keeps the structural check `validate_sharing(sharing,
x.shape)` (sg:181).

### G6. What the `sharing` field holds, and the compile key

`SharedGeometry` keys its equality, hash and pytree aux on the canonical partition, so `(0, 0, 1)` and `('a', 'a', 'b')` are one
geometry and one jit cache entry (sg:131-134, 152-161, 437). A frozen dataclass with a raw `sharing` field compares the label
spellings. Also: labels have length `d`, so a shared geometry is tied to one `d`; hashability of labels is checked today (sg:126-130);
`shared` accepts only singletons today (sg:119-123), so `shared(shared(MANIFOLD, s1), s2)` raises, while `dataclasses.replace`
would silently override.

Options: store the user's labels and define `__eq__`/`__hash__` on the canonical partition (as today); or canonicalize in
`__post_init__` and store the partition (`_groups_from_labels(labels, d)`, which needs only `d`; validation against the mode sizes
happens at use, as `groups(shape)` does today). Recommend the second: the field is then the mathematical object (a partition of
the modes), equality is the dataclass's, and the pytree aux is the field. `shared` on an already shared geometry: recommend it
raises, as today.

The geometry pytree today rebuilds `ManifoldGeometry()` (man:1566), not `MANIFOLD`; the fitting code's `geometry is t3m.MANIFOLD`
lookups (fitting.py:746-751, 989-1010) already fail after a jit round trip. The SPEC removes those lookups; value equality makes
that safe.

### G7. Module placement and a circular import

The SPEC puts the transposes on `T3Frame` returning a `T3Cotangent`, and `T3BasePoint.as_tangent()` returns a `T3Tangent`. Today
`T3Frame` lives in `frame_variations_format.py` and `T3Tangent` in `manifold.py`, which imports the former (man:24). If
`T3Cotangent` and `T3Tangent` stay in `manifold.py`, `T3Frame` and `T3BasePoint` would import back from it. The SPEC does not say
where `T3BasePoint`, `T3Cotangent`, `T3CorewiseTangent`, `T3CorewiseCotangent` and `shared` live, nor whether
`shared_geometry.py` survives as a one-function module.

Options: (a) the four nouns at a frame (frame, base point, tangent, cotangent) in one module and the geometries and corewise
classes in `manifold.py`; (b) keep today's modules and import inside the methods. Recommend (a): the nouns refer to each other, and
the module boundary would then follow the mathematics (objects at a frame; structures on them). `shared` goes beside the
geometries. Module names wait for the rename slice. The uniform dispatch inside `MANIFOLD` (SPEC §6) makes `manifold.py` import the
uniform modules, which import `manifold.py` today (`uniform_manifold.py:275` uses `t3m.`): M2 should check that cycle too.

### G8. `T3Frame.allclose` changes meaning, and "the same frame" gets two tolerances

Today `T3Frame.allclose` asks "same base point, any gauge" (fvf:700-706); the SPEC makes it "numerical equality of the cores".
That is the right question once the frame holds no point, but tests assert the old meaning
(`tests/test_frame_variations_format.py:498-506`: `frame.allclose(frame.orthogonalize())` is True;
`tests/test_uniform_frame_variations_format.py:1027-1031` for the twin). Separately, the guard that allows combining coordinates is
`safety.frames_equal_or_skip` (safety.py:242-258): entrywise `np.allclose` with `atol=0`, a skip under a trace, one verdict for the
whole stack. `allclose` is norm-based per `C` element. Recommend: keep `frames_equal_or_skip` as the guard (it must skip under jit)
and document `T3Frame.allclose` as the user's comparison, saying that the two tolerances differ.

### G9. Raw Gaussian coordinates at a manifold frame lose their constructor

`T3Variations.randn` and `randn_like` (fvf:1050, 1112) and, above all, `COREWISE.randn(frame)` on a manifold frame (69 uses across
`t3toolbox/`, `docs/`, `examples/`, e.g. man:512, 669, 742, 961) give ungauged random coordinates at a frame. Under the SPEC,
`COREWISE.randn` takes a point and returns a corewise vector, and no tangent or cotangent constructor draws raw coordinates. The
SPEC does not list the loss. Options: `T3Tangent.from_vector(frame, rng.standard_normal(n))` (exists; `n` from the coordinate
shapes, which is a few lines rather than one); or a constructor on the tangent and on the cotangent (a new name; candidates
`T3Tangent.randn_coordinates`, or `randn` on the tangent class, which would collide in meaning with the geometry's `randn`).
Recommend: say in §9 that it leaves as a one-liner of `from_vector`, and add a size helper only if the doc examples turn out
unreadable.

### G10. Members that leave without a §9 row

`T3Tangent.stack_shape` (removed in §3.3, absent from §9), `T3Tangent.data`'s change from objects to arrays, `T3Variations.stack_shape`,
`.sum_stack` over `C`, `.randn`, `T3Frame.size` (neither kept nor removed). Recommend adding rows: `stack_shape` as a one-liner
(`tangent_stack_shape + frame_stack_shape`); `sum_stack` over `C` as meaningless; `size` kept.

### G11. Three "one-liner" replacements are not one line

- `normalized()` (man:550): `v / v.coordinate_norm()` fails on a stacked tangent, since `__truediv__` takes scalars only
  (man:449) and `__mul__` uses `corewise_scale` (no `K+C` broadcasting against the cores). It also normalizes in the coordinate
  norm, not the metric, unless `v` is gauged.
- `tangent_space_dimension` and `T3Frame.minimal_ranks`: with `left_ranks` of length `d − 1`, the replacements need
  `(1,) + left_ranks + (1,)`.
- `has_numerically_minimal_ranks` on the tangent goes through another leaver.

Options for `normalized`: keep it; or allow `/` by an array of shape `K + C`. Recommend keeping it, or striking it outright if the
maintainer sees no use; it is not an alias.

### G12. Stack names on a cotangent

SPEC §3.4 gives the cotangent `frame_stack_shape`, `tangent_stack_shape` and "stack/unstack (as for tangents)", and no sum over
`K`. A transpose with `sum_over_samples=False` returns a `W + K` stack (man:773-776) that a user may want to sum. Options: the same
names as the tangent (`tangent_stack_shape`, `stack_tangents`, `sum_tangents`), so that code written for one runs on the other;
or names without "tangent" (a new word for the cotangent's `K`; candidates: `vector_stack_shape`, or `K` only in docs). Recommend
the same names, and add `sum_tangents` to the cotangent's list.

### G13. Signature details the SPEC writes loosely

`from_vector(frame, vec)` against today's `from_vector(flat, frame, tangent_stack_shape=())` (man:315); `zeros(frame, K)` against
today's keyword `stack_shape` meaning `K` (man:358-360). Recommend keeping today's argument orders and keywords unless the
maintainer wants them changed in the rename slice; say so in the plan so that no one "fixes" them in passing.

### G14. Two bond numberings, and `left_ranks` of length `d − 1`

The SPEC numbers internal bonds `e = 0…d−2` (= library bond `e + 1`) and gives `left_ranks`, `right_ranks` length `d − 1`. The rest
of the library numbers bonds `0…d` and takes TT ranks of length `d + 1`: `align_padded(old_tt_ranks)` (man:168),
`T3BasePoint.padded(tt_ranks)` (fvf:304), `manifold_dim` (man:50), `get_minimal_ranks`, `random_orthogonal(tt_ranks)` (fvf:649),
the uniform `max(b.left_ranks)` (`uniform_manifold.py:542`, empty at `d = 1`). Passing `frame.left_ranks` where TT ranks are meant
happens at fvf:394, fvf:670, man:598 today. Two numberings for the same bonds in one code base is the off-by-one the maintainer
fears, moved from the stores to the rank tuples.

Options: (a) as the SPEC: `left_ranks` of length `d − 1`, and every consumer pads; (b) `left_ranks`, `right_ranks` stay bond-indexed,
length `d + 1`, with 1 at both ends (the boundary rule makes those values facts, not choices), while the stores have `d − 1` cores.
(b) keeps every consumer above correct, `structure` unchanged in form, and `d = 1` well defined (`(1, 1)`). Its cost: a rank tuple
whose ends are always 1. Recommend (b). The stores' indexing (`L[e]` at site `e`, `R[e]` at site `e + 1`) is unaffected either
way; only the rank tuples' indexing is at stake.

### G15. `d = 1`

Supported today (checked: `t3_orthogonal_representations` and `MANIFOLD.retract` on a `d = 1` T3 run, frame structure
`((5,), (2,), (1,), (1, 1), (1, 1), ())`). Under the design the left and right stores are empty. Breaks: `validate`'s
`LL[0].shape[-3]` and `LL[-1].shape[-1]` (fvf:528-537); `left_ranks`/`right_ranks` if they read `L[-1]` (fvf:178, 182);
`T3Frame.save`/`load` (empty families write no keys and `load_core_families`, common.py:521, infers the family count from the
largest key, so a saved `d = 1` frame reloads with two families); `max(left_ranks)` (`uniform_manifold.py:542`). Recommend a `d = 1`
test for every frame constructor and stacker in the plan.

### G16. "The frontend geometry holds no parallel implementation" against a backend geometry that lacks three members

SPEC §4's backend member list has `base_point`, `riesz`, `inner`, `retract`, `precompute`, the Hessian pieces; it has no
`project_ambient`, `transport` or `randn`. Their shared forms are mathematics that lives in `SharedGeometry` today (sg:342-387:
`shared_data` passed into `tv_project_t3_onto_tangent_space` / `tv_project_dense_onto_tangent_space`; the uniform post-pass
`ufv_share_tucker_variations`). Options: the frontend calls the `tv_*` functions directly with the backend `precompute`'s companion
(not a parallel implementation: it re-implements no mathematics), or the backend geometry gains the three members. Recommend the
first; the backend geometry exists for the optimizer, which does not call them.

### G17. `retract(x, v)` and the same-frame check

The SPEC passes the base point and the tangent separately, so the tangent may be at another frame. Nothing says the retraction
checks. Recommend the same safe-mode same-frame guard as `+` (`x.frame` against `v.frame`), with the `is` fast path.

### G18. Weights

`T3FrameWeights.left_ranks` has length `d` (one per TT coordinate, fvf:1514) while `T3Frame.left_ranks` will have `d − 1` (or `d + 1`
under G14): the same name for different things, inside the experimental item. Whether the tensor-level `t3_absorb_weights`,
`t3_weighted_norm`, `t3_weighted_inner` (and `ut3_*`) also move is not said by §9.

### G19. Aligned padded frames and their centers

SPEC §7: `T3BasePoint.padded` and `fv_aligned_padded_frame` return base points, while `T3Tangent.align_padded` returns a frame
"unchanged in home". The centers of any frame that keeps the old frame in its leading slots are the zero-padded old centers
(padded_frames.py:262-283, docstring 271-274). A user who loops `align_padded` by hand gets frames, and the only way to pair one
with its centers is the private `_fv_padded_centers`. Options: `align_padded` takes and returns a base point (the tangent would
then need the base point, which it does not carry); a public backend function for the padded centers; or leave it, since
`fv_aligned_padded_frame` is the supported loop. Recommend making the padded centers a public backend function, so the step stays
on the tangent and a user can pair its frame with centers.

### G20. Corewise `inner` has no check left

Today `COREWISE.inner` checks the same frame (man:1428). Corewise vectors carry no frame (SPEC §3.6), and vectors at different
points may be added. Only a structural shape check remains. Not a problem; noted so the plan does not invent a check.

---

## 3. The new classes in full

Signatures in the library's style. "Body from" names the code each body comes from.

### 3.1 `T3Frame`: the three transposes (moved)

```python
def probe_transpose(
        self,
        ww:                typ.Sequence[NDArray],      # input jets: len=d, elm_shape=F_in_i+W+(N[i],)
        c:                 typ.Sequence[NDArray],      # len=d, elm_shape=F+W+[K]+C+(N[i],)
        order:             typ.Tuple[int, ...] = (),   # the jet shape
        sum_over_samples:  bool = True,                # False: keep W (tangent stack W+K)
) -> 'T3Cotangent':                                    # Jᵀc at this frame; tangent stack [W]+[K], frame stack C
```

Body from man:831-834: `packing.check_vectors(ww, order, self.shape)`, `probing.tv_probe_transpose(self.data, ww, c, …)`,
wrapped as `T3Cotangent(self, (V, H))`. `apply_transpose` from man:968-970 and `entries_transpose` from man:995-997 alike. The
engine's transpose rows read no carrier (R11 §1.2: `Jp`, `JtJp` and the tilde rows are independent of `L(d−1)`, `R0`; only `z` and
`g` without `Vc` read the point), so the frame alone suffices: the SPEC's placement is right.

**How they are called today, and what the call sites become.** No library code calls them: `fitting.py` reaches the transposes through
the backend oracle (no frontend call). The calls are all static, with the frame first, so the rewrite is mechanical:

| Site | Today | Becomes |
|---|---|---|
| `examples/fit_hilbert_from_apply_derivatives.py:146-147`, `_flat.py:141` | `t3m.T3Tangent.apply_transpose(frame, jet, c, (order,))` | `frame.apply_transpose(jet, c, (order,))` |
| same example, `:193-202` | `frame, _ = bvf.t3_orthogonal_representations(X)`; `g = MANIFOLD.project(T_B(r, frame))`; `g.corewise_inner(g)`; `X = MANIFOLD.retract(-alpha * g)` | `x = MANIFOLD.base_point(X)`; `g = MANIFOLD.riesz(T_B(r, x.frame))` (or `riesz(x, …)` under G1); `g.coordinate_dot(g)`; `X = MANIFOLD.retract(x, -alpha * g)` |
| `tests/test_fitting.py:124-125` | `{'apply': t3m.T3Tangent.apply_transpose, …}` used as `f(frame, ww, c=…)` | `bvf.T3Frame.apply_transpose` etc.: the unbound method has the same call form |
| `tests/test_fitting.py:357, 362` | `MANIFOLD.project(T3Tangent.apply_transpose(frame, ww, c=r))` | `MANIFOLD.riesz(frame.apply_transpose(ww, c=r))` |
| `tests/test_manifold.py:559, 568, 633, 641`; `test_dispatch.py:313-327`; `test_tucker_tensor_train.py:3158-3159`; `test_ragged_sequences.py:145, 263`; `test_frontend_sampling.py:260-261` | static calls | method calls; results read through `.coordinates` / `.pair(v)` instead of `.variations.data` / `.corewise_inner(v)` |
| doctests man:801-829, man:963-965 | `JTc.corewise_inner(v)`, `cw.corewise_dot(ATc.variations.data, v.variations.data)` | `JTc.pair(v)`, `ATc.pair(v)` |
| `docs/transposes.md:32, 43-44, 136, 195, 220`; `docs/entries_apply_probe.md:142, 295-296`; `docs/batching_and_stacking.md:482-483` | `T3Tangent.*_transpose`; two of them already show a stale argument order `(c, ww, frame)` | `T3Frame.*_transpose`, returning a `T3Cotangent` |
| `tucker_tensor_train.py:3814, 3881, 3936, 4001, 4064` (docstrings) | name `T3Tangent.*_transpose` and call the result "the Riemannian gradient, a tangent vector" | `T3Frame.*_transpose`; the result is a cotangent, the Riemannian gradient is its `riesz` |
| uniform twins `uniform_manifold.py:655-731`, `test_dispatch.py:2817-2822` | `UT3Tangent.*_transpose` | M2 |

### 3.2 `T3BasePoint`

Data: `T3BasePoint.data = (frame.data, (Vc, Hc))`; `Vc[i]: C+(nU[i], N[i])`, `Hc[i]: C+(rL[i−1], nD[i], rR[i])`; stack exactly `C`.

| Member | Signature | Body from |
|---|---|---|
| fields | `frame: T3Frame`; `centers: typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]]  # (Vc: len=d, elm_shape=C+(nU[i], N[i]); Hc: len=d, elm_shape=C+(rL[i−1], nD[i], rR[i]))` | – |
| `tucker_centers`, `tt_centers` | properties `-> typ.Tuple[NDArray, ...]  # len=d` | – |
| `d`, `shape`, `stack_shape` | from the frame; `stack_shape` is `C` | `T3Frame` |
| `data` | `-> (frame.data, (Vc, Hc))` | – |
| `to_jax`, `to_numpy`, `copy`, `contains_jax`, `data_size`, `__repr__` | as for a frame | `T3Frame` fvf:258-288 |
| `validate`, `__post_init__` | frame valid; centers fit `frame.coordinate_shapes` with stack exactly `C` | `check_fv_pair` fvf:1230-1264, with "suffix" replaced by "equal" |
| `save`, `load` | six families | `T3Tangent.save/load` man:329-339 |
| `to_t3() -> TuckerTensorTrain` | left-canonical: Tucker cores `D`, TT cores `L + (Hc[d−1],)` | `ManifoldGeometryOps.base_point` (geometry.py:342), with the last TT core read from the centers instead of the frame |
| `as_tangent() -> T3Tangent` | zero coordinates except `Hc[d−1]` in the last TT slot | `fv_base_point_tangent` (geometry.py:121-135), which reads `L(d−1)` today; SPEC's `fv_point_coordinates(centers)` |
| `consistency_residual` (cached) `-> NDArray  # shape=C` | how far the `2d` centers are from all giving one tensor | `fv_centers_consistency_residual` (fv_operations.py:509), which compares each center against the point read from the frame today; under the design it compares the centers with each other (e.g. against the last TT center's tensor). Today's `T3Frame.consistency_residual` (L against R reconstructions) has no successor. |
| `is_consistent(rtol=1e-9) -> NDArray` | its bool | fvf:796 |
| `stack(tree)`, `unstack()` | the `C` stack | `T3Frame.stack/unstack` fvf:575-637 |
| `reverse() -> T3BasePoint` | `frame.reverse()`, `Vc` reversed, `tt_reverse(Hc)` | fvf:687-691 and fvf:1147-1151 |
| `allclose(other, rtol=None, atol=None) -> NDArray  # shape=C` | frames close and centers close | `T3Frame.allclose` (new meaning) and `T3Variations.allclose` fvf:1079-1102 |
| `padded(x_old, tucker_ranks, tt_ranks, sharing=None, seed=ZERO_FRAME_SEED) -> T3BasePoint` (static) | the hint-free padded point | `T3Frame.padded` fvf:346-347 + `padded_frames._fv_padded_centers` (padded_frames.py:262) on the old centers kept by `_old_frame_data` |

Made by: `t3_orthogonal_representations(x)` (fvf:1350, wrapping `fv_conversions.t3_orthogonal_representations`, fv_conversions.py:123),
`t3svd_orthogonal_representations`, `MANIFOLD.base_point(x)`, `T3BasePoint.padded`, `fv_aligned_padded_frame`.

### 3.3 `T3Tangent` (for completeness: the members after the change)

`frame`, `coordinates`, `tucker_coordinates`, `tt_coordinates`, `d`, `shape`, `frame_stack_shape`, `tangent_stack_shape`, `data`,
housekeeping, `validate`; `+`, `−`, `*`, `/`, unary `−`; `to_t3()`, `to_dense()`; `gauged()`; `gauge_residual`, `is_gauged`;
`coordinate_dot`, `coordinate_norm`; `allclose`; `probe`, `apply`, `entries`; `zeros`, `unit`, `from_vector`, `to_vector`;
`stack_tangents`, `unstack_tangents`, `stack_frame`, `unstack_frame`, `sum_tangents`; `reverse`, `save`, `load`; `align_padded`.
Each row of §1.6 says where its body comes from.

### 3.4 `T3Cotangent`

Data: `T3Cotangent.data = (frame.data, (V, H))`, the same shapes as a tangent's coordinates, leading axes `K + C`.

| Member | Signature | Body from |
|---|---|---|
| fields | `frame: T3Frame`; `coordinates: (V, H)` | as `T3Tangent` |
| `tucker_coordinates`, `tt_coordinates`, `d`, `shape`, `frame_stack_shape`, `tangent_stack_shape` | | man:216-236 |
| `data`, `to_jax`, `to_numpy`, `copy`, `contains_jax`, `size`, `data_size`, `__repr__`, `validate`, `__post_init__` | | man:150-163, 210-276 |
| `__add__`, `__sub__` | same frame (`_check_same_tangent_space`), elementwise | man:423-438 without the scale recording |
| `__mul__`, `__rmul__`, `__truediv__`, `__neg__` | | man:440-464 |
| `pair(self, v: T3Tangent) -> NDArray  # shape=K+C` | the coordinate dot; same frame; no gauge | `corewise_inner` man:466-480 |
| `allclose(other, rtol=None, atol=0.0) -> NDArray  # shape=K+C` | coordinates compared (a covector's are unique) | `T3Variations.allclose` fvf:1079-1102 plus the same-frame check |
| `zeros(frame, stack_shape=()) -> T3Cotangent` (static) | | man:358-370 |
| `from_vector(flat, frame, tangent_stack_shape=())`, `to_vector()` | | man:309-327 |
| `stack_tangents`, `unstack_tangents`, `stack_frame`, `unstack_frame` (names: G12) | | man:1003-1086 |
| `sum_tangents` (not in the SPEC's list; G12) | sum over `K` | man:348-355 |
| `reverse`, `save`, `load` | | man:329-346 |

Not offered: `to_t3`, `to_dense`, `gauged`, `probe`/`apply`/`entries`, `gauge_residual`.

---

## 4. Safe-mode checks in these files

| Check | Where today | Stays? | Where under the design | What it compares |
|---|---|---|---|---|
| same frame | `_check_same_tangent_space` man:396-421 (via `safety.frames_equal_or_skip`, safety.py:242), `stack_tangents` man:1049-1055, `inner` man:1251, `corewise_inner` man:477, `allclose` (through `-`), `weighted_inner` | yes | `T3Tangent` `±`, `coordinate_dot`, `allclose`, `stack_tangents`; `T3Cotangent` `±`, `pair`, `allclose`, stacking; `MANIFOLD.inner`; new: `MANIFOLD.retract(x, v)` (G17) | all cores of the four stores: `2d − 1` edge pairs, no carriers. Tangents at `x` and `αx` now pass (their orthonormal cores agree; R11 §1.1). The structural core-shape check (`_frame_core_shapes`, man:405-409) stays and still raises in every mode. |
| orthonormal frame | `_require_orthogonal_frame` man:1100: in `project`, `project_oblique`, `retract`, `project_ambient` (and through it `transport`, `randn`); `inner`/`norm` inline (man:1254, 1273); sg:237, 243, 297, 326, 355 | yes | `riesz`, `T3Tangent.gauged`, `retract`, `project_ambient`, `transport`, `randn`; `inner`, `norm` and `T3Tangent.allclose` (they gauge, which needs it) | every core of every store; the carrier exemption goes (backend `fv_frame_orthogonality_residual`) |
| gauged operands | `inner` man:1258, `norm` man:1276 | no (D) | – | – |
| operand gauge scale | `_record_*` man:1494-1533 | no (§9) | – | – |
| tied frame factors | `_require_tied_factors((D, L))` sg:327 (retract), sg:385 (transport); uniform sg:298, 380 | yes | the shared `retract` and `transport` | the down store `D` within each group (`t3_sharing_residual` reads only Tucker cores); stop building `(D, L)` |
| tied tangent coordinates | sg:331-338 (`fv_tied_variations_residual` with the companion); uniform sg:304-311 | yes, changed | shared `retract` | the gauged coordinates of `v` against the companion built from `x`'s centers (G3) |
| tied point at `padded` | `_old_frame_data` fvf:1729-1732 | yes | `T3BasePoint.padded`, `fv_aligned_padded_frame` | unchanged |

---

## 5. `T3FrameWeights` and the weight methods: what depends on them

In these files:

- `T3FrameWeights` class fvf:1444-1588; its pytree registration fvf:1699-1703; `__all__` fvf:41-44.
- `check_fw_pair` fvf:1630 (reads `frame.variation_shapes`, fvf:1659); `fv_absorb_weights` fvf:1675 (builds `T3Variations`).
- `T3FrameWeights.is_consistent_with` fvf:1541-1544 reads `tangent.variations`.
- `T3Tangent.absorb_weights` man:491, `weighted_norm` man:525, `weighted_inner` man:538 (they call `bvf.check_fw_pair`,
  `bvf.fv_absorb_weights`, `fv_operations.fv_weighted_norm`/`fv_weighted_inner`).
- `t3svd_orthogonal_representations` fvf:1591: does not use the class, but its stated purpose and its doctest are the weights
  (fvf:1597, 1604-1608, 1621-1623).
- The `T3Frame` class docstring (fvf:84-85).
- `__init__.py:32, 82, 86` and the comment `:76-79`.

Outside these files, users of these names: `uniform_frame_variations_format.py:1376, 1437` (`bvf.T3FrameWeights`),
`uniform_manifold.py` (`fv_absorb_weights` and the weighted methods), backend `fv_operations` (`fv_weights_consistent`,
`fv_absorb_weights`, `fv_weighted_norm`, `fv_weighted_inner`, `fv_concatenate_weights`, `fv_kronecker_weights`,
`t3weights_to_t3frameweights`), `ufv_operations`, `utv_operations`, `ufv_conversions`, `tucker_tensor_train.py` docstrings,
`docs/weighting.md`. The weights are indexed by coordinate slot (length `d` per family), so the frame's `d − 1` stores do not change
their shapes; only `variation_shapes` → `coordinate_shapes` and `.variations` → `.coordinates` reach them.

---

## 6. Pytrees and compile keys

| Class | Leaves (children) | Aux | Compile key |
|---|---|---|---|
| `T3Frame` | `(D, U, L, R)`, lengths `d, d, d−1, d−1` | `None` | unchanged in kind; the treedef has `4d − 2` leaves instead of `4d` |
| `T3BasePoint` (new) | `(frame, (Vc, Hc))` with the frame as a node | `None` | a new point does not recompile (centers are leaves) |
| `T3Tangent` | today `(frame, variations)`, both objects (man:1553); becomes `(frame, (V, H))` | `None` | the `T3Variations` node becomes a tuple: a different treedef from today, not per value; no recompile per frame (unchanged) |
| `T3Cotangent` (new) | `(frame, (V, H))` | `None` | a distinct node type, so a tangent and a cotangent never share a compiled program, which is correct |
| `T3CorewiseTangent`, `T3CorewiseCotangent` (new) | `(dB, dG)` | `None` | |
| `ManifoldGeometry`, `CorewiseGeometry` | `()` | today `None` (man:1565-1568); becomes the sharing partition (with `d` if labels are rebuilt) | the shared key is today's `SharedGeometry` key minus `base_name` (the type replaces it), provided G6 is resolved by canonicalizing |
| `T3Variations` | registration goes | | |
| `SharedGeometry` | registration goes (sg:432-439) | | |
| `T3FrameWeights` | moves with its class | | |

The `_gauge_scale` comment in the `T3Tangent` registration (man:1549-1550) goes with the scale.

---

## 7. Indexing hazards

Every site in these files that indexes, slices, zips or scans a left or right store, or a rank tuple derived from one. "Today"
uses the library's bond numbering `0…d`; "must become" uses the SPEC's stores (`L[e]` at site `e`, `R[e]` at site `e + 1`,
`e = 0…d−2`).

| # | Site | Today | Must become |
|---|---|---|---|
| H1 | `left_ranks` fvf:178 | left leg of each of `d` cores, then `L[d−1]`'s right leg: bonds `0…d` | SPEC: `L[e].shape[-1]` for `e = 0…d−2` (bond `e+1`); or bond-indexed with 1s at the ends (G14). Must not read `L[-1]` (empty at `d = 1`) |
| H2 | `right_ranks` fvf:182 | left leg of each `R[i]`, then `R[d−1]`'s right leg | SPEC: `R[e].shape[-3]` (bond `e+1`); or as H1 |
| H3 | `variation_shapes` fvf:245 | `zip(left_ranks[:-1], down_ranks, right_ranks[1:])` | `coordinate_shapes`: `zip((1,)+left_ranks, down_ranks, right_ranks+(1,))` under SPEC ranks; unchanged code under G14(b) |
| H4 | field comments fvf:157-158 | `len=d`, `Li: (rLi, nDi, rL(i+1))`, `Ri: (rRi, nDi, rR(i+1))` | `len=d−1`; `L[e]: (rL[e−1], nD[e], rL[e])`, `R[e]: (rR[e], nD[e+1], rR[e+1])` |
| H5 | class docstring fvf:72-75, 81-85, 89-108, 118-121 | `L0…L(d−1)`, `R0…R(d−1)`, the carriers, bond labels `rL0 … rRd` | rewritten for `d − 1` cores; the diagrams must show that `R[e]` sits at site `e+1` |
| H6 | doctest fvf:146-153 (and the same frame at fvf:230-240, 585-590, 621-626, 823-833, 1199-1207, 1316-1320) | three left and three right cores at `d = 3`; prints `left_ranks (1, 2, 3, 5)` | two cores each; the printed ranks change |
| H7 | `is_orthogonal` docstring fvf:355-358 | `L_i, i = 0..d−2`; `R_i, i = 1..d−1` | all `L[e]`, all `R[e]` |
| H8 | `orthogonality_residual` fvf:298 → `fv_frame_orthogonality_residual` (fv_operations.py:191, exemption at 223-228 per R11) | skips `L[d−1]`, `R[0]` | every core |
| H9 | `minimal_ranks` fvf:394 | passes `left_ranks` (len `d+1`) as TT ranks | needs `(1,)+left_ranks+(1,)` under SPEC ranks |
| H10 | `has_minimal_ranks` fvf:432-433 → `ranks.frame_has_minimal_ranks` (ranks.py:748 per R11) | compares all `d+1` left and right ranks | `d − 1` internal ranks (or unchanged under G14(b)) |
| H11 | `validate` length check fvf:481 | `len(LL) == d`, `len(RR) == d` | `d − 1` |
| H12 | `validate` stack check fvf:508-519 | `left_stack_shapes == (stack_shape,)*d` | `(stack_shape,)*(d−1)` for `L`, `R` |
| H13 | `validate` rank chain fvf:528-542 | `rLl = (LL[0].shape[-3],) + right legs`, `rLr = left legs + (LL[-1].shape[-1],)` | chain `L[e].shape[-1] == L[e+1].shape[-3]` for `e = 0…d−3`; `L[0].shape[-3] == 1`; likewise `R[e].shape[-1] == R[e+1].shape[-3]`, `R[d−2].shape[-1] == 1`; empty at `d = 1` |
| H14 | `validate` per-site loop fvf:544-570 | `D, L, R, U = DD[ii], LL[ii], RR[ii], UU[ii]` for `ii in range(d)`; `D[ii]` vs `L[ii]`, `R[ii]` mode legs; `U[ii].shape[-3] == L[ii].shape[-3]`; `U[ii].shape[-1] == R[ii].shape[-1]` | `D[i].shape[-2] == L[i].shape[-2]` for `i ≤ d−2` and `== R[i−1].shape[-2]` for `i ≥ 1`; `U[i].shape[-3] == L[i−1].shape[-1]` for `i ≥ 1`, `== 1` at `i = 0`; `U[i].shape[-1] == R[i].shape[-3]` for `i ≤ d−2`, `== 1` at `i = d−1` |
| H15 | `unstack`/`stack` fvf:602-606, 631-637 | `basic_ragged_unstack(self.data, 2)`, leaf structure `self.data` | follows the data; check with empty `L`, `R` at `d = 1` |
| H16 | `random_orthogonal_like` fvf:670 | `frame.left_ranks` as TT ranks | leaves; any replacement must pad (G14) |
| H17 | `reverse` fvf:691 → `fv_frame_reverse` (fv_operations.py:163, 186-188 per R11) | new `L(d−1)` from old `R0` | new `L[e]` = old `R[d−2−e]` with its legs swapped; new `R[e]` = old `L[d−2−e]` swapped |
| H18 | `allclose` fvf:706 and `to_t3` fvf:724 | `(D, R)` read as a TT | leave; `T3BasePoint.to_t3` reads `L + (Hc[d−1],)` |
| H19 | `save`/`load` fvf:673-685 | four families of length `d` | lengths `d, d, d−1, d−1`; empty families at `d = 1` (G15) |
| H20 | `padded` docstring fvf:343 | `TuckerTensorTrain(F.down_tucker_cores, F.left_tt_cores)` as the base point | `x.to_t3()` |
| H21 | `fv_to_t3` fvf:1345 → backend `fv_conversions.fv_to_t3` (fv_conversions.py:96-118 per R11) | the slot term at site `ii` uses `LL[:ii]` and `RR[ii+1:]` | `LL[:ii]` and `RR[ii:]` (sites `ii+1…d−1` are `R[ii…d−2]`); the frontend leaves, the hazard stays in the backend |
| H22 | `t3_orthogonal_representations` docstring fvf:1384-1388 | `left (L0, L1, L2)`, `right (R1, R2, R3)`: right cores named by site | store index ≠ site for `R`: say `R[0]` is at site 1 |
| H23 | `_old_frame_data` fvf:1727 → `padded_frames.fv_empty_frame` (padded_frames.py:224) | builds `d` cores per store | `d − 1` left and right cores |
| H24 | `fv_aligned_padded_frame` fvf:1897 → `padded_frames.fv_aligned_padded_frame`, `_frame_stores` (padded_frames.py:98-126, widths `d + 1` per R11) | | backend lane; reached from here |
| H25 | `check_fw_pair` fvf:1659-1664 | reads hole ranks from the coordinate shapes | unchanged (coordinate-indexed) |
| H26 | `T3FrameWeights.from_t3weights` fvf:1582-1588 (`tt_weights[:-1]`, `[1:]`) | the coordinate shift on bond weights | unchanged (coordinate-indexed); experimental |
| H27 | `T3Tangent.__repr__` man:211-212 | prints `frame.left_ranks` as `tt_ranks` | pad or relabel |
| H28 | `tangent_space_dimension` man:598 | `frame.left_ranks` as TT ranks | pad (G11, G14) |
| H29 | `unstack_frame` man:1029-1030 | leaf structure `((None,)*d,)*4` for the frame | `((None,)*d, (None,)*d, (None,)*(d−1), (None,)*(d−1))` |
| H30 | `T3Tangent.save/load` man:331, 338 | families 0-3 the frame (each `d`), 4-5 coordinates | frame families `d, d, d−1, d−1` |
| H31 | `is_gauged` docstring man:682 | `L_i ⟂ H_i` for `i = 0..d−2` | all `L[e]` against `H[e]`, `e = 0…d−2` (zip `L` with `H[:-1]`); the backend `tv_gauge_residual` (tv_operations.py:749) is where the code is |
| H32 | `CorewiseGeometry.retract` man:1453-1461 | compares up and left core shapes; reads `(D, L)` as `(B, G)` | goes (the point is passed) |
| H33 | `SharedGeometry.retract` corewise sg:316 | `(down, left)` as the point | goes (the point is passed) |
| H34 | `_require_tied_factors` calls sg:327, 385 | `(D, L)` as a T3 | pass `D` only |
| H35 | uniform tied checks sg:299-300, 381-382 | `(data[0], data[2], shape, (masks[0], masks[2]))` | `L_sc` has `d − 1` slices and `masks[2]` length `d − 1`; only `D` is read, so pass the Tucker part only (M2) |
| H36 | `manifold_dim` doctest man:85-88 | `frame.variation_shapes` | `coordinate_shapes` |

36 sites in my area, about ten of them in docstrings or doctests and four that reach into backend functions (H8, H10, H17, H21,
H23, H24, H31 name the backend line where the code is).

---

## 8. Size

| Change | Lines of library code (incl. docstrings) | Kind |
|---|---|---|
| `T3Variations` removed (fvf:802-1174) | −370 | mechanical |
| `T3Frame`: ranks, `coordinate_shapes`, `validate`, the four leavers, `allclose`, the transposes moved in, docstrings and doctests | ~250 changed | `validate` and the rank tuples need thought (H1-H14, G14, G15); the rest mechanical |
| `T3BasePoint` new | ~+250 | thought for `consistency_residual` and `as_tangent`; the rest assembled from existing bodies |
| `t3_orthogonal_representations`, `t3svd_…`, `_old_frame_data`, `fv_aligned_padded_frame`, `T3Frame.padded` → `T3BasePoint.padded` | ~80 changed | mechanical once the backend returns `d − 1` stores; the centers through `_old_frame_data` need care |
| weights (fvf and man) moved out | ~−320 here | mechanical |
| `T3Tangent`: field rename, `.variations` (56 sites in man), gauge-scale removal, leavers, `gauged`, `allclose`, transposes moved out, docstrings | ~400 changed, ~−150 removed | mostly mechanical; `allclose` and the stack names need thought |
| `T3Cotangent` new | ~+220 | mechanical (copied from the tangent) |
| `T3CorewiseTangent`, `T3CorewiseCotangent` new | ~+200 | mechanical |
| `ManifoldGeometry`, `CorewiseGeometry` rewritten with `sharing`; `riesz`, `base_point`, `retract(x, v)`; the shared paths from `SharedGeometry` | ~300 changed | thought: G1-G6, G16, G17 |
| `shared_geometry.py` | −400, +40 | the four-way dispatch dissolves; the shared bodies move into the geometries |
| `__init__.py` | ~20 | mechanical |

Roughly 1,500 lines touched in these four files, about 60% of them docstrings and doctests. Outside them (not counted): `.variations`
in `uniform_manifold.py` (48), tests (295), docs and examples (146); `T3Variations` in tests (149) and docs+examples (88);
`MANIFOLD.frame(` in tests (77) and docs+examples (196); `.retract(` in tests (71) and docs+examples (54).

The changes that need thought, in order: G1 (the shared geometry needs the point), G14 (the rank tuples' numbering), `T3Frame.validate`
(H11-H14), G6 (the `sharing` field and the key), G2 and G3 (the shared retractions), G7 (module placement), G15 (`d = 1`).
