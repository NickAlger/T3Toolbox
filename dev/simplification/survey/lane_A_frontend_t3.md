# Lane A: the ragged tensor frontend (`tucker_tensor_train.py`, `safety.py`)

Surveyor's scope: `t3toolbox/tucker_tensor_train.py` (5,186 lines) and `t3toolbox/safety.py` (275 lines), with the
backend functions they call read where needed to classify a member. Nothing in the repo was modified. All `file:line`
citations are to `t3toolbox/tucker_tensor_train.py` unless another file is named. Usage counts are textual matches
over `t3toolbox/` (excluding this module), `tests/`, `examples/` (incl. `examples/howdoi`), `docs/` (`.py/.md/.rst`,
excluding `docs/_build`); the "lib" count therefore includes docstring cross-references in other modules, and a
count marked `*` is **ambiguous** because the method name is also defined on another frontend class (`.norm`,
`.allclose`, `.stack`, ...) or collides with a numpy name (`.concatenate`, `.copy`, `.sum`). Counts were produced by
a script (`/tmp/claude-1000/s/525195514197/scratchpad/survey/laneA/counts.py`, output `counts.tsv` beside it).

## 1. Map

**`tucker_tensor_train.py`** holds the ragged frontend of three mathematical objects:

| Object | Mathematics | Code |
|---|---|---|
| `TuckerTensorTrain` | a tensor `X ∈ ℝ^{N0×…×N(d-1)}` written as Tucker factors `Bi ∈ ℝ^{ni×Ni}` around a TT core chain `Gi ∈ ℝ^{ri×ni×r(i+1)}`; optionally a stack `C` of such tensors | frozen dataclass of two core tuples, 91 public methods/properties, 4,180 lines of which ~480 are code |
| `T3Weights` | one positive diagonal per internal edge (`d` Tucker edges, `d+1` TT bonds): the shape of the T3-SVD singular values | frozen dataclass of two vector tuples, 19 members, 68 code lines |
| `t3_absorb_weights`, `t3_weighted_norm`, `t3_weighted_inner` | `X ↦ X` with the diagonals multiplied into the cores; `‖absorb(X,W)‖`; `⟨absorb(X,Wx), absorb(Y,Wy)⟩` | three module functions, 9 code lines |

Totals (from `functions.csv`): 116 defs, **537 code lines, 3,531 docstring lines, 501 signature lines**. The
module is a frontend in the project's sense: almost every method unpacks `.data`, calls one backend function and
re-wraps. Real logic that lives *here* rather than in the backend is small: the dense-array branches of
`__add__/__mul__/inner`, the method dispatch in `t3m` (2163), `allclose` (2250), `has_numerically_minimal_ranks`'s
stack loop (779), `from_canonical`'s rank check (1630), and the weight guard (5115).

Backend modules called (one or two per family): `algebra/t3_linalg` (+, ×, inner, norm, stack-sum, t3m),
`algebra/t3_operations` (segment, concatenate, sum, weights), `algebra/t3_orthogonalization` and
`algebra/tt_orthogonalization` (gauge moves), `algebra/t3_svd` (t3svd, share, rank sweep, dense t3svd),
`algebra/ranks`, `algebra/sharing`, `algebra/t3_conversions`, `algebra/t3_constructors`, `base/corewise`,
`base/common` (save/load, jax detection), and the sampling entries `sampling/entries`, `sampling/apply`,
`sampling/probing` (each a thin entry into the sampling engine), with `sampling/packing.check_*` for argument
checks.

**`safety.py`** is the mechanism for *numerical precondition* checks: an ambient `ContextVar` holding either a
pair of tolerances (`SafetyTolerances(rtol_numpy=1e-9, rtol_jax=1e-5)`, "safe", the default) or `None`
("unsafe"); context managers `safe()`/`unsafe()`; `checks_active(*inputs)` = safe mode and not under a jax
trace; `effective_rtol` (tolerance by "does the input contain jax", `None` if unsafe) and `comparison_rtol` (same
but never `None`); `require(cond, msg)` (= `if not cond: raise ValueError(msg)`); `frames_equal` and
`frames_equal_or_skip` (array-by-array `np.allclose` of two nested tuples); a jit-trace detector
`_inside_jax_trace` that adds a module-global committed jax array and tests whether `probe + probe` is a tracer
(safety.py:170). 14 public names. The backend does not import it (checked: `backend/` mentions it only in
docstrings).

## 2. Call stacks

Layers marked **[fwd]** only forward (possibly with a structural check).

**`x.norm()`** — the HS norm.
1. `TuckerTensorTrain.norm` (2545) **[fwd]** → `t3_linalg.t3_norm(x.data, use_orthogonalization)`.
2. `t3_linalg.t3_norm` (t3_linalg.py:230): squash tails, then `t3_left_orthogonalize`, then `‖G_last‖_F`.
3. `t3_orthogonalization.t3_left_orthogonalize` (t3_orthogonalization.py:76) **[fwd-ish: composes two]** →
   `t3_down_orthogonalize_tucker_cores` (165, an `xmap` of a per-core SVD step at 144) and
   `tt_orthogonalization.tt_left_orthogonalize` (tt_orthogonalization.py:58, an `xscan` of a QR/SVD step).
4. `np.linalg.svd` / `einsum`.
Four levels; each below the frontend does something. Fine.

**`x * y`** (two T3s, Hadamard product).
1. `__mul__` (2063) **[fwd]**: `isinstance` dispatch → `self.t3m(other, method='form_then_round')`.
2. `t3m` (2163): 20 lines of argument checks, picks one of three backend functions from a dict.
3. `t3_linalg.t3m_form_then_round` (t3_linalg.py:296) **[fwd when untruncated]**: no caps → returns `t3_mult`.
4. `t3_linalg.t3_mult` (251): Kronecker of cores by `einsum`.
Three layers over a twenty-line function for the plain product.

**`x.apply(ww)`** — `z_w = ⟨X, w_0 ⊗ … ⊗ w_{d-1}⟩` (with optional jets).
1. `apply` (3603) **[fwd]**: `packing.check_vectors(ww, order, self.shape)`, then
2. `sampling/apply.t3_apply` (apply.py:39) **[fwd]**: `_require_layout(x, 'ragged', ...)`, then
3. `sampling_variables.sampling_variables('apply', x, ww, ('z',), order=order)` — the engine (other lane).
Two forwarding layers in front of the interpreter; both are argument checks.

**`t3_weighted_norm(x, W)`**.
1. `t3_weighted_norm` (5146) **[fwd]**: `_require_t3_weights_consistent` (5115, 16 lines), then
2. `t3_linalg.t3_weighted_norm` (t3_linalg.py:636) **[fwd]**: `t3_norm(t3_absorb_weights(x, W))`.
3. `t3_operations.t3_absorb_weights` (t3_operations.py:326): diagonal scalings by `einsum`; then `t3_norm` as above.
Two layers that exist to spell `absorb(x, W).norm()`.

**`x.t3svd(sharing=s)`**.
1. `t3svd` (4298): stacked-`rtol` check (4521), then a safe-mode block (4527–4534): `checks_active` →
   `effective_rtol` → `sharing.t3_sharing_residual` → `require`.
2. `t3_svd.t3svd` (t3_svd.py:~38): normalizes caps; shared path → `_t3svd_shared`; else squash tails,
   down-orthogonalize Tucker cores, right-orthogonalize TT, then a left-to-right sweep of
   `t3_down_svd_tt_core` / `t3_left_svd_tt_core` (t3_orthogonalization.py:299, 214) → `linalg.up_svd` /
   `left_svd_pair` → `linalg.truncated_svd` (linalg.py:~190), which itself raises for `rtol` on a stack.
Real work at every level below the frontend.

## 3. Findings

| id | category | one line | rough size (this module, code / total lines) | confidence |
|---|---|---|---|---|
| A1 | 3 | 12 of the 15 sampling methods (ambient / corewise transposes, corewise tangents, corewise Hessians) have no library caller; the fitting stack calls the backend directly | ~30 code / ~470 total | high |
| A2 | 3, 2iv | 10 gauge-moving methods; 2 suffice (`orthogonalize_relative_to_{tt,tucker}_core`); 2 of the 10 leave a result that fails the class's own `is_left/right_orthogonal` | ~40 code / ~610 total → ~120 | high |
| A3 | 3 | the edge-weights stack (`T3Weights` + 3 functions, and their uniform/frame twins elsewhere) has no consumer in any optimizer, geometry, or fitting code; `t3_weighted_norm/inner` are `absorb(...).norm()/inner()` | here 77 code / ~180 total; library-wide ~600 code / ~1,800 total; 1,362 test lines | high (usage), medium (library-wide size) |
| A4 | other (bug-shaped) | `T3Weights.is_consistent_with(x)` and the guard used by `t3_absorb_weights` disagree on `()`-stacked weights; three checks for one condition | ~40 code | high (verified) |
| A5 | 3 | dense-array branches in `__add__`, `__mul__`, `inner` silently densify; `__mul__` has a dead `use_jax` parameter | ~20 code | high |
| A6 | 2i, 2iv | the "Tucker factors are tied" safe-mode block is pasted 3× here (and 4× elsewhere) instead of calling the existing `has_shared_tucker_factors`; in `resize` the check exists only to support a re-tie whose purpose is one shared array object | ~30 code | medium-high |
| A7 | 1 | "reduce to minimal ranks, same tensor" (t3svd then right-to-left `rank_adjustment_sweep`) is written out 3 times across the library and has no name | ~15 code over 3 sites | high |
| A8 | 3 | one-liners and a trap among structural ops: `segment`, `concatenate`, `copy`, `sum_stack_corewise` (sums *cores*, returns a T3 that is not the sum) | ~10 code / ~210 total | high |
| A9 | 3 | overlapping rank/shape accessors: `ranks`, `structure`, `core_shapes`, `get_core_shapes`, `minimal_ranks` vs `get_minimal_ranks`, `has_minimal_ranks`, `has_numerically_minimal_ranks`, `oversampled_ranks` | ~25 code / ~330 total | high (usage), the call is judgement |
| A10 | 1 | stacked-`rtol` refusal written 4× in the frontend (`t3m`, `t3svd`, `share`, `t3svd_dense`) while `linalg.truncated_svd` already raises it | ~25 code | medium |
| A11 | other | defensive array copies in an immutable design (`copy()`, `reverse`, `t3_scale`, `t3_sum_stack` no-op) | ~10 code | medium |
| A12 | 1, 3 | `safety.py`: the tolerance is chosen by "contains jax" (a proxy for float32); the selection is written 4 ways; `frames_equal_or_skip` re-implements `checks_active`; `require` is a one-liner | ~40 code of 105; 5–7 public names | medium |
| A13 | 2i | `corewise_equal` (bitwise representation equality) on both classes | 2 code / ~15 total | low (it is a test tool; judgement) |
| A14 | 3 | `continuation_ranks`: a rank-growth heuristic with four tuning knobs, no library caller | 10 code / 117 total | medium |

### A1. Twelve sampling variants on the frontend that nothing in the library calls

*Category*: 3 (API surface).

*Where*: `probe_ambient_transpose` 3807, `apply_ambient_transpose` 3926, `entries_ambient_transpose` 3993 (all
`@staticmethod`); `probe_corewise_transpose` 3871, `apply_corewise_transpose` 4050, `entries_corewise_transpose`
4111; `{probe,apply,entries}_corewise_tangent` 4142/4183/4194; `{probe,apply,entries}_corewise_hessian`
4207/4256/4274. Plus the helpers `_sample_shape` (64) and `_check_core_directions` (73) that serve them.

*What is there*: each is `packing.check_*(...)` (+ `_check_core_directions` for the tangent/Hessian ones) and one call
to the same-named backend function, e.g. 4269–4271:

```python
packing.check_vectors(ww, order, self.shape)
_check_core_directions(core_directions)
return apply.t3_apply_corewise_hessian(self.data, ww, c, core_directions, order=order, sum_over_samples=sum_over_samples)
```

The mathematics: with `S(X)` the sampling map (entries, apply or probe) and its derivative `J` with respect to the
cores, these are `Sᵀ c` into the ambient tensor space (returned as CP factors, independent of `x` — hence static),
`Jᵀ c` (corewise transpose: gradient blocks in the cores' shapes), `J ẋ` (corewise tangent), and the second-order
term `(∂J ẋ)ᵀ c` (corewise Hessian). 3 sample kinds × 4 quantities = 12.

*Why it may be more than is needed*: none of the twelve is called by library code (every `lib` hit is a docstring
cross-reference in `uniform_tucker_tensor_train.py`); the fitting layer calls `backend/sampling` directly. Users:
tests only (test_packed_frontend.py 47 matches, test_tucker_tensor_train.py 18, test_ragged_sequences.py 13,
test_uniform_probing.py 12, oracle sweeps), examples 0, docs 0–4 per method. They carry 331 docstring lines and ~100
signature lines for ~30 code lines. Each has a uniform twin (`uniform_tucker_tensor_train.py` 900–1095), so the
surface is 24 methods.

*Options*:
- (a) Keep `entries`, `apply`, `probe` on the class; leave the twelve to the backend, which is already the
  documented home for raw-tuple users. A user who wants a gradient calls `apply.t3_apply_corewise_transpose(x.data, ww, c)`.
- (b) If a frontend path to derivatives is wanted, one method per *quantity* rather than per kind × quantity is not
  possible cleanly (entries take `index`, apply/probe take `ww`), so (a) is the simpler cut.
- (c) The ambient transposes alone could go to the backend in any case: they are frame-free functions of `(ww, c)`
  that happen to be static methods; `apply_ambient_transpose` is "`c·w0, w1, …, w(d-1)` as CP factors" (apply.py:115–138).

*What would be lost*: a discoverable frontend path to `Jᵀc` for a user writing their own optimizer on the
ragged class. Performance and stability unaffected. Tests in test_packed_frontend.py that test the frontend checks
would retarget or go.

*Size*: ~470 lines here, about the same in the uniform twin.

*Question for Nick*: is the frontend class meant to expose derivatives of the sampling maps, or are those
backend-level tools for people writing optimizers? The answer settles these 12 (and 12 uniform twins) and the
similar `T3Tangent`/`UT3Tangent` sampling methods in other lanes.

### A2. Ten gauge moves where two express the mathematics

*Category*: 3, 2iv. *Where*: 2830–3450.

*What is there*: four single-edge SVD moves (`down_svd_tucker_core`, `left_svd_tt_core`, `right_svd_tt_core`,
`up_svd_tt_core`), two "center at core i" orthogonalizations (`orthogonalize_relative_to_tucker_core`,
`orthogonalize_relative_to_tt_core`), and four partial sweeps (`down_orthogonalize_tucker_cores`,
`up_orthogonalize_tt_cores`, `left_orthogonalize_tt_cores`, `right_orthogonalize_tt_cores`). All are
one-call forwarders (40 code lines, 504 docstring lines).

*Why it may be more than is needed*: all ten return the *same tensor* in a different gauge. Mathematically there
is one user-level operation: choose an orthogonality center (a TT core or a Tucker core). Checked:
`x.orthogonalize_relative_to_tt_core(d-1)` is fully left-orthogonal and `(0)` fully right-orthogonal (snippet,
`is_left_orthogonal()` / `is_right_orthogonal()` True). By contrast `x.left_orthogonalize_tt_cores()` touches
only the TT cores, and its result **fails `is_left_orthogonal()`** (snippet: `False`), because
`t3_orthogonality_residual` (t3_orthogonalization.py:34) also checks the Tucker cores. The backend has
`t3_left_orthogonalize` / `t3_right_orthogonalize` (t3_orthogonalization.py:76/89) that do the full sweep; the
frontend does not expose them. `left/right_orthogonalize_tt_cores` take `return_variation_cores=True` "to construct
variation cores when converting to frame-variation format" (docstring 3338), but no library code calls the frontend
methods (lib 0), and with the flag they return a tuple while annotated `-> 'TuckerTensorTrain'` (3332). The four
single-edge SVDs expose four of the backend's five edge moves (`t3_down_svd_tt_core`, the one `t3svd` uses, is
missing; `t3_up_svd_tt_core`, which is exposed, has no library caller).

Usage: library 0 for all ten; tests 1–7 each; examples 1–12 (howdoi pages); docs 4–19.

*Options*: keep `orthogonalize_relative_to_tt_core(i)` and `orthogonalize_relative_to_tucker_core(i)` (or one
`orthogonalize(center=...)`); leave single-edge SVDs and partial sweeps to the backend, where `t3svd` and the
frame construction use them. `up_orthogonalize_tt_cores` is the one partial sweep with a distinct meaning (it
produces the frame-variations "up" gauge); it could stay if Nick wants the frame construction visible on the
tensor class.

*What would be lost*: one-step gauge moves with truncation (`min_rank/max_rank/rtol/atol`) on the frontend; they
remain in the backend. No performance effect.

*Size*: ~610 lines → ~120.

*Question for Nick*: should the frontend expose gauge as "where is the orthogonality center" and nothing finer?
That principle would also settle the tangent/frame classes' gauge methods in other lanes.

### A3. The edge-weights stack has no consumer

*Category*: 3. *Where*: `T3Weights` 4931–5113, `_require_t3_weights_consistent` 5115, `t3_absorb_weights` 5137,
`t3_weighted_norm` 5146, `t3_weighted_inner` 5160; twins `UT3Weights`, `T3FrameWeights`, `UT3FrameWeights`,
`fv_/ufv_/ut3_absorb_weights` etc. elsewhere.

*What it is mathematically*: one diagonal matrix per internal edge of the network (`d` Tucker edges, `d+1` TT
bonds), stored as vectors — precisely the shape of the T3-SVD singular values. `absorb(X, W)` multiplies the
diagonals into the cores; the weighted norm is `‖absorb(X, W)‖`. The motivating use (docs/weighting.md) is a
Grasedyck–Kramer metric `diag(1/σ)` on tangent coordinates, carried by `T3FrameWeights`.

*What is there*: `t3_weighted_norm` and `t3_weighted_inner` are literally absorb-then-norm/inner at both layers
(t3_linalg.py:644, 656; verified numerically). `T3Weights` methods: `reciprocal`, `sqrt` (elementwise maps),
`reverse`, `concatenate`/`kronecker` (the weights of `x+y` and `x⊙y`), `stack`/`unstack`, `allclose`,
`corewise_equal`, `has_shared_tucker_weights`, `is_consistent_with`, `from_t3svd` (= `T3Weights(*x.t3svd()[1:])`).

*Who uses it* (grep): **no optimizer, geometry, fitting module, or top-level example** consumes any weights class
or weighted norm (`backend/optimization/`, `optimizers.py`, `fitting.py`, `shared_geometry.py`, `examples/*.py`: no
hits). Library consumers are only `T3FrameWeights.from_t3weights` (frame_variations_format.py:1591) and
`t3svd_orthogonal_representations` (1638), which returns a `T3Weights`; and `T3Tangent.weighted_norm/inner`
(manifold.py:531/544), also unused by optimizers. Users are tests (test_weighted.py 499 lines,
test_uniform_weighted.py 863 lines, parts of test_sharing, test_dispatch, test_equality_semantics), howdoi pages
(docs/howdoi/weights.md, 7 howdoi examples), docs/weighting.md, docs/contributor/weighted_internals.md.

*Cost*: in this module 77 code / ~180 total lines and 4 top-level exports; library-wide (rough grep over defs
with "weight" in the name, excluding the fitting residual weight `ω`) ~150 definitions, ~620 code lines, ~1,800
total lines, plus 1,362 test lines and two docs pages. The library also has to explain that `weights` (edge) is
unrelated to the fitting layer's `weight=` (`ω`) (docs/weighting.md, the "Not to be confused" box) — a
nomenclature cost.

*Options*: (a) remove the four weights classes and their functions until an optimizer uses a metric; the
singular values remain available from `t3svd`. (b) Keep a minimum: weights are a plain `(tucker_vecs, tt_vecs)`
tuple (what `t3svd` already returns), one backend `t3_absorb_weights`, and `T3FrameWeights` only if the metric
is wired into a geometry; drop `T3Weights` as a class, `t3_weighted_norm/inner`, `reciprocal/sqrt/reverse/
concatenate/kronecker/stack/unstack/allclose/corewise_equal/has_shared_tucker_weights` (each a one-line map over
two tuples).

*What would be lost*: a documented, tested format for an idea (inverse-σ metric) that is not yet used. No
performance effect.

*Question for Nick*: is a weighted (σ-preconditioned) tangent metric a planned optimizer feature? If not, the
whole stack is a candidate; if so, the tensor-side `T3Weights` is still mostly ceremony around a tuple.

### A4. Weight consistency is checked three ways, and two of them disagree

*Category*: other (behaviour inconsistency), 1. *Where*: `T3Weights.validate` 4980; `_require_t3_weights_consistent`
5115; `T3Weights.is_consistent_with` 4995 → `t3_operations.t3_weights_consistent` (t3_operations.py:364).

*What is there*: the guard used by absorb/norm/inner accepts weights whose stack is `()` (broadcast over the
train's stack, 5131); `t3_weights_consistent` requires `w.shape == stack + (n,)` exactly (t3_operations.py:379).
Verified: for a stacked `x` (stack `(3,)`) and unstacked weights, `W.is_consistent_with(x)` is `False` while
`t3_weighted_norm(x, W)` succeeds and returns shape `(3,)`.

*Options*: one predicate in the backend, used by both the guard and `is_consistent_with` (or drop
`is_consistent_with` and let absorb raise). Moot if A3 removes the class.

*Size*: ~40 code lines → ~15. *Confidence*: high.

### A5. Dense-array branches in the arithmetic operators, and a dead parameter

*Category*: 3. *Where*: `__add__` 2049–2058, `__mul__` 2148–2155, `inner` 2528–2537; `__mul__`'s `use_jax`
parameter 2066.

*What is there*: `x + A` for a dense array `A` returns `x.to_dense() + A` (a dense array); `x * A` returns
`x.to_dense() * A`; `x.inner(A)` contracts `x.to_dense()` with `A`. `use_jax` is never read in `__mul__`'s body
(checked; it is also unreachable through the `*` operator).

*Why it may be more than is needed*: each branch is a one-liner the user writes as `x.to_dense() + A`, and doing
it implicitly hides an `∏Ni`-sized allocation behind `+`. It also makes the return type depend on the operand
(T3 or ndarray).

*Options*: keep scalar and T3 operands only; raise `TypeError` for arrays with a hint to call `to_dense()`.

*Lost*: a convenience; docstring examples in the three methods. *Size*: ~20 code lines and their examples.
*Confidence*: high (behaviour read; usage of the dense branches in tests not counted).

### A6. The tied-factors safe-mode check: pasted, and in `resize` serving object identity

*Category*: 2i / 2iv, 1. *Where*: `resize` 1295–1302 and 1307–1310; `t3svd` 4527–4534; `rank_adjustment_sweep`
4800–4807. Same block elsewhere: uniform_tucker_tensor_train.py:1193, 1269; frame_variations_format.py:1740;
optimizers.py:313.

*What is there* (4527):
```python
if sharing is not None and safety.checks_active(self.data):
    atol_check = safety.effective_rtol(self.data)
    residual = backend_sharing.t3_sharing_residual(self.data, sharing)
    safety.require(bool((residual <= atol_check).all()), '...requires the Tucker factors to be tied ...')
```
The class already has `has_shared_tucker_factors(sharing, rtol)` (862), which frame_variations_format.py:1741 uses
for the same check.

In `resize`, after zero-padding, `t3_tie_tucker_factors` re-ties the group (comment 1308: "exact on tied input
(drift-form mean returns the reference bitwise); ONE array per group"). Zero-padding numerically tied factors
leaves them numerically tied; the re-tie's effect is that the group holds one array object, and the precondition
check exists because the re-tie averages.

*Why it may be more than is needed*: for `t3svd` and `rank_adjustment_sweep` the check guards a real precondition
(grouped truncation picks one basis per group and silently discards differences), so it stays, but as one line
calling `has_shared_tucker_factors`. In `resize`, without the re-tie, resize is a per-core pad and needs no
precondition at all.

*Options*: (a) replace each block with `safety.require(... self.has_shared_tucker_factors(sharing) ...)` under
`checks_active`; (b) in `resize`, drop the re-tie and the check, so `sharing=` becomes unnecessary there.

*Lost*: (b) loses "one array per group" after resize; whether anything relies on identity (`is`) rather than
values I did not check (the `rank_adjustment_sweep` docstring at 4790 prints `z3.data[0][0] is z3.data[0][1]`,
so identity is at least advertised).

*Size*: ~30 code lines here. *Question for Nick*: is "shared" a property of the values (tied within tolerance)
or of the representation (one array per group)? The answer settles resize's re-tie and similar re-ties elsewhere.

### A7. "Reduce to minimal ranks" has no name and is written three times

*Category*: 1. *Where*: optimizers.py:71–81 (`_ragged_minimal`); frame_variations_format.py:1744–1746;
backend/optimization/uniform_fitting.py:~165–173 (`uniform_minimal`, which calls `.t3svd` and
`.rank_adjustment_sweep` methods on a frontend object from inside the backend).

*What is there*: compute minimal ranks; if different, `x.t3svd(sharing=s)[0].rank_adjustment_sweep('right_to_left',
sharing=s)`. On the frontend, a user who wants "the same tensor at minimal ranks" must learn from the
`rank_adjustment_sweep` docstring (4733–4747) that `t3svd` alone does not minimize when truncating, that a sweep
minimizes only if the input is orthogonal the opposite way, and which direction to pick. (In untruncated runs I
tried, `t3svd()` alone already gave minimal ranks; the sweep matters after truncation, as the docstring example
shows.) `'left_to_right'` is used only in tests and one howdoi example.

*Options*: one backend function `t3_to_minimal_ranks(x, sharing)` (and a method), used at the three sites;
`rank_adjustment_sweep` could then become backend-only.

*Size*: ~15 lines net; the bigger gain is one name for one idea. *Confidence*: high on the duplication.

### A8. One-liners and one trap among the structural operations

*Category*: 3. *Where*: `segment` 1027, `concatenate` 1070, `copy` 1359, `sum_stack_corewise` 2778.

- `segment(a, b)` = `TuckerTensorTrain(x.tucker_cores[a:b], x.tt_cores[a:b])` (backend adds negative-index
  handling). Mathematically a piece of the network whose boundary bonds are summed against ones vectors; not a
  sub-tensor. lib 0, tests 8, examples 15, docs 21 (counts include unrelated `.segment`; not disambiguated).
- `concatenate([x, y])` = joined core tuples; the seam-rank check duplicates the constructor's `validate`
  (913–919). When seam ranks are 1 this is the outer product `x ⊗ y`; that name would say what it is.
  `TuckerTensorTrain.concatenate`: lib 0, tests 3, examples 10, docs 14.
- `copy()` copies the arrays of an immutable frozen dataclass (count ambiguous with numpy `.copy()`).
- `sum_stack_corewise` sums the **cores** over stack axes (`corewise.corewise_stack_sum`) and returns a
  `TuckerTensorTrain` whose tensor is not the sum of the stacked tensors (snippet: `sum_stack` ranks
  `((6,6,6),(1,6,6,1))`, `sum_stack_corewise` ranks unchanged). The module itself calls a T3 holding non-tensor
  data "a trap" (79). Uses: tests 1, examples 1, docs 3.

*Options*: remove `copy` and `sum_stack_corewise`; `segment`/`concatenate` remove or rename (`outer`), judgement.
*Size*: ~10 code / ~210 total lines.

### A9. Overlapping rank and shape accessors

*Category*: 3. *Where*: `ranks` 490, `structure` 510, `get_core_shapes` 537, `core_shapes` 579,
`get_minimal_ranks` 638, `minimal_ranks` 689, `oversampled_ranks` 726, `has_minimal_ranks` 747,
`has_numerically_minimal_ranks` 779.

*What is there*: `ranks = (tucker_ranks, tt_ranks)`; `structure = (shape, tucker_ranks, tt_ranks, stack_shape)`;
`get_core_shapes` (static, 0 lib callers, 1 test) and `core_shapes` (0 lib callers, 1 test) both describe core
shapes; `get_minimal_ranks` (static, takes `sharing`) and `minimal_ranks` (property, no sharing) compute the same
thing; `has_minimal_ranks = (ranks == minimal_ranks)`; `has_numerically_minimal_ranks` = "t3svd(rtol) does not
lower the ranks", with a Python loop over the stack (806–811); `oversampled_ranks` forwards to `ranks.py`. Minimal
rank is, per the project guide, "a precondition of nothing" — these are diagnostics.

*Options*: keep `shape`, `tucker_ranks`, `tt_ranks`, `stack_shape`, `d`, `size`, `data_size`; keep one
`minimal_ranks(sharing=None)`; drop `get_core_shapes`, `core_shapes`; discuss `ranks`, `structure` (used as a
comparison key through `T3Frame.structure`), `has_*minimal_ranks`, `oversampled_ranks` (rank arithmetic that
could live only in `backend/algebra/ranks`).

*Size*: ~25 code / ~330 total. *Confidence*: high on the facts; the cut is judgement.

### A10. The stacked-`rtol` refusal, four times

*Category*: 1. *Where*: `t3m` 2213, `t3svd` 4521, `share` 4600, `t3svd_dense` 4908 (and `continuation_ranks`
4717 refuses any stack).

*What is there*: "rtol/atol truncation is not supported for stacked … (stack elements could truncate to different
ranks)". `linalg.truncated_svd` (backend/base/linalg.py:208) raises the same thing for any stacked matrix with a
tolerance.

*Why it may be more than is needed*: the constraint is real, but it is already enforced where it arises; the
frontend copies buy an earlier, friendlier message.

*Options*: drop the four copies (or keep one message in the backend that names the user-level operation).
*Lost*: message quality. *Size*: ~25 lines. *Confidence*: medium — I did not trace that every path (e.g. `share`'s
grouped SVDs) reaches `truncated_svd` with the tolerance.

### A11. Defensive copies in an immutable design

*Category*: other (1). *Where*: `copy` 1359; `reverse` copies Tucker cores (1177); backend `t3_scale` copies every
core (t3_linalg.py:177–180); `t3_sum_stack` copies on the no-op path (t3_linalg.py:133).

*Why*: the classes are frozen and jax arrays are immutable; a copy protects only against in-place mutation of a
numpy array by the user. Costs memory proportional to the data. *Options*: drop the copies; document that
arrays are shared. *Confidence*: medium (I did not search for in-place mutation in library code).

### A12. `safety.py`: tolerance by library rather than by precision; one choice written four ways

*Category*: 1, 3. *Where*: safety.py:149 (`effective_rtol`), 158 (`comparison_rtol`), 236–238 (`frames_equal`'s
inline copy of the same selection), 242–258 (`frames_equal_or_skip`, which re-implements `checks_active` and
`frames_equal`), 219 (`require`), 170 (`_inside_jax_trace`).

*What is there*: two tolerances, picked by `tree_contains_jax(inputs)`; the module docstring says why — jax
defaults to float32. `effective_rtol` and `comparison_rtol` differ only in returning `None` vs the default in
unsafe mode. Public names: 14. Library use: `checks_active` 22 sites, `effective_rtol` 19, `require` 26,
`comparison_rtol` 26, `frames_equal_or_skip` 7, `frames_equal` 1 (docstring), `is_tracing` 1 (docstring),
`current_safety`/`set_default_safety`/`SafetyTolerances`/`DEFAULT_RTOL_*`/`safe` 0 (tests, examples, docs only).

*Why it may be more than is needed*: the property that matters is the float precision. A jax array under
`jax_enable_x64` gets the float32 tolerance; a float32 numpy array gets the float64 one. A tolerance from the
dtype (e.g. `sqrt(eps)` or a fixed multiple of `eps`) would remove the pair, `SafetyTolerances`,
`set_default_safety`'s validation, and the four selections.

*Options*: public surface `safe()/unsafe()`, `checks_active(*inputs)`, `check_tolerance(*inputs)`; `require` inline;
`frames_equal_or_skip` = `not checks_active(...) or frames_equal(...)`.

*Lost*: the ability to set a custom tolerance per library (`safe(rtol_numpy=..., rtol_jax=...)`; used in 1 test).
*Size*: ~40 of 105 code lines. *Confidence*: medium (design judgement; the jit-trace probe I left alone — it handles
closed-over concrete arrays, a real case).

*Question for Nick*: should check tolerances follow dtype rather than backend?

### A13. `corewise_equal` (bitwise representation equality)

*Category*: 2i. *Where*: 2275, 5072 (and on every frontend class via `ExplicitEquality`, common.py:540).
One line each. Tests use `corewise_equal` 47 times (all classes; ambiguous by class). It is a test tool (does an
operation return its input unchanged?), and the `ExplicitEquality` design that refuses `==` is reasonable. Flagged
only because Nick has said bitwise equality is not a goal: if no library code needs it, it could move to test
helpers. *Confidence*: low; not a priority.

### A14. `continuation_ranks`

*Category*: 3. *Where*: 4610. `t3svd` + `ranks.compute_continuation_ranks` with `tau`, `n_chunk`, `kappa_guard`,
`max_grow`. Library callers 0; tests 4; examples 7; docs 22 (docs/rank_continuation.md). A rank-growth heuristic
for continuation methods; it may belong in the research repo or with the optimizers rather than on the tensor
class. *Confidence*: medium (usage); the call is Nick's.

## Families that could be one framework

| Family | Members | What differs mathematically | Smaller set that does the same |
|---|---|---|---|
| Sampling | `entries`, `apply`, `probe` × {plain, `_ambient_transpose`, `_corewise_transpose`, `_corewise_tangent`, `_corewise_hessian`} = 15 | the sample kind (index / rank-1 contraction / rank-1 contraction with one mode left open) × the quantity (`S(X)`, `Sᵀc`, `Jᵀc`, `Jẋ`, second-order term). Jets (`order=`) are a parameter, not extra methods. | `entries`, `apply`, `probe` on the class; the 12 derivative/transposes in the backend, where the engine already unifies them (A1). |
| Gauge | 4 single-edge SVDs, 2 "center at core", 4 partial sweeps = 10 | where the orthogonality center sits; whether a step truncates | `orthogonalize_relative_to_tt_core(i)`, `orthogonalize_relative_to_tucker_core(i)` (A2); truncation is `t3svd`. |
| Norm / inner | `norm`, `inner`, `t3_weighted_norm`, `t3_weighted_inner`, `allclose`; (corewise norms live on tangents, other lane) | weighted = unweighted after `absorb` | `norm`, `inner`, `allclose` (+ `absorb` if weights stay) (A3). |
| Stack | `stack`, `unstack`, `sum_stack`, `sum_stack_corewise`; mode-joining `segment`, `concatenate` | stack/unstack are layout; `sum_stack` is `Σ_c X_c` (ranks grow ×|S|); `sum_stack_corewise` is not a tensor operation | `stack`, `unstack`, `sum_stack` (A8). |
| Rank reduction | `t3svd`, `share`, `rank_adjustment_sweep`, `continuation_ranks`, `t3svd_dense`, `t3m(max_*_ranks)` | truncate (t3svd), enter shared format (share), lossless minimize (sweep), grow (continuation), from dense | `t3svd`, `share`, one "to minimal ranks" (A7), `t3svd_dense` (perhaps renamed `from_dense`); `continuation_ranks` discuss (A14). |
| Constructors | `__init__`, `zeros`, `ones`, `randn`, `from_canonical`, `from_tensor_train`, `from_vector`, `t3svd_dense`, `load`, `stack`, `concatenate` | the input format | all earn their keep except `ones` (rank-1 all-ones; also used internally by `t3_plus_scalar`) and `concatenate` (A8), both judgement. `zeros` validates rank-tuple lengths (1511–1521) but `randn` does not; that is a matcher-arc item. |
| Save / load | `save`, `load` | — | fine: two forwarders to `common.save/load_core_families`; `load(use_jax=)` is `.to_jax()` afterwards. |
| Conversion | `to_dense`, `to_tensor_train`/`from_tensor_train`, `to_vector`/`from_vector`, `to_jax`/`to_numpy`/`contains_jax` | the target format | all reasonable; `contains_jax` is `common.tree_contains_jax(x.data)`. |
| Weights | `T3Weights` (19 members), 3 functions | see A3 | a tuple of vectors + `absorb`, or nothing. |

## The weights classes (detail for item 3 of the brief)

What they are, cost and users are in A3, A4. In one line: `T3Weights` is the pair of tuples `t3svd` returns,
given a class, 19 members and three module functions; two of the functions are `absorb` followed by `norm`/`inner`;
nothing in the optimizers or geometries reads any of it; tests and howdoi pages are its users.

## Validation and safety

**How `__post_init__` validates.** `TuckerTensorTrain.__post_init__` (949) calls `validate` (891), 48 code lines of
pure shape checks: equal lengths, ≥1 core, core ndim, TT-rank chain consistency, Tucker rank = TT middle index,
equal stack shapes. `T3Weights.validate` (4980) is 9 lines of the same kind. Construction therefore runs on every
wrap, including every method return; this is structural and always on (not governed by `safety`). Shape-validation
volume in the module: roughly 190 code lines of 537 are argument or shape checks (`validate` 48, `t3m` 20,
`__add__` 13, `inner` 13, `zeros` 12, `from_canonical` 12, the four stacked-`rtol` checks ~25, weights guard 16,
`_check_core_directions` 11, sampling `check_*` calls 15, ...). That volume belongs to the matcher arc.

**Beyond shapes.**
- `_check_core_directions` (73) is a *type* guard: it refuses a `TuckerTensorTrain` as a direction in the cores,
  because `+` on a T3 is tensor addition, not core addition. This is a real trap and the guard is cheap; it is the
  same trap `sum_stack_corewise` walks into (A8).
- Three safe-mode precondition checks on tied factors (A6), one of which (`resize`) exists to support a re-tie.
- `allclose` (2250) and `T3Weights.allclose` (5049) take their default tolerance from `safety.comparison_rtol`.
- No orthogonality, gauge, or same-frame checks live in this module; those are in `manifold.py` (other lane).

**How much frontend code exists only for safe mode (this module).** ~24 code lines (the three tied-factor blocks)
plus two `comparison_rtol` defaults. Library-wide there are 22 `checks_active` sites (manifold.py, uniform_manifold.py,
shared_geometry.py, fitting.py, optimizers.py, frame_variations_format.py, uniform_tucker_tensor_train.py); not
measured further here.

**`safety.py` itself** is 105 code lines for a small idea (an on/off switch, a tolerance, a trace test); see A12.
What earns its place: the context variable (scoped, thread-safe on/off), `checks_active` (one place that knows
"unsafe or tracing → skip"), and the jit-trace probe (handles closed-over concrete arrays, which inspecting the
arguments misses).

## 4. What is right and should stay

- **The frontend/backend split as practised here.** Most methods are honest one-call forwarders over backend
  functions on plain tuples; a raw-tuple user can do everything. The forwarding layer is thin (A1, A2 are about
  how many entries there are, not about the layer).
- **The arithmetic as tensor arithmetic.** `+`, scalar `*`, `-`, `inner`, `norm`, `sum`, `sum_stack` mean what they
  mean on the dense tensor, with the doctested identity `(x+y).to_dense() == x.to_dense()+y.to_dense()`. This is
  what makes `_check_core_directions` necessary and right.
- **`t3m` with three methods.** Three genuinely different algorithms for a truncated Hadamard product (form then
  round, fused in-place sweep, swap with oversampling), one entry with a `method=` switch. The 20 lines of
  argument checks are matcher-arc material, not a design problem.
- **`norm`/`inner` orthogonalize first** (`use_orthogonalization=True`): a stability choice with a reason.
- **`t3svd`, `share`, `rank_adjustment_sweep`** are distinct mathematical operations with real backend logic.
- **`ExplicitEquality`** (refusing `==`, offering `allclose` and `corewise_equal`) is a principled answer to "what
  does equality of an implicit representation mean"; its cost is small.
- **jax pytree registration** (5177–5187): four lines that let `jit`/`grad` see the classes.
- **`safety`'s context variable and `checks_active`** (above).

## 5. Themes

1. **One frontend method per backend function** is the de facto rule, and it is what inflates the surface: every
   backend entry (12 sampling derivatives, 10 gauge moves, weights algebra) got a method with a full docstring,
   whether or not a frontend user needs it. A principle that would settle these together: *the frontend class
   offers the operations a user of the tensor needs; tools for people building optimizers live in the backend,
   which is already documented as complete.*
2. **Gauge is exposed at the level of mechanism, not meaning.** The user-level notion is "the same tensor, with the
   orthogonality center here"; the class exposes every sweep and edge SVD that implements it, and two of them
   leave the object in a state the class's own predicate calls non-orthogonal.
3. **"Weighted X" = "X after absorb".** Where an operation factors through another, the composition is a one-liner
   and a separate function adds names without adding mathematics (`t3_weighted_norm/inner`, and their twins).
4. **The same check written at several levels.** Stacked-`rtol` (frontend ×4 + linalg), tied factors (inline
   residual ×7 + an existing predicate), weight consistency (×3, two disagreeing). Where the lowest level already
   raises, the copies above it are messages, not safety.
5. **Representation goals leaking into operations** (2i/2iv): the `resize` re-tie for one-array-per-group, defensive
   copies, bitwise `corewise_equal`. Each is small; together they are the residue of caring about the stored data
   rather than the tensor.

## 6. Not determined

- Whether anything relies on tied groups being *one array object* (`is`) rather than equal values (A6). Needs a
  search of `backend/algebra/sharing.py` and its callers for identity tests.
- Whether every stacked-`rtol` path reaches `linalg.truncated_svd` (A10), especially `share`'s grouped SVDs.
- Library-wide weights size (A3) is a grep over names containing "weight"; a precise number needs a per-module
  read (the uniform and frame lanes).
- Whether the dense-array operator branches (A5) are exercised by tests (not counted).
- Whether any library code mutates arrays in place, which would justify the copies (A11).
- Counts marked `*` in the table are ambiguous by class.

## Appendix: every public member

Class key: (a) mathematical operation with real logic here or in the backend function; (b) thin forwarder to one
backend function; (c) one-liner a user could write from other public members; (d) alias or near-duplicate;
(e) compatibility/history; (f) structure/accessor. Code = non-blank, non-comment body lines after the docstring
(`functions.csv`). Uses = lib/tests/examples/docs textual counts (see the note at the top; `*` = ambiguous name).
"A*n*" refers to the findings above. Recommendations are tentative. No member was classed (e): nothing in this module is kept only for compatibility; the history residue is in A6 and A11.

| member | line | code | uses lib/tests/ex/docs | class | what it is / one-liner | tentative |
|---|---|---|---|---|---|---|
| `T.data` | 371 | 1 | 783/2051/150/254* | f | (tucker_cores, tt_cores) | keep |
| `T.__repr__` | 386 | 3 | 0/0/0/0* | f |  | keep |
| `T.d` | 392 | 1 | 141/83/6/10* | f | len(tucker_cores) | keep |
| `T.stack_shape` | 413 | 1 | 161/135/46/93* | f |  | keep |
| `T.shape` | 443 | 1 | 1721/1916/296/373* | f |  | keep |
| `T.tucker_ranks` | 459 | 1 | 16/136/90/117* | f |  | keep |
| `T.tt_ranks` | 475 | 2 | 15/127/105/139* | f |  | keep |
| `T.ranks` | 490 | 1 | 15/24/65/109 | d | = (x.tucker_ranks, x.tt_ranks) | discuss (convenient for `==` against minimal_ranks) |
| `T.structure` | 510 | 1 | 5/12/12/22* | d | = (shape, tucker_ranks, tt_ranks, stack_shape) | discuss (used as a key by T3Tangent stacking via T3Frame.structure) |
| `T.get_core_shapes` | 537 | 3 | 0/1/0/0 | b,c | -> t3_operations.t3_core_shapes; 0 lib callers | remove |
| `T.core_shapes` | 579 | 4 | 0/1/4/9 | c | tuple(B.shape[len(C):] for B in ...); 0 lib callers | remove |
| `T.size` | 606 | 1 | 8/48/22/32* | f | prod(shape) | keep |
| `T.data_size` | 622 | 1 | 2/7/14/38* | f | number of stored floats | keep |
| `T.get_minimal_ranks` | 638 | 1 | 5/5/3/14 | b | -> ranks.compute_minimal_ranks (static, with sharing) | merge with minimal_ranks (one form taking sharing) |
| `T.minimal_ranks` | 689 | 4 | 6/5/9/21* | d | = get_minimal_ranks(shape, ranks) without sharing | merge into get_minimal_ranks or vice versa |
| `T.oversampled_ranks` | 726 | 1 | 14/30/4/15* | b | -> ranks.oversampled_ranks | discuss (rank arithmetic, belongs with ranks module) |
| `T.has_minimal_ranks` | 747 | 1 | 13/39/17/41* | c | x.ranks == x.minimal_ranks | remove or keep as diagnostic (discuss) |
| `T.has_numerically_minimal_ranks` | 779 | 10 | 8/11/1/11* | c | x.t3svd(rtol=)[0].ranks == x.ranks (plus a Python loop over the stack) | discuss |
| `T.is_left_orthogonal` | 815 | 1 | 1/20/14/22* | b | -> t3_orthogonality_residual(.., "left") <= atol | keep (gauge diagnostic) |
| `T.is_right_orthogonal` | 849 | 1 | 1/13/10/17* | b | -> t3_orthogonality_residual(.., "right") <= atol | keep, or one method with side= |
| `T.has_shared_tucker_factors` | 862 | 1 | 7/34/11/24* | b | -> sharing.t3_tucker_factors_shared | keep (sharing precondition check) |
| `T.validate` | 891 | 48 | 19/26/0/3* | f | shape validation, 48 code lines | matcher arc |
| `T.__post_init__` | 949 | 1 | 0/0/0/0* | f | calls validate | keep |
| `T.to_dense` | 956 | 3 | 58/803/449/528* | b | -> t3_conversions.t3_to_dense | keep |
| `T.segment` | 1027 | 1 | 0/8/15/21 | c | TuckerTensorTrain(x.tucker_cores[a:b], x.tt_cores[a:b]) | remove |
| `T.concatenate` | 1070 | 1 | 168/68/22/43* | c | TuckerTensorTrain(sum of core tuples); seam check is already in validate | remove or discuss (outer product x⊗y when seam ranks are 1) |
| `T.squash_tails` | 1113 | 1 | 0/6/10/39* | b | -> t3_squash_tails (contract r0, rd with ones) | keep or discuss (inputs with r0,rd≠1 are themselves a convention) |
| `T.reverse` | 1146 | 3 | 9/38/9/50* | a | reverse mode order; copies Tucker cores needlessly | keep |
| `T.unscale_coordinates` | 1181 | 2 | 7/23/0/0* | b | -> data_preparation.t3_unscale_coordinates (+check) | keep (fitting recipe uses it) |
| `T.resize` | 1243 | 15 | 6/58/26/41 | a | zero-pad/truncate cores; sharing re-tie + safe-mode tied check | keep; drop the re-tie/safe check (discuss) |
| `T.to_jax` | 1314 | 4 | 13/85/16/25* | f | tree map to jnp | keep |
| `T.to_numpy` | 1331 | 4 | 6/17/1/5* | f | tree map to np | keep |
| `T.contains_jax` | 1349 | 1 | 15/17/10/18* | f | -> tree_contains_jax | discuss (common.tree_contains_jax(x.data)) |
| `T.copy` | 1359 | 4 | 27/79/8/12* | c | copies arrays of an immutable object | remove |
| `T.unstack` | 1376 | 5 | 19/24/14/28* | b | -> t3_unstack + re-wrap | keep |
| `T.stack` | 1413 | 7 | 112/205/28/64* | b | -> t3_stack | keep |
| `T.zeros` | 1462 | 16 | 163/377/23/33* | b | -> t3_constructors.t3_zeros (+ length checks) | keep |
| `T.ones` | 1528 | 3 | 236/529/2/16* | b | -> t3_ones (rank-1 all-ones tensor) | discuss (zeros(..)+1 or used by plus_scalar only) |
| `T.randn` | 1574 | 3 | 383/1407/435/613* | b | -> t3_corewise_randn | keep |
| `T.from_canonical` | 1630 | 16 | 0/9/10/21 | a | CP -> T3 (+ rank check) | keep |
| `T.from_tensor_train` | 1697 | 1 | 0/1/11/23 | b | -> t3_from_tensor_train | keep |
| `T.to_tensor_train` | 1731 | 1 | 0/1/7/20 | b | -> t3_to_tensor_train | keep |
| `T.to_vector` | 1763 | 1 | 3/11/37/48* | b | -> t3_to_vector (flatten cores) | keep |
| `T.from_vector` | 1791 | 3 | 1/7/14/29* | b | -> t3_from_vector | keep |
| `T.save` | 1845 | 1 | 1/6/12/52* | b | -> common.save_core_families | keep |
| `T.load` | 1890 | 3 | 4/10/14/38* | b | -> common.load_core_families | keep |
| `T.__add__` | 1947 | 25 | 0/0/0/15* | a | tensor sum (block cores); also scalar (ranks+1) and dense-array branch | keep; drop dense-array branch |
| `T.__mul__` | 2063 | 12 | 1/0/0/14* | a | scalar scale; T3*T3 -> t3m(form_then_round); dense-array branch; unused use_jax param | keep; drop dense branch and use_jax |
| `T.t3m` | 2163 | 27 | 0/25/1/8 | a | Hadamard product, 3 methods, truncation | keep |
| `T.__truediv__` | 2239 | 4 | 2/0/0/6* | c | self * (1/s) | keep (operator) |
| `T.allclose` | 2250 | 8 | 224/342/420/504* | a | ||x-y|| <= atol + rtol max(||x||,||y||) | keep |
| `T.corewise_equal` | 2275 | 1 | 25/39/45/75* | b | -> corewise.corewise_equal (bitwise) | discuss (2i) |
| `T.__neg__` | 2285 | 1 | 0/0/0/6* | c | self * -1 | keep (operator) |
| `T.__sub__` | 2318 | 1 | 0/0/0/10* | c | self + (-other) | keep (operator) |
| `T.inner` | 2406 | 30 | 32/80/32/103* | a | HS inner product; dense-array branch | keep; drop dense branch |
| `T.norm` | 2545 | 3 | 73/387/247/290* | b | -> t3_linalg.t3_norm | keep |
| `T.sum` | 2607 | 4 | 196/356/143/157* | b | -> t3_operations.t3_sum (contract modes with ones) | keep |
| `T.sum_stack` | 2704 | 1 | 0/19/5/14* | b | -> t3_linalg.t3_sum_stack (tensor sum over stack; ranks multiply by |S|) | keep |
| `T.sum_stack_corewise` | 2778 | 1 | 0/1/1/3 | b,d | -> corewise.corewise_stack_sum: sums CORES, not tensors; result is a T3 whose meaning is not the sum | remove |
| `T.down_svd_tucker_core` | 2830 | 4 | 0/2/6/10 | b | -> t3_down_svd_tucker_core (one edge SVD) | discuss: backend only |
| `T.left_svd_tt_core` | 2902 | 4 | 0/2/1/4 | b | -> t3_left_svd_tt_core | discuss: backend only |
| `T.right_svd_tt_core` | 2973 | 4 | 0/2/1/4 | b | -> t3_right_svd_tt_core | discuss: backend only |
| `T.up_svd_tt_core` | 3044 | 4 | 0/2/1/4 | b | -> t3_up_svd_tt_core (no library caller of the backend fn) | discuss: backend only |
| `T.orthogonalize_relative_to_tucker_core` | 3111 | 3 | 0/1/3/8 | b | -> backend same name (gauge with center at Tucker core i) | keep |
| `T.orthogonalize_relative_to_tt_core` | 3169 | 3 | 0/1/8/13 | b | -> backend same name (center at TT core i; i=d-1 is full left-orth, i=0 full right-orth) | keep |
| `T.down_orthogonalize_tucker_cores` | 3231 | 1 | 0/7/12/19* | b | -> t3_down_orthogonalize_tucker_cores | discuss |
| `T.up_orthogonalize_tt_cores` | 3279 | 3 | 0/1/1/6* | b | -> t3_up_orthogonalize_tt_cores | discuss |
| `T.left_orthogonalize_tt_cores` | 3329 | 7 | 0/2/8/14* | b | -> tt_left_orthogonalize; TT cores only (result fails is_left_orthogonal); flag return_variation_cores serves no frontend caller | remove (= orthogonalize_relative_to_tt_core(d-1) for the full gauge) |
| `T.right_orthogonalize_tt_cores` | 3391 | 7 | 0/5/5/10* | b | -> tt_right_orthogonalize; same | remove (= orthogonalize_relative_to_tt_core(0)) |
| `T.entries` | 3456 | 2 | 38/104/5/41* | b | check_index -> entries.t3_entries -> engine | keep |
| `T.apply` | 3603 | 2 | 44/119/21/15* | b | check_vectors -> apply.t3_apply -> engine | keep |
| `T.probe` | 3699 | 2 | 33/114/19/16* | b | check_vectors -> probing.t3_probe -> engine | keep |
| `T.probe_ambient_transpose` | 3807 | 2 | 0/10/0/0 | b | static; -> t3_probe_ambient_transpose (CP factors) | remove from frontend (backend stays) |
| `T.probe_corewise_transpose` | 3871 | 3 | 2/25/0/1* | b | -> t3_probe_corewise_transpose | discuss (A1) |
| `T.apply_ambient_transpose` | 3926 | 2 | 0/6/0/2 | b | static; -> t3_apply_ambient_transpose (CP factors of sum_w c_w ⊗ w_i) | remove from frontend |
| `T.entries_ambient_transpose` | 3993 | 2 | 0/13/0/0 | b | static; -> t3_entries_ambient_transpose | remove from frontend |
| `T.apply_corewise_transpose` | 4050 | 3 | 5/20/0/4* | b | -> t3_apply_corewise_transpose | discuss (A1) |
| `T.entries_corewise_transpose` | 4111 | 2 | 2/27/0/0* | b | -> t3_entries_corewise_transpose | discuss (A1) |
| `T.probe_corewise_tangent` | 4142 | 3 | 2/7/0/0* | b | -> t3_probe_corewise_tangent | discuss (A1) |
| `T.apply_corewise_tangent` | 4183 | 3 | 2/3/0/0* | b | -> t3_apply_corewise_tangent | discuss (A1) |
| `T.entries_corewise_tangent` | 4194 | 3 | 2/11/0/0* | b | -> t3_entries_corewise_tangent | discuss (A1) |
| `T.probe_corewise_hessian` | 4207 | 4 | 3/8/0/0* | b | -> t3_probe_corewise_hessian | discuss (A1) |
| `T.apply_corewise_hessian` | 4256 | 4 | 3/5/0/0* | b | -> t3_apply_corewise_hessian | discuss (A1) |
| `T.entries_corewise_hessian` | 4274 | 4 | 3/13/0/0* | b | -> t3_entries_corewise_hessian | discuss (A1) |
| `T.t3svd` | 4298 | 20 | 19/116/87/168* | a | -> t3_svd.t3svd (+ stacked-rtol check, safe-mode tied check) | keep |
| `T.share` | 4543 | 9 | 4/34/13/27 | b | -> t3_share_tucker_factors (+ stacked-rtol check) | keep |
| `T.continuation_ranks` | 4610 | 10 | 0/4/7/22 | a | t3svd + ranks.compute_continuation_ranks | discuss (rank-growth heuristic; 0 lib callers) |
| `T.rank_adjustment_sweep` | 4728 | 10 | 6/30/9/32* | b | -> t3_rank_adjustment_sweep (+ safe-mode tied check) | keep, or fold into a "to minimal ranks" op (A7) |
| `T.t3svd_dense` | 4812 | 14 | 2/12/32/48 | b | static; dense -> T3 (+ stacked-rtol check) | keep (rename discuss: from_dense) |
| `W.data` | 4961 | 1 | 783/2051/150/254* | f |  | keep if class kept |
| `W.d` | 4965 | 1 | 141/83/6/10* | f |  | keep if class kept |
| `W.tucker_ranks` | 4969 | 1 | 16/136/90/117* | f |  | keep if class kept |
| `W.tt_ranks` | 4973 | 1 | 15/127/105/139* | f |  | keep if class kept |
| `W.stack_shape` | 4977 | 1 | 161/135/46/93* | f |  | keep if class kept |
| `W.validate` | 4980 | 9 | 19/26/0/3* | f | shape validation | matcher arc |
| `W.__post_init__` | 4992 | 1 | 0/0/0/0* | f |  |  |
| `W.is_consistent_with` | 4995 | 1 | 6/23/9/23* | b | -> t3_weights_consistent; disagrees with the guard in absorb (A3) | merge with the guard |
| `W.has_shared_tucker_weights` | 4999 | 1 | 3/11/0/3* | b | -> sharing.t3_tucker_weights_shared | remove (tests only) |
| `W.reciprocal` | 5034 | 2 | 8/15/3/23* | c | map 1/w over the vectors | discuss (A3) |
| `W.sqrt` | 5039 | 3 | 51/111/37/29* | c | map sqrt over the vectors | discuss (A3) |
| `W.reverse` | 5045 | 1 | 9/38/9/50* | c | reverse both tuples | discuss (A3) |
| `W.allclose` | 5049 | 11 | 224/342/420/504* | a | corewise norm comparison | discuss (A3) |
| `W.corewise_equal` | 5072 | 1 | 25/39/45/75* | b | bitwise | discuss (2i) |
| `W.concatenate` | 5079 | 1 | 168/68/22/43* | b | -> t3_concatenate_weights (weights of x+y) | discuss (A3) |
| `W.kronecker` | 5083 | 1 | 0/10/1/16* | b | -> t3_kronecker_weights (weights of x⊙y) | discuss (A3) |
| `W.unstack` | 5088 | 2 | 19/24/14/28* | b | -> stacking | discuss (A3) |
| `W.stack` | 5094 | 2 | 112/205/28/64* | b | -> stacking | discuss (A3) |
| `W.from_t3svd` | 5100 | 2 | 9/17/0/5 | c | T3Weights(*x.t3svd(**kw)[1:]) | discuss (A3) |
| `t3_absorb_weights` | 5137 | 2 | 11/14/14/32 | b | guard -> t3_operations.t3_absorb_weights | keep if weights kept |
| `t3_weighted_norm` | 5146 | 3 | 7/9/14/30 | c | t3_absorb_weights(x, W).norm() | remove |
| `t3_weighted_inner` | 5160 | 4 | 7/5/3/15 | c | t3_absorb_weights(x,Wx).inner(t3_absorb_weights(y,Wy)) | remove |
