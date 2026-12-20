# R9: sharing, rank arithmetic and stacking

Files: `t3toolbox/backend/algebra/ranks.py` (758 lines), `t3toolbox/backend/algebra/sharing.py` (1,220),
`t3toolbox/backend/algebra/stacking.py` (530), `t3toolbox/shared_geometry.py` (439). Paths below are relative
to `t3toolbox/`. Every claim rests on code read at the cited line. Four of the rewrite sketches below were run
against the current code. The script is `/tmp/claude-1000/s/525195514197/scratchpad/survey2/r9/check_sketches.py`,
and the results are quoted where each sketch appears.

**Short version.** The rank arithmetic is close to its mathematics. Most of what it adds is two input forms
and a shared/unshared `if` that, for minimal ranks, is not a real fork: the shared branch with singleton groups
*is* the unshared branch (checked on 8,000 random structures). The continuation rule is recognisable, but it
is spread over three calls to useless-rank removal, a helper that encodes edges as `(kappa, kind, index)`, and
a fallback. Written around "edges", it fits on one screen (checked identical on 24,000 cases). In `sharing.py`
the mathematics is sound and mostly contiguous. What makes it hard is that one partition is held in four forms
with seven converters, that a small set of loops is written three to seven times, and that the tied projection
is computed as a solve followed by a redistribution instead of as the projector `U diag(keep) Uᵀ`. `stacking.py`
is a general tree stacker whose rule for telling a leaf from a branch ("not a Python sequence") is wrong for
the library's own `.data` tuples. About 150 lines across the uniform layer exist only to steer around that rule.

---

## 1. Operations

Openings = other library definitions a reader must open, leaving out `contract`, `get_backend`, numpy. Depth =
the longest chain below the entry.

| Operation | Mathematics | Entry | Openings / depth | Verdict |
|---|---|---|---|---|
| Normalize a rank cap | `None` → no cap; `k` → `(k,…,k)`; a sequence, length-checked | `backend/algebra/ranks.py:32` | 0 / 0 | reads as the mathematics |
| Minimal (structural) ranks | largest `(n, r)` below the input with `nᵢ ≤ Nᵢ`, `nᵢ ≤ rᵢrᵢ₊₁`, `rᵢ ≤ nᵢrᵢ₊₁`, `rᵢ₊₁ ≤ rᵢnᵢ`, `r₀ = r_d = 1`. Shared: `n_g ≤ Σ_{i∈g} min(N, rᵢrᵢ₊₁)` | `ranks.py:53` | 3 (`validate_sharing`, `_groups_from_labels`, `nontrivial_groups`) / 2 | followable with effort: the rule is buried among two input forms, `use_jax`, two branches and a validation loop |
| Oversampled ranks | `max(input, minimal(n+p, (1, r₁+p, …, r_{d-1}+p, 1)))` | `ranks.py:178` | 4 / 3 | the sequence branch reads as the mathematics. The array branch repeats the validation in a second dialect |
| Edge condition numbers | `κₑ = σ₁/σ_last` per edge. An all-zero edge gives 1, a rank-deficient edge gives ∞ | `ranks.py:301` | 1 / 1 | reads as the mathematics |
| Rank continuation (paper §5.4.1) | grow edge `e` by `c` if `κₑ < κ_max/τ` and `κₑ < κ_guard`, then useless-rank removal. Variants: `max_grow`, fallback, sharing | `ranks.py:366` | 7 / 4 | followable with effort (case 2) |
| Raw sweep ranks (ranks `t3svd` returns under caps) | unshared: `nᵢ ← min(nᵢ, rᵢrᵢ₊₁, capᵢ)`, `rᵢ₊₁ ← min(rᵢnᵢ, rᵢ₊₁, capᵢ₊₁)` after orthogonalization. Grouped: a four-phase recurrence | `ranks.py:525` | 3 / 2 | followable with effort: two different algorithms behind one `if` (this mirrors `t3svd`'s own two algorithms, `t3_svd.py:92-97`) |
| Ranks of the four stores of the orthogonal representation | `downᵢ = min(nᵢ,Nᵢ)`; `leftᵢ₊₁ = min(leftᵢ·downᵢ, rᵢ₊₁)`; `rightᵢ = min(leftᵢ, downᵢ·rightᵢ₊₁)`; `upᵢ = min(downᵢ, leftᵢ·rightᵢ₊₁)` | `ranks.py:611` | 0 / 0 | reads as the mathematics: docstring steps 1–4 are code lines 663–674 |
| Manifold dimension | `Σᵢ rᵢnᵢrᵢ₊₁ − Σ_{i=1}^{d−1} rᵢ² + Σ_g n_g(N_g − n_g)` at minimal ranks | `ranks.py:680` | 4 / 3 | reads as the mathematics (§5) |
| Frame has minimal ranks | left = right, down = up, and (down, left) = minimal | `ranks.py:729` | 4 / 3 | reads as the mathematics |
| Validate a partition | labels → groups (each sorted, ordered by first mode), equal mode sizes within a group | `backend/algebra/sharing.py:70` | 1 / 1 | reads as the mathematics |
| Tied residual of a point | `max_g max_{i∈g} ‖Bᵢ − B_{g₀}‖ / ‖B_{g₀}‖` per stack element | `sharing.py:205` | 3 / 2 | reads as the mathematics, but written three times (case 4) |
| Tie a point by group mean | `B_g ← (1/k) Σ_{i∈g} Bᵢ`, one array per group | `sharing.py:306` | 3 / 2 | reads as the mathematics. The "drift form" costs a comment (case 4) |
| Group spectrum, the companion `SharedFrameData` | `M_g = [S_{i₁}ᵀ; …; S_{i_k}ᵀ]`, `M_g = U diag(s_g) Vᵀ`, `S_iᵀ = ⟨U_i, H_i⟩` | `sharing.py:485` | 5 / 3 (`fv_center_factors` and the zipper) | followable with effort: the mathematics of `S_i` lives in `fv_operations` |
| Tied projection, manifold metric | `[V_i]_{i∈g} ← M_g M_g⁺ [V_i]_{i∈g}` | `sharing.py:574` | 4 / 2 | hard to follow (case 3) |
| Tied projection, corewise metric | `V_i ← (1/k) Σ_{j∈g} V_j` | `sharing.py:811` | 1 / 1 | reads as the mathematics |
| Tied ambient direction | `Ḋ_g = M_g⁺ [V_i]` | `sharing.py:708` | 3 / 2 | followable |
| Tied lift (exact Hessian) | `Ḃ_g = V (s/(s²+ε²)) Uᵀ [V_i]`, filter clipped | `sharing.py:728` | 4 / 3 | followable with effort; the docstring carries the mathematics well |
| Tied tangent residual | `‖Π_sh V − V‖ / ‖V‖` | `sharing.py:846` | 5 / 3 | reads as the mathematics |
| Grouped truncation (outside the lane, central to it) | TT-round, collect centers, one truncated SVD of `[W2_{i₁} | … | W2_{i_k}]` per group, left-reorthogonalize | `backend/algebra/t3_svd.py:147` | — | followable; the phases are the paper's Algorithm 1 |
| Shared geometry: `project`, `retract` | `Π_sh ∘ Π`; manifold: tied embedding then grouped `t3svd`; corewise: `x + mean(v)` | `shared_geometry.py:223`, `:282` | 12 / 6 and 21 / 7 (`entry_fragmentation.csv`) | hard to follow (case 5) |
| Stack T3s | a grid of like T3s → one T3 with `stack_shape` = grid shape | `tucker_tensor_train.py:1413` → `backend/algebra/t3_operations.py:213` → `stacking.py:155` | 6 / 4 | hard to follow for what it does (case 1) |
| Stack uniform T3s | same; `shape` shared, masks stay on the host | `uniform_tucker_tensor_train.py:1288` → `backend/algebra/ut3_operations.py:150` | 9 / 5 | hard to follow (case 1) |

---

## 2. Helpers

Class: M a mathematical unit, F a fragment, P plumbing, V validation, D a duplicate, X dead. "Name" says whether
the name tells a mathematician what the helper is (test 4).

| Helper | Where | Lines | Callers | What it does | Class | Name |
|---|---|---|---|---|---|---|
| `_edge_condition_number` | `ranks.py:286` | 13 | 1 | `σ₁/σ_k`, with all-zero → 1 and deficient → ∞ | M | ✓ |
| `_grow_capped_edges` | `ranks.py:321` | 43 | 1 | greedy: grow the `max_grow` best-conditioned candidate edges that survive useless-rank removal | M | ✗: it *skips* capped edges; the name says it grows them. The `kind` 0/1 is an encoding |
| `_groups_from_labels` | `sharing.py:112` | 21 | 4 | labels → full partition, without the equal-size check | P | ✓ |
| `_validate_group_tucker_ranks` | `sharing.py:192` | 11 | 3 | equal Tucker ranks within each group | V | ✓ |
| `_tied_filter` | `sharing.py:647` | 18 | 4 | `filtered_reciprocal(s_g, eps, rcond)` with the solve's default clip `eps_dtype·max(Σn_U, n_g)` | F: the default clip of the group solve, split from the solve | ~ ("filter" is the spectral filter; acceptable) |
| `_tied_filtered_solve` | `sharing.py:667` | 21 | 4 | `Ḋ = Vᵀ f(s) Uᵀ [V_{i₁}; …]` | M | ✓ |
| `_tied_filtered_solve_transpose` | `sharing.py:690` | 16 | 2 | its adjoint, split into row blocks | M | ✓ |
| `_validate_group_tucker_rank_masks` | `sharing.py:910` | 11 | 3 | equal Tucker rank masks within each group | V | ✓ |
| `_weights_deviation` | `sharing.py:1091` | 19 | 2 | max relative deviation of weight vectors within groups | D (the third copy of the residual loop, case 4) | ✓ |
| pytree lambdas | `sharing.py:1217-1218` | 2 | — | flatten/unflatten `SharedFrameData` | P | — |
| `_require_tied_factors` | `shared_geometry.py:44` | 14 | 2 | safe-mode tied check, ragged | V | ✓ |
| `_require_tied_factors_uniform` | `shared_geometry.py:60` | 13 | 2 | the same, uniform | V (twin of the above) | ✓ |
| `SharedGeometry._is_manifold_kind` | `shared_geometry.py:149` | 2 | property | base is `MANIFOLD` or `UNIFORM_MANIFOLD` | P | ✗ ("kind") |
| `SharedGeometry.base_name`, `.is_uniform` | `shared_geometry.py:138`, `:144` | 4, 3 | properties | identity and dispatch | P | ✓ |
| `_labels_from_partition` | `shared_geometry.py:419` | 12 | 1 | partition → labels `'g0', 'g1', …` (for jax unflatten) | P, with an unreachable branch (`:425-429`: `_partition` always covers every mode) | ✓ |
| pytree lambdas | `shared_geometry.py:437-438` | 2 | — | `SharedGeometry` as a zero-leaf pytree | P | — |
| `_is_branch` | `stacking.py:39` | 4 | 3 | a non-string sequence | P | ✓ |
| `stack.get_template` | `stacking.py:243` | 3 | 1 | drill `obj[0]` `depth` times | P | ✗ |
| `stack.reconstruct` | `stacking.py:251` | 30 | 1 | rebuild the first element's structure, stacking at each leaf path | P | ✗ (role name) |
| `stack.reconstruct.collect` | `stacking.py:254` | 8 | 1 | gather one leaf path across the stack levels as nested lists | P | ✗ |
| `unstack.get_stack_info` | `stacking.py:385` | 6 | 1 | the first array's shape | P | ✗ |
| `unstack.slice_leaves` | `stacking.py:398` | 9 | 1 | index every array leaf at the given stack index | P | ✓ |
| `unstack.build_tree` | `stacking.py:408` | 4 | 1 | nest the slices into a tree of the stack's shape | P | ✓ |
| *Uniform stacking path, outside the four files* | | | | | | |
| `ut3_leaf_structure` | `backend/algebra/ut3_operations.py:54` | 9 | public | template `(None, None, (None,)*d, (None, None))` | P | ~ |
| `_first_data_leaf` | `ut3_operations.py:65` | 6 | 1 | drill until `xx[0]` is an array | P | ~ |
| `tree_depth_of_tree_over_leaf` | `ut3_operations.py:188` | 4 | 1 | `tree_depth − 1` | P | ✗ |
| `ufv_leaf_structure` | `backend/algebra/ufv_operations.py:101` | 15 | 2+ | template for frame/variations `.data` | P | ~ |
| `_first_data_leaf` | `ufv_operations.py:117` | 6 | 1 | same as `ut3_operations.py:65` | D | ~ |
| `_pair_leaves`, `_unpair_leaves`, `_depth_to_pair` | `backend/algebra/utv_operations.py:73`, `:83`, `:91` | 8, 7, 10 | 1 each | zip two trees whose leaves are `.data` tuples, to a known depth | P (mirrors `tv_operations._pair_frame_leaves`) | ~ |
| *Partition converters, outside the four files* | | | | | | |
| `_sharing_labels` | `backend/optimization/geometry.py:242` | 12 | 2 | partition or `()` → labels `d+k`, or `None` | P | ✓ |
| `_sharing_of` | `fitting.py:1013` | 2 | 5 | `geometry.sharing` or `None` | P | ✓ |
| `_reversed_groups` | `backend/algebra/t3_svd.py:138` | 7 | — | the partition under `i ↦ d−1−i` | P/M | ✓ |

**Counts, the four lane files:** M 4, F 1, P 12 (counting the two lambda pairs), V 4, D 1, X 0 whole functions.
**Outside the files, on the paths:** P 10, D 1.

**Dead lines (not whole functions):**
- `stacking.py:280`: `return template_node` cannot be reached, because both branches above return.
- `stacking.py:468-469` and `:498-499`: `xnp` is computed in `basic_ragged_stack` and `basic_uniform_stack` and never used.
- `shared_geometry.py:425-429`: a fallback that never runs.
- `ranks.py:621`: the `use_jax` argument of `compute_orthogonal_representation_ranks` is accepted and ignored. Its docstring says so (`:652`).

---

## 3. The hardest cases

### Case 1. Stacking: a tree walker that cannot recognise the library's own leaves

**The mathematics.** A stack is a grid of like objects. The objects `x_{j₁…j_m}`, for `j ∈ J₁×…×J_m`, all have
the same structure. They become one object whose every array `A` gets new axes of sizes `(|J₁|,…,|J_m|)`
(at given positions), with `A[j₁,…,j_m,…] = A(x_j)`. Unstacking is the inverse. A reader needs three facts to
stack T3s:
1. The unstacked form is a nested tuple of depth `m` whose leaves are the objects.
2. Each array of `.data` gets the stack axes: leading for ragged; after the mode axis for uniform.
3. Non-array parts of `.data` (the uniform `shape`) are shared, and masks stay host numpy.

**The current code.** The ragged path, from `TuckerTensorTrain.stack` to the array:

```python
# tucker_tensor_train.py:1448-1455
        def _data(xs):
            if isinstance(xs, TuckerTensorTrain):
                return xs.data
            return tuple([_data(x) for x in xs])
        xx_data = _data(xx)
        stacked_tucker_cores, stacked_tt_cores = ragged_operations.t3_stack(xx_data)

# backend/algebra/t3_operations.py:213-222
def t3_stack(xx):
    num_stacking_axes = stacking.tree_depth(xx) - 2          # rediscover the depth the frontend knew
    stacking_axes = tuple(range(num_stacking_axes))
    stacked_xx = stacking.stack(xx, stacking_axes)
    return stacked_xx

# stacking.py:243-282 (stack)
    def get_template(obj, depth):
        if depth == 0: return obj
        return get_template(obj[0], depth - 1)
    num_stacking_levels = len(axes)
    template = get_template(T, num_stacking_levels)
    def reconstruct(template_node, path_to_leaf):
        if not isinstance(template_node, typ.Sequence):
            def collect(current_tree, current_depth):
                if current_depth == num_stacking_levels:
                    node = current_tree
                    for step in path_to_leaf:
                        node = node[step]
                    return node
                return [collect(branch, current_depth + 1) for branch in current_tree]
            stacked = xnp.array(collect(T, 0))
            stacked = xnp.moveaxis(stacked, source=tuple(range(len(axes))), destination=tuple(axes))
            if use_jax:
                return stacked
            return xnp.ascontiguousarray(stacked)
        if isinstance(template_node, typ.Sequence):
            return tuple(reconstruct(template_node[i], path_to_leaf + [i])
                         for i in range(len(template_node)))
        return template_node                                  # unreachable
```

The path never calls `np.stack`. The array is made by `xnp.array` of a nested Python list (`stacking.py:264`),
after the leaf has been found by walking a path from the root once for every leaf and every stack element.

The uniform path has to steer around two properties of `stack`:
- It treats every `Sequence` as a branch, so it would recurse into the `shape` int tuple and turn it into an array.
- It infers one backend for the whole tree (`stacking.py:239`), so jax supercores would promote the host masks to jax.

```python
# backend/algebra/ut3_operations.py:163-185 (ut3_stack; ufv_operations.py:146-172 is its twin)
    first = _first_data_leaf(xx)        # shape is shared across the stack -> read once (manual drill)
    shape = first[2]
    d = first[0].shape[0]
    # Stack the supercores and the masks via SEPARATE stacking.stack calls. stacking.stack infers ONE
    # backend per call (tree_contains_jax over the whole tree), so a mixed (jax supercore + host mask) call
    # would promote the masks to jax -- breaking the masks-are-host-numpy invariant. ...
    sc_tree   = stacking.apply_func_to_leaf_subtrees(
        xx, lambda leaf: (leaf[0], leaf[1]), ut3_leaf_structure(d))
    mask_tree = stacking.apply_func_to_leaf_subtrees(
        xx, lambda leaf: (leaf[3][0], leaf[3][1]), ut3_leaf_structure(d))
    num_levels = tree_depth_of_tree_over_leaf(sc_tree)
    axes = tuple(range(1, 1 + num_levels))
    tucker_supercore, tt_supercore = stacking.stack(sc_tree, axes)
    tucker_edge_mask, tt_edge_mask = stacking.stack(mask_tree, axes)
    return tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask)
```

`ut3_leaf_structure` (`ut3_operations.py:54-62`) exists only to describe the leaf to
`apply_func_to_leaf_subtrees`: "a bare `None` there fails to match (an int tuple is a `Sequence` …)". The same
steering appears in:
- `ufv_leaf_structure` and `_first_data_leaf` (`ufv_operations.py:101-122`);
- `ufv_unstack_axes` and `ufv_stack_axes` (`:125-172`);
- `_pair_leaves`, `_unpair_leaves` and `_depth_to_pair` in `utv_operations.py:73-98`. Their docstrings say
  `tree_zip` and `tree_depth` "would be fooled" by the `.data` tuples.

The unstack direction does not need any of it. `stacking.unstack(u.data, axes=(1, 2))` on a stacked uniform T3
already returns leaves `(tk, tt, shape, (m1, m2))` with `shape` a tuple and the masks numpy arrays: its
`slice_leaves` passes non-arrays through (`stacking.py:398-406`). Checked by running it. Even so, `ut3_unstack`
(`ut3_operations.py:139-147`) removes `shape`, unstacks, and weaves `shape` back in.

**What makes it hard.**
- **Openings (test 2):** six definitions and four levels for the ragged path; about nine for the uniform one.
- **Names (test 4):** `get_template`, `reconstruct`, `collect` and `tree_depth_of_tree_over_leaf` name roles in a
  tree walk, not the stack.
- **Information discarded, then rediscovered (test 6):** the frontend knows its leaves by type (`_data`), turns
  them into tuples, and the backend rediscovers the depth by drilling `[0]` (`tree_depth(xx) − 2`).
- **Two leaf rules in one module (test 7):** `_is_branch` excludes strings; `trees_have_same_structure`
  (`stacking.py:118`) and `reconstruct` (`:252`) use plain `typ.Sequence`.

**Capability, not machinery.** `stack`, `unstack`, `apply_func_to_leaf_subtrees`, `tree_zip`,
`trees_have_same_structure`, `tree_depth`, `get_first_leaf` and `sum_leafs_along_axes` are public, with
doctests on arbitrary trees such as `(a, (b, c))`. Stacking an arbitrary tree of like-shaped arrays is a general
capability a backend user can call. `basic_*_stack/unstack`, `t3_stack/unstack` and `ut3_stack/unstack` are the
object-specific entries. The internal machinery is the nested `get_template`, `reconstruct`, `collect`,
`get_stack_info`, `slice_leaves` and `build_tree`, plus the uniform templates and drills listed above. Nothing
here argues for removing a capability.

**Rewrite sketch.** Change the leaf rule of `stack` to match `unstack`'s:
- an array leaf is stacked, with its own backend;
- a non-array leaf is shared (taken from the first element).

Then the uniform layer can pass whole `.data` tuples, and the walker needs no template:

```python
def stack(
        T,                          # nested tuples: len(axes) outer levels index the stack; each element a tree
        axes: typ.Sequence[int],    # len=number of stack levels; the array axis each level lands on
):
    """Stack a grid of like-structured trees. Array leaves get the stack axes at ``axes``; any other leaf
    (an int in a ``shape`` tuple) is shared by every element and kept as it is."""
    depth = len(axes)
    stack_shape, elements = (), [T]
    for _ in range(depth):                                       # the stack elements, in C order
        stack_shape += (len(elements[0]),)
        elements = [e for node in elements for e in node]

    def stack_leaves(leaves):                                    # the same position in every element
        first = leaves[0]
        if is_ndarray(first):
            use_jax = tree_contains_jax(leaves)                  # per leaf: host masks stay host numpy
            xnp, _, _ = get_backend(False, use_jax)
            A = xnp.stack(leaves).reshape(stack_shape + first.shape)
            A = xnp.moveaxis(A, tuple(range(depth)), tuple(axes))
            return A if use_jax else np.ascontiguousarray(A)
        if _is_branch(first):
            return tuple(stack_leaves([leaf[i] for leaf in leaves]) for i in range(len(first)))
        return first

    return stack_leaves(elements)
```

With this, `ut3_stack(xx)` is `stacking.stack(xx, range(1, 1 + depth))` and `ut3_unstack(x)` is
`stacking.unstack(x, range(1, 1 + len(stack_shape)))`. The run results:
- equal to today's output on ragged and uniform data;
- `shape` comes back as a tuple;
- with jax supercores, the masks stay `numpy.ndarray`.

The depth is best passed in by the frontend, which knows its leaves by `isinstance`. Otherwise one function,
"count levels until a leaf of type X", replaces the three drills.

**Honest cost.**
- The leaf rule changes meaning for non-array leaves. Today `stack(((1,2),(3,4)), (0,))` stacks Python numbers
  into arrays (the `c00`… scalars in the doctest at `stacking.py:168` are numpy floats, which are arrays, so
  that doctest is unaffected). A tree with Python-scalar leaves would now keep the first scalar. If that is a
  capability someone relies on, the rule could be "arrays and Python scalars are stacked; ints inside a tuple
  marked static are shared". That is less clean.
- `xnp.stack` instead of `xnp.array(nested lists)` produces the same values. It is probably faster, which I did
  not measure.
- Passing the depth changes `t3_stack`'s signature (an interface change, for Nick).
- The `tv_`/`utv_` pairing helpers would still be needed to zip a frame tree with a variations tree, unless
  `tree_zip` gets a depth argument too.

### Case 2. The continuation rule spread over a helper, three calls and an encoding

**The mathematics** (paper §5.4.1, plus this library's guard, `max_grow`, fallback and sharing). The edges are
one Tucker edge per sharing group (a singleton group is an ordinary mode) and one edge per interior TT bond
`i = 1…d−1`. Each edge has `κₑ = σ_{e,1}/σ_{e,last}`. Let `κ_max` be the largest finite `κ` over all edges,
including the boundary bonds, which give 1. Let `grow(A)` mean: add `c` to the rank of every edge in `A`, then
reduce to minimal ranks.

- **safe** = `{e : κₑ < κ_guard}`; **eligible** = `{e ∈ safe : κₑ < κ_max/τ}`.
- `max_grow = None`: new = `grow(eligible)`. This is the paper's rule.
- `max_grow = k`: go through eligible in increasing `(κ, Tucker before TT, index)`. Keep `e` if `grow({e})`
  changes the ranks. Stop after `k` kept.
- If new = current: new = `grow(safe)`. This is the fallback, not capped by `k`.

**The current code** (`ranks.py:481-522`, after 30 lines of input handling and validation):

```python
    kappa_tucker, kappa_tt = edge_condition_numbers(tucker_singular_values, tt_singular_values)
    finite_kappas = [k for k in (kappa_tucker + kappa_tt) if np.isfinite(k)]
    kappa_max = max(finite_kappas) if finite_kappas else 1.0
    threshold = kappa_max / tau
    grow_tucker = tuple(kappa_tucker[i] < threshold and kappa_tucker[i] < kappa_guard
                        for i in range(d))
    grow_tt = tuple((0 < i < d) and kappa_tt[i] < threshold and kappa_tt[i] < kappa_guard
                    for i in range(d + 1))
    if max_grow is None:
        proposed_tucker = tuple(n + n_chunk if grow_tucker[i] else n for i, n in enumerate(tucker_ranks))
        proposed_tt     = tuple(r + n_chunk if grow_tt[i]     else r for i, r in enumerate(tt_ranks))
        new_tucker, new_tt = compute_minimal_ranks(shape, proposed_tucker, proposed_tt, sharing=sharing)
    else:
        if groups is None:
            eligible_tucker = [(kappa_tucker[i], 0, i) for i in range(d) if grow_tucker[i]]
        else:
            eligible_tucker = [(kappa_tucker[g[0]], 0, g[0]) for g in groups if grow_tucker[g[0]]]
        eligible = eligible_tucker + [(kappa_tt[i], 1, i) for i in range(d + 1) if grow_tt[i]]
        new_tucker, new_tt = _grow_capped_edges(shape, tucker_ranks, tt_ranks, eligible, n_chunk,
                                                max_grow, sharing=sharing)
    if tuple(new_tucker) == tucker_ranks and tuple(new_tt) == tt_ranks:
        bump_tucker = tuple(n + n_chunk if kappa_tucker[i] < kappa_guard else n
                            for i, n in enumerate(tucker_ranks))
        bump_tt = tuple(r + n_chunk if (0 < i < d and kappa_tt[i] < kappa_guard) else r
                        for i, r in enumerate(tt_ranks))
        new_tucker, new_tt = compute_minimal_ranks(shape, bump_tucker, bump_tt, sharing=sharing)
```

The greedy variant is in `_grow_capped_edges` (`ranks.py:321-363`). It decodes `kind` and `index`, rebuilds the
group map with its own `validate_sharing` call, and calls `compute_minimal_ranks` once per trial.

**Would a reader of the paper recognise it?** Yes, for the `max_grow=None` branch: `grow_tucker`/`grow_tt`
followed by `compute_minimal_ranks` is §5.4.1 with useless-rank removal. Four things obscure it:
- **The edge exists only implicitly.** It is a per-mode boolean in one branch, a `(κ, 0|1, index)` triple in the
  greedy branch, and a per-mode bump in the fallback. "Add `c` to these edges, then remove useless ranks" is
  written three times in three ways (test 7).
- **Sharing is handled differently in each branch.** The `None` branch handles it implicitly: equal spectra give
  equal verdicts (the comment at `:494-495`). The greedy branch handles it explicitly by group (`:506`). The
  fallback relies on equal κ again (`:517`).
- **The name `_grow_capped_edges`** says the opposite of what the helper does (test 4).
- **Validation before the rule.** Thirty lines of form handling and validation come first, among them the
  "sharing becomes `None` when trivial" pattern (`:456-461`).

Whether the fallback and the guard are in the paper I could not determine. `docs/rank_continuation.md:41`
presents the fallback as part of "the idea (Section 5.4.1)".

**Rewrite sketch.** The edge becomes an explicit object, `(κ, kind, modes)`, with a group's modes listed:

```python
def compute_continuation_ranks(shape, tucker_singular_values, tt_singular_values, tau=10.0, n_chunk=1,
                               kappa_guard=1e12, max_grow=None, sharing=None):
    if not (max_grow is None or max_grow >= 1):
        raise ValueError('max_grow must be None or >= 1; got %r' % (max_grow,))
    d = len(shape)
    groups = (tuple((i,) for i in range(d)) if sharing is None
              else sharing_module.validate_sharing(sharing, shape))
    n = tuple(int(np.size(s)) for s in tucker_singular_values)      # current ranks, read off the spectra
    r = tuple(int(np.size(s)) for s in tt_singular_values)
    # (length checks and the one-spectrum-per-group check, as today)

    kappa_tucker, kappa_tt = edge_condition_numbers(tucker_singular_values, tt_singular_values)
    edges = ([(kappa_tucker[g[0]], 0, g) for g in groups]            # one Tucker edge per group
             + [(kappa_tt[i], 1, (i,)) for i in range(1, d)])         # one edge per interior bond
    finite = [k for k in kappa_tucker + kappa_tt if np.isfinite(k)]
    kappa_max = max(finite) if finite else 1.0

    def grow(n, r, edges):                                           # +n_chunk on these edges, then
        n, r = list(n), list(r)                                      # useless-rank removal
        for _, kind, slots in edges:
            for j in slots:
                if kind == 0: n[j] += n_chunk
                else:         r[j] += n_chunk
        return compute_minimal_ranks(shape, tuple(n), tuple(r), sharing=sharing)

    safe     = [e for e in edges if e[0] < kappa_guard]
    eligible = [e for e in safe if e[0] < kappa_max / tau]           # Section 5.4.1
    if max_grow is None:
        new = grow(n, r, eligible)
    else:                                                            # the max_grow best-conditioned with room
        new, grown = (n, r), 0
        for e in sorted(eligible, key=lambda e: (e[0], e[1], e[2][0])):
            if grown == max_grow:
                break
            trial = grow(*new, [e])
            if trial != new:
                new, grown = trial, grown + 1
    if new == (n, r):                                                # nothing grew: bump every safe edge
        new = grow(n, r, safe)
    return new
```

Run against `compute_continuation_ranks` on 24,000 cases (random structures, partitions, spectra including
rank-deficient ones; four option sets): 0 differences. `_grow_capped_edges` is absorbed into the greedy loop.
That is the price: the loop sits inline instead of behind a name.

**Honest cost.**
- `grow` is a nested function. It could be module level, with `shape`, `n_chunk` and `sharing` as arguments.
- The `kind` 0/1 is still an encoding. Two lists, one of Tucker edges and one of bond edges, would remove it at
  the cost of merging them for the sort.
- No performance question: this is host integer arithmetic, between solves.

### Case 3. The tied projection: a projector computed as solve-then-redistribute

**The mathematics.** At a shared point, the tied Tucker coordinates of a group are `V_i = S_iᵀ Ḋ` for one common
`Ḋ`. Stacked, they are `[V_i]_{i∈g} = M_g Ḋ`, with `M_g = [S_{i₁}ᵀ; …; S_{i_k}ᵀ]`. The orthogonal projection onto
that subspace is `[V_i] ← M_g M_g⁺ [V_i]`. With the thin SVD `M_g = U diag(s) Vᵀ`, and `M_g⁺` clipped at
`rcond·s₁`, this is

  `[V_i] ← U diag(keep) Uᵀ [V_i]`, where `keep_a = 1` if `s_a > rcond·s₁`, else 0.

**The current code:**

```python
# sharing.py:633-644 (fv_share_tucker_variations)
    new_tucker = list(tucker_variations)
    for gi, group in enumerate(nontrivial_groups(shared_data.groups)):
        Ddot = _tied_filtered_solve(shared_data, gi, tucker_variations, _tied_filter(shared_data, gi, None, rcond))
        U_M, s_g, Vt_M = shared_data.svd_U[gi], shared_data.svd_s[gi], shared_data.svd_Vt[gi]
        splits = shared_data.row_splits[gi]
        r = xnp.einsum('...wy,...yn->...wn', Vt_M, Ddot)
        r = xnp.einsum('...w,...wn->...wn', s_g, r)
        R = xnp.einsum('...xw,...wn->...xn', U_M, r)          # (K+C)+(sum nU, N)
        for jj, ii in enumerate(group):
            new_tucker[ii] = R[..., splits[jj]:splits[jj + 1], :]

# sharing.py:661-664 (_tied_filter)
    s_g, Vt_M, splits = shared_data.svd_s[gi], shared_data.svd_Vt[gi], shared_data.row_splits[gi]
    eff_rcond = (float(np.finfo(s_g.dtype).eps) * max(splits[-1], Vt_M.shape[-1])
                 if rcond is None else rcond)
    return linalg.filtered_reciprocal(s_g, eps, eff_rcond)

# sharing.py:679-687 (_tied_filtered_solve)
    group = nontrivial_groups(shared_data.groups)[gi]
    U_M, Vt_M = shared_data.svd_U[gi], shared_data.svd_Vt[gi]
    Vgroup = [tucker_variations[ii] for ii in group]
    ...
    Vstack = xnp.concatenate(Vgroup, axis=-2)
    t = xnp.einsum('...xw,...xn->...wn', U_M, Vstack)
    t = xnp.einsum('...w,...wn->...wn', s_filter, t)
    return xnp.einsum('...wy,...wn->...yn', Vt_M, t)
```

**What makes it hard.**
- **Openings (test 2):** four definitions (`nontrivial_groups`, `_tied_filter`, `_tied_filtered_solve`,
  `linalg.filtered_reciprocal`) for a projector the reader knows as `M M⁺`.
- **`Vᵀ` and `diag(s)` cancel.** The reader must see that `Vᵀ`, applied and then undone, and `diag(s)` against
  `diag(1/s)`, cancel to `diag(keep)`.
- **Hand-written `einsum` with `...` in the mathematics (test 5).** The project guide asks for `contract`
  strings. The adjoint written next to it (`_tied_filtered_solve_transpose`, `:702-704`) uses `contract`, so two
  neighbouring halves of one operator are written in two dialects.
- **Default clip split off (test 3).** `_tied_filter` holds the default clip, a piece of the solve's definition.

**Rewrite sketch:**

```python
def fv_share_tucker_variations(variations_data, shared_data, rcond=None):
    tucker_variations, tt_variations = variations_data
    xnp, _, _ = get_backend(False, tree_contains_jax(variations_data))
    new_tucker = list(tucker_variations)
    for gi, group in enumerate(nontrivial_groups(shared_data.groups)):
        U_M, splits = shared_data.svd_U[gi], shared_data.row_splits[gi]       # M_g = U_M diag(s_g) Vt_M
        keep_Ca = (_tied_filter(shared_data, gi, None, rcond) > 0).astype(U_M.dtype)   # unclipped levels
        V_KCxn  = xnp.concatenate([tucker_variations[i] for i in group], axis=-2)      # [V_i1; ...; V_ik]
        t_KCan  = contractions.contract('Cxa,KCxn->KCan', U_M, V_KCxn)                  # U^T V
        t_KCan  = contractions.contract('Ca,KCan->KCan', keep_Ca, t_KCan)              # clip
        P_KCxn  = contractions.contract('Cxa,KCan->KCxn', U_M, t_KCan)                  # U diag(keep) U^T V = M M^+ V
        for jj, i in enumerate(group):
            new_tucker[i] = P_KCxn[..., splits[jj]:splits[jj + 1], :]
    return tuple(new_tucker), tuple(tt_variations)
```

Run against the current function on three structures, stacked `K` and `C` included: largest difference 9e-16.
`fv_tied_ambient_directions` and the tied lift still need `Ḋ = M⁺V` and its damped form, so
`_tied_filtered_solve` stays for them.

**Honest cost.**
- It is fewer contractions (three against six). It is not bitwise the same, which is don't-care.
- The uniform twin still re-masks, because `U_M`'s padded rows are at roundoff (`ufv_share_tucker_variations`,
  `:1035-1044`).
- I tested at points of full group rank only. At a zero-padded warm start the clipped levels give `keep = 0`
  exactly, as `filtered_reciprocal` gives an exact 0. I expect agreement there too, but did not run it.

### Case 4. One partition, four forms, seven converters; small loops written three to seven times

**The mathematics.** A partition of the modes `{0,…,d−1}` into groups, with equal mode sizes within a group.
"Nothing tied" is the all-singletons partition.

**The forms in the code:**

| Form | Example for `d=3`, modes 0 and 2 tied | Where it appears |
|---|---|---|
| labels, len `d`, any hashables | `('a', 'b', 'a')`, or `None` for unshared | every user-facing `sharing=` argument (74 functions take one); `SharedGeometry.sharing` |
| full partition, singletons included | `((0, 2), (1,))` | `validate_sharing` output; `SharedFrameData.groups` (`sharing.py:477`); `SharedGeometry._partition` (`shared_geometry.py:134`) |
| full partition or `()` when nothing is tied | `((0, 2), (1,))`, or `()` | `canonical_groups` (`sharing.py:135`); the backend geometries' `groups` field (`geometry.py:309`, `:565`) |
| only the groups of two or more modes | `((0, 2),)` | `nontrivial_groups`, used as a loop filter at 14 sites, and as the truth test for "is anything tied" |
| mode → group map | `{0: (0, 2), 1: (1,), 2: (0, 2)}` | built inline at `ranks.py:156` and `:344` |

The brief's third form ("nontrivial groups or `()`") is the full partition or `()`. `canonical_groups` returns
`all_groups if nontrivial_groups(all_groups) else ()` (`sharing.py:149`).

**The seven converters:**

| # | Converter | From → to |
|---|---|---|
| 1 | `validate_sharing` (`sharing.py:70`) | labels → full |
| 2 | `_groups_from_labels` (`sharing.py:112`) | labels → full, no size check |
| 3 | `canonical_groups` (`sharing.py:135`) | labels or `None` → full or `()` |
| 4 | `nontrivial_groups` (`sharing.py:152`) | full → groups of two or more |
| 5 | `groups_to_labels` (`sharing.py:172`) | full → integer labels |
| 6 | `_sharing_labels` (`geometry.py:242`) | full or `()` → labels `d+k`, or `None` |
| 7 | `_labels_from_partition` (`shared_geometry.py:419`) | full → labels `'g0', …` |

**A round trip.** `tv_retract` holds a `SharedFrameData`, whose `groups` is a full partition. It converts that
to labels (`tv_operations.py:890-891`) so it can call `t3svd(sharing=labels)`, which converts back with
`validate_sharing` (`t3_svd.py:94`) and filters with `nontrivial_groups` (`:95`).

**Does a reader always know which form is in hand?** Mostly, from the argument name: `sharing` is labels and
`groups` is a partition. But `groups` means two different things. In `SharedFrameData` the docstring says "the
FULL canonical partition (validate_sharing form)". When the companion is built by the backend geometry, the
argument is `canonical_groups` output (`geometry.py:354`). That works only because the `()` case returns early
(`:352`). A reader has to check that.

**The "sharing becomes None when trivial" preamble.** It is open-coded instead of calling `canonical_groups`,
at seven sites: `ranks.py:96-101`, `:456-461`, `:552-556`; `t3_svd.py:92-98`, `:325-328`; `ut3_svd.py:84-88`,
`:170-174`. A typical one:

```python
# ranks.py:96-101
    groups = None
    if sharing is not None:
        all_groups = sharing_module.validate_sharing(sharing, shape)
        if sharing_module.nontrivial_groups(all_groups):
            groups = all_groups
        # trivial partition -> the unshared sweep below (identical: singleton ceilings reduce per-mode)
```

**"Equal within each group" checks, written seven times** (test 7):
- `ranks.py:118-125` (Tucker ranks), `:471-479` (spectra), `:566-573` (ranks and caps);
- `_validate_group_tucker_ranks` (`sharing.py:192`), `_validate_group_tucker_rank_masks` (`:910`);
- the weight-length check (`:1148-1153`) and the cap check in `_t3svd_shared` (`t3_svd.py:216-221`).

**The tied-residual loop, written three times.** `t3_sharing_residual` `:258-272`, `ut3_sharing_residual`
`:964-978` and `_weights_deviation` `:1095-1109`. They differ only in which axes are summed:

```python
# sharing.py:258-272 (the ut3 copy at :964-978 is identical except masked_tucker; the weights copy sums axis=-1)
    devs = []
    for group in groups:
        if len(group) < 2:
            continue
        B_ref = tucker_cores[group[0]]
        denom = xnp.sqrt(xnp.sum(B_ref * B_ref, axis=(-2, -1)))   # keep stack
        for ii in group[1:]:
            diff = tucker_cores[ii] - B_ref
            num = xnp.sqrt(xnp.sum(diff * diff, axis=(-2, -1)))
            pos = denom > 0.0
            devs.append(xnp.where(pos, num / xnp.where(pos, denom, 1.0),   # branch-free zero guard
                                  xnp.where(num > 0.0, xnp.inf, 0.0)))
    if not devs:
        return xnp.zeros(tucker_cores[0].shape[:-2])
    return xnp.max(xnp.stack(devs), axis=0)
```

The branch-free "num/den, ∞ when den = 0 < num" guard appears twice more, at `:899-902` and `:1081-1083`.

**The drift-form group mean, written three times.** `t3_tie_tucker_factors` `:368-374`, `ut3_tie_tucker_factors`
`:442-448`, `fv_share_tucker_variations_corewise` `:835-841`:

```python
# sharing.py:365-374
        # mean = B_ref + mean(B_i - B_ref): algebraically the group mean, but an exactly-tied
        # group is a bitwise fixed point (the differences are exactly zero) for ANY group size
        # -- the plain (sum B_i)/k rounds twice and perturbs the last ulp already at k=3.
        B_ref = tucker_cores[group[0]]
        drift = tucker_cores[group[1]] - B_ref
        for ii in group[2:]:
            drift = drift + (tucker_cores[ii] - B_ref)
        mean = B_ref + drift / len(group)
        for ii in group:
            new_tucker_cores[ii] = mean
```

The drift form exists only for a bitwise fixed point, which is don't-care. The plain form is
`mean = sum(arrays[i] for i in group) / len(group)`. What does matter is preserved by either form:
- **The tie is exact:** one array is assigned to every group mode.
- **The tolerances are met:** the safe-mode checks compare with `rtol ≈ 1e-9` and up, far above one ulp.

Two docstrings and comments promise the bitwise fixed point to the user: `SharedGeometry.frame`
(`shared_geometry.py:177-180`) and the corewise `retract` comment (`:322-324`). They would need softening.

**How sharing enters a typical function.** Of the 74 functions with a `sharing` argument (AST count), about half
only pass it on (`oversampled_ranks`, `continuation_ranks`, the padded-frame wrappers). The rest enter it in one
of four ways:
- **A branch at the top to a different algorithm.** `t3svd` (`t3_svd.py:92-97`), `compute_raw_sweep_ranks`
  (`ranks.py:587`), `ut3svd`, `t3_rank_adjustment_sweep`. This is a real mathematical fork: the grouped
  truncation is a different algorithm.
- **A branch inside a loop where one formula would do.** `compute_minimal_ranks` (`ranks.py:142-166`). The case
  below shows the singleton branch equals the unshared one.
- **A post-pass.** `tv_orthogonal_gauge_projection` (`tv_operations.py:141-142`).
- **A pre-pass plus a post-pass.** `tv_to_t3` (`:244-253` substitutes the tied direction and centers;
  `:274-279` aliases the group's Tucker cores).
- One function loops over all groups with singletons as ordinary groups and has no branch at all:
  `compute_manifold_dim` (`ranks.py:717-724`). It is the model.

**Rewrite sketch.**
- `validate_sharing(None, shape)` returns all singletons.
- Every function that loops over groups loops over all of them, with no "trivial" case.
- "Is anything tied" is a test only where the algorithm really forks (`t3svd`).

`compute_minimal_ranks` written this way, run against the current function on 8,000 random structures
(unshared, and shared with random partitions), gives 0 differences:

```python
def compute_minimal_ranks(shape, tucker_ranks, tt_ranks, sharing=None, use_jax=False):
    d = len(shape)
    groups = (tuple((i,) for i in range(d)) if sharing is None
              else sharing_module.validate_sharing(sharing, shape))
    xnp, _, _ = get_backend(False, use_jax)
    is_sequence = isinstance(tucker_ranks, typ.Sequence)
    n, r = list(xnp.array(tucker_ranks)), list(xnp.array(tt_ranks))
    # (length checks; ranks equal within each group, as today)
    one = xnp.ones_like(r[0])
    n = [xnp.minimum(n[i], shape[i]) for i in range(d)]                    # n_i <= N_i
    r[d] = one
    for i in range(d - 1, 0, -1):                                          # r_i <= n_i r_(i+1)
        r[i] = xnp.minimum(r[i], n[i] * r[i + 1])
    r[0] = one
    group_of = {i: g for g in groups for i in g}
    for i in range(d):                                                     # left to right
        g = group_of[i]
        ceiling = sum(xnp.minimum(shape[j], r[j] * r[j + 1]) for j in g)   # n_g <= sum_(j in g) min(N, r_j r_(j+1))
        n_g = xnp.minimum(n[i], xnp.minimum(shape[i], ceiling))
        for j in g:
            n[j] = n_g
        r[i + 1] = xnp.minimum(r[i + 1], r[i] * n_g)                       # r_(i+1) <= r_i n_i
    if is_sequence:
        return tuple(int(v) for v in n), tuple(int(v) for v in r)
    return xnp.array(n), xnp.array(r)
```

For a singleton `g = (i,)` the ceiling is `min(Nᵢ, rᵢrᵢ₊₁)`, so `n_g = min(nᵢ, rᵢrᵢ₊₁)`, because `nᵢ ≤ Nᵢ`
already. That is exactly the unshared line `n = xnp.minimum(n, rL*rR)` (`ranks.py:148`). I also checked the
docstring's single-pass claim against an iterate-to-fixed-point loop on 3,000 random unshared structures:
0 differences.

**Honest cost.**
- The backend geometries' `groups=()` default exists because a geometry can be built before any shape is known
  (`geometry.py:305`, `:561`). All singletons needs `d`. So `()` may have to stay there, or `d` must be known at
  construction. That is a design call for Nick.
- One partition form throughout would change the type of the `groups` arguments and the `SharedFrameData.groups`
  field: an interface change.
- The seven "equal within each group" checks could become one function. They differ in what they compare
  (ranks, masks, spectra, caps, lengths), so it would take a key function as an argument.

### Case 5. `SharedGeometry`: a four-way dispatch on the base's identity

**The mathematics.** Each geometry ties by orthogonal projection, in its own metric, onto the tied subspace:
- **Manifold:** `Π_sh ∘ Π`, the gauge projection followed by the `M M⁺` post-pass of case 3. Retraction: the
  tied doubled-rank embedding (`[D_g | Ḋ_g]` with the centers), truncated by the grouped `t3svd`.
- **Corewise:** `Π_sh v = mean_g(v)`. Retraction: `x + Π_sh v`.

The uniform twins do the same on uniform objects.

**The dispatch** (`shared_geometry.py:228-248`, `project`):

```python
        if self.base is t3m.COREWISE:
            new_variations = backend_sharing.fv_share_tucker_variations_corewise(
                v.variations.data, self.groups(v.shape))
            return t3m.T3Tangent(v.frame, bvf.T3Variations(*new_variations))
        if self.base is um.UNIFORM_COREWISE:
            new_variations = backend_sharing.ufv_share_tucker_variations_corewise(
                v.variations.data, self.groups(v.shape))
            return um.UT3Tangent(v.frame, um._ut3variations_from_data(new_variations))
        if self.base is um.UNIFORM_MANIFOLD:
            um._require_orthogonal_frame(v.frame, 'SharedGeometry.project')
            if shared_data is None:
                shared_data = self.shared_frame_data(v.frame)
            new_variations = utv_operations.utv_orthogonal_gauge_projection(
                v.frame.data, v.variations.data, shared_data=shared_data)
            return um.UT3Tangent(v.frame, um._ut3variations_from_data(new_variations))
        t3m._require_orthogonal_frame(v.frame, 'SharedGeometry.project')
        ...   # MANIFOLD, the same with the ragged calls
```

**What each branch of `retract` does** (`shared_geometry.py:292-340`):

| Base | What it computes | Checks |
|---|---|---|
| `UNIFORM_COREWISE` (`:293-295`) | per-group mean of `v`, then the base's additive retraction | none |
| `UNIFORM_MANIFOLD` (`:296-313`) | `utv_retract` with the companion: tied embedding, grouped `ut3svd` | orthogonal frame; tied frame factors through a hand-assembled tuple `(p.frame.data[0], p.frame.data[2], p.frame.shape, (p.frame.data[5][0], p.frame.data[5][2]))`; tied tangent |
| `COREWISE` (`:314-325`) | per-group mean of `v`, `corewise_add`, then **ties the sum by mean** | none |
| `MANIFOLD` (`:326-340`) | `tv_retract` with the companion | orthogonal frame; tied frame factors; tied tangent |

**What makes it hard.**
- **Two independent questions folded into one four-way `if` (test 6).** Which layer (ragged or uniform), and
  which metric (manifold or corewise). Every method re-answers both, and `frame`, `shared_frame_data`,
  `project_ambient` and `transport` add their own two-way branches.
- **The same thing designed twice (test 7).** The backend geometries already implement sharing as a field
  ("Sharing is a field, not a wrapper … One class, one code path", `backend/optimization/geometry.py:30-32`).
  Their `project` and `retract` take the `groups != ()` route (`:352-370`, `:600-610`). The frontend wrapper
  re-implements the same dispatch by base identity.
- **The three corewise retractions disagree on an untied base point** (a deviation, section 6):
  - frontend ragged ties the sum by mean (`shared_geometry.py:325`);
  - frontend uniform does not tie it (`:293-295`);
  - backend `CorewiseGeometryOps.retract` ties by aliasing the group's *first* array (`geometry.py:610`,
    `t3_alias_tied_tucker_factors`).

  On a tied base point all three agree.

**Rewrite sketch** (direction only; I have not traced the frontend/backend geometry boundary far enough to write
it out). Let each method ask the backend geometry built for this base with these groups, and keep only the
frontend's wrapping and safe-mode checks here. For `project`:

```python
    def project(self, v, shared_data=None):
        self._check_frame(v.frame, 'SharedGeometry.project')          # orthogonal frame on manifold bases
        ops = fitting.backend_geometry(self, v.frame.point_like())     # the backend geometry with self's groups
        new = ops.project(v.frame.data, v.variations.data, aux=shared_data)
        return self.base.tangent_from_data(v.frame, new)               # T3Tangent or UT3Tangent
```

`point_like` and `tangent_from_data` are placeholders for whatever the frontend already has. Writing this out is
real work, and it moves the corewise retraction onto the backend's aliasing rule unless that is changed too.

**Honest cost.**
- I am not sure the backend geometry objects are cheap to build per call. `fitting.backend_geometry` takes the
  point because the uniform geometry carries the masks.
- The safe-mode checks must stay in the frontend (project guide, "Errors and checks").

---

## 4. Habits

1. **Collapse the trivial case to `None`, then branch.** Seven sites open-code "validate, then `groups = None` if
   nothing is tied" (case 4). In `compute_minimal_ranks` the branch it selects is the general formula restricted
   to singletons. *Guide:* loop over all groups with singletons included. Test "anything tied" only where the
   algorithm really differs, as with the grouped `t3svd`.
2. **Two input forms handled in the body.** `compute_minimal_ranks`, `compute_raw_sweep_ranks`,
   `oversampled_ranks` and `compute_orthogonal_representation_ranks` each accept an int tuple or a `(d,)+C`
   array, and each converts in its own way:
   - `xnp.array` with `use_jax` at `ranks.py:109-110` and `:561-564`;
   - two separate branches with separate validation at `:251-283`;
   - `np.asarray` with an ignored `use_jax` at `:654`.

   *Guide:* integer arithmetic on ranks broadcasts the same on Python ints and host numpy arrays. Convert once
   at entry with `np.asarray`, compute with `np.minimum`, and convert back once. A `use_jax` flag on host
   structure contradicts the project's "masks are host numpy" and "no `use_jax` flags" rules. No library call
   passes `use_jax=True` to these functions. I note this only as evidence that the flag is not load-bearing for
   the library's own use; it is not an argument to remove it.
3. **The same loop written once per layer or object.** The residual loop three times, the zero-guarded ratio
   five times, the drift mean three times, the equal-within-group check seven times, `_first_data_leaf` twice,
   leaf pairing twice. *Guide:* the uniform twin should call the ragged loop on the slices, as
   `ufv_share_tucker_variations` already does (`sharing.py:1039-1045`).
4. **Discard what the caller knows, then rediscover it.**
   - The frontend knows the stack leaves by type; the backend drills `[0]` to find the depth (case 1).
   - `tv_retract` holds a partition and converts it to labels so that `t3svd` can convert it back (case 4).

   *Guide:* pass the depth or the partition down in the form the callee needs.
5. **A projector or operator computed through its factors instead of as itself.** `M M⁺` is computed as a solve
   and then a redistribution (case 3). *Guide:* write the operator in its simplest form, and keep the factored
   form only where the factor itself is wanted (`Ḋ`, the lift).
6. **History in docstrings.** "Until 2026-08-22 …" appears at `ranks.py:649-651`, `sharing.py:502-505`,
   `:1008-1010` and the comment at `:1021-1024`. The project guide sends history to the release notes.

## 5. Models

- **`compute_manifold_dim` (`ranks.py:703-726`).** It reduces to minimal ranks, sums the core terms, then adds one
  term per group with singletons as ordinary groups. There is no sharing branch: `sharing=None` just builds
  singleton groups (`:717-720`). This is the pattern habit 1 asks for. One thing would make it closer to the
  formula: write the last core as part of the sums, `Σᵢ rᵢnᵢrᵢ₊₁ − Σ_{i=1}^{d−1} rᵢ² + Σ_g n_g(N_g − n_g)`,
  instead of `if ii == num_cores − 1` (`:712-715`). The comment calls `n(N−n)` a "Stiefel term" (`:721`). It is
  the dimension of the Grassmannian, the factor modulo `GL(n)`; the Stiefel manifold has dimension
  `nN − n(n+1)/2`.
- **`compute_orthogonal_representation_ranks` (`ranks.py:654-678`).** Four recurrences, in the docstring's
  order, one line each.
- **`edge_condition_numbers` and `_edge_condition_number` (`ranks.py:286-318`).** The definition plus its two
  degenerate conventions, each with a comment saying why.
- **`fv_share_tucker_variations_corewise`, `fv_tied_ambient_directions`, `fv_tied_lift_factors`.** Short,
  one-statement functions. The tied lift's docstring states the mathematics, the exactness claim and the
  warm-start behaviour.
- **`_tied_filtered_solve_transpose` (`sharing.py:700-705`).** The adjoint written with `contract` strings
  carrying the axis layout in the local names (`t_KCan`, `V_KCxn`).
- **`_t3svd_shared` (`t3_svd.py:147-…`).** Outside the lane, but the grouped truncation reads as the paper's
  phases, each under a header comment.
- **`unstack` (`stacking.py:385-413`).** Its leaf rule (arrays are sliced, everything else passes through) is
  the right one. It already handles uniform `.data` with no help.

## 6. Deviations from a clean specification

- **The partition has four forms and seven converters** (case 4). The field documented as the full partition
  (`SharedFrameData.groups`, `sharing.py:477`) receives the full-or-`()` form from the backend geometry.
- **`SharedGeometry` identity versus the backend geometries' identity.**
  - `SharedGeometry._partition` comes from `_groups_from_labels`. The partition is never `()`, and the equal
    mode-size check is skipped until `groups(shape)` is called.
  - The comment says this matches "the backend geometries' `canonical_groups` keys" (`shared_geometry.py:131-133`).
    But `canonical_groups` collapses all-singletons to `()` and `_partition` does not.
  - The difference is harmless, since the classes differ, but the comment is not accurate.
- **Shared corewise retraction, three behaviours on an untied base point** (case 5).
- **The shared/unshared branch in `compute_minimal_ranks` is not a fork**: the shared formula with singletons is
  the unshared one. In `compute_raw_sweep_ranks` it *is* a fork (a different pipeline, mirroring `t3svd`).
  Both are written as the same `if`.
- **`continuation_ranks` handles sharing three different ways in three branches** (case 2).
- **`compute_orthogonal_representation_ranks` accepts `use_jax` and ignores it** (`ranks.py:621`, `:652`).
- **Stacking.**
  - `stack` infers one backend for the whole tree (`stacking.py:239`), so host masks would be promoted. Every
    uniform caller works around it with two `stack` calls.
  - `stack` and `unstack` use different leaf rules.
  - `trees_have_same_structure` treats strings as branches, unlike `_is_branch`.
  - The `ut3_unstack` shape removal and re-weave (`ut3_operations.py:139-147`) does nothing that
    `stacking.unstack` would not already do.
- **The bitwise fixed point is promised to users** in `SharedGeometry.frame` (`shared_geometry.py:177-180`), for
  a property Nick calls don't-care.
- **Rank functions special-case the boundary bonds.** `compute_minimal_ranks` sets `r₀ = r_d = 1`
  (`ranks.py:133`, `:141`), as do `compute_raw_sweep_ranks` and `compute_orthogonal_representation_ranks`. This
  is the mathematics of minimal ranks (tails squash to 1), not the special-casing the "tails" rule forbids.
  `oversampled_ranks` documents that it keeps boundary bonds above 1 but computes the interior caps as if they
  were 1 (`:204-206`), a stated conservative choice.

## 7. Not determined

- Whether the uniform-bump fallback and `kappa_guard` are in the paper's §5.4.1, or are this library's additions.
  `docs/rank_continuation.md:41` presents the fallback as part of the idea.
- Whether anyone relies on `stacking.stack` turning Python-number leaves into arrays (case 1, cost).
- Whether the frontend `SharedGeometry` can delegate to the backend geometry objects without a per-call
  construction cost (case 5).
- The case 3 rewrite at a zero-padded (rank-deficient) shared warm start. I tested only full-group-rank points.
- Whether the grouped `compute_minimal_ranks` reaches its fixed point in one pass for every partition. I checked
  the unshared single-pass claim (3,000 cases) and the agreement of my sketch with the current shared code, not
  the shared fixed point itself. The docstring says the tests assert it.
