Worked examples for the matcher workshop, from `t3toolbox/backend/algebra/` and `t3toolbox/backend/base/` (branch `graded-messages`)

Read-only: no files were changed or created. I skimmed every module's function list in both folders (AST listing) and read the bodies of the candidates and of the helpers they call. Caller counts come from grep for `name(` across `t3toolbox/`, leaving out doctests and `:py:func:` mentions.

**Two facts about the territory before the candidates:**
- **No space part anywhere.** Not one signature comment in `algebra/` or `base/` writes a space (`X`, `X*`, `⊗`). The only two hits for `⊗` are inside docstrings (`t3_operations.py:498`, `ut3_operations.py:516`). So the language's "name and space" part gets no exercise here as the code stands. Principle 6 adds a space to frames and coordinates only when a function is converted.
- **Boundary stacks.** The brief lists `W+C` among the boundary stacks. In this territory a boundary vector has stack `()` or `C`, and in one family also `K+C` (candidate 6). `W+C` occurs only in `sampling/`.

---

## 1. `t3_zeros`: integers only, no array input

1. **Where and who calls it.** `t3toolbox/backend/algebra/t3_constructors.py:20`. Public. One library call site: `TuckerTensorTrain.zeros` (`tucker_tensor_train.py:1551`). Twins: `t3_ones:43` and `t3_corewise_randn:64`.
2. **Signature:**
```python
def t3_zeros(
        shape:        typ.Tuple[int, ...],       # len=d, the tensor mode sizes (N0,...,N(d-1))
        tucker_ranks: typ.Tuple[int, ...],       # len=d
        tt_ranks:     typ.Tuple[int, ...],       # len=d+1
        stack_shape:  typ.Tuple[int, ...] = (),  # leading batch axes

        use_jax:      bool = False,  # constructor: no array inputs, so the flag chooses the output type
) -> typ.Tuple[
    typ.Sequence[NDArray],  # tucker_cores. len=d, elm_shape=stack_shape+(ni,Ni)
    typ.Sequence[NDArray],  # tt_cores.     len=d, elm_shape=stack_shape+(rLi,ni,rR(i+1))
]:
```
3. **Checking today:** none (0 lines). Nothing enforces what the comments promise:
   - `len(shape) == len(tucker_ranks) == len(tt_ranks) - 1`. The two lengths are read in different ways (next item), so a short `shape` silently gives fewer Tucker cores than TT cores.
   - `len(tt_ranks) == d+1`: a shorter `tt_ranks` raises a bare `IndexError`; a longer one is silently ignored.
   - `stack_shape` is a tuple: a list fails at `vs+(…)` with a `TypeError`.
   - Sizes are nonnegative ints.
4. **Where the body reads sizes:**
```python
    vs = stack_shape
    tt_cores = tuple([xnp.zeros(vs+(tt_ranks[ii], tucker_ranks[ii], tt_ranks[ii+1])) for ii in range(len(tucker_ranks))])
    tucker_cores = tuple([xnp.zeros(vs+(n, N)) for n, N  in zip(tucker_ranks, shape)])
```
   `d` comes from `len(tucker_ranks)` for the TT cores, but from `zip` (the shorter of `tucker_ranks` and `shape`) for the Tucker cores.
5. **Kinds of logic:**
   - plain integer sequences that carry sizes (`len=d`, `len=d+1`);
   - a stack given as integers, not read from an array;
   - a constructor with no array input (the `use_jax` flag);
   - the return comment spells one TT rank family two ways, `rLi` and `rR(i+1)`.
6. **What the brief's language can say:**
   - *Can state:* families of integers of length `d` and `d+1`, and the stack bound to `C` from an integer tuple. All of it is the "fits today" row, provided the language lets a pattern match a tuple of ints, not only arrays.
   - *Cannot state as written:* nothing in particular. The open point is whether the language has a sort for "a sequence of ints whose entries are the family `N[i]`", so that the same `N` the inputs bind also fills the return comment.
   - *Interesting question:* does a parse on integer arguments bind the families (`N`, `n`, `r`) that the return pattern then reuses? Since the output seam is checked only in A2, this is the cleanest case of a return pattern built entirely from inputs that are not arrays. A second question: the return says `rLi … rR(i+1)` for one family, so canonicalizing it is a naming decision (`r[i]`) that the function forces.

---

## 2. `left_svd`: a base linear-algebra helper over any leading axes

1. **Where and who calls it.** `t3toolbox/backend/base/linalg.py:236`. Public. 7 call sites:
   - in `base/linalg.py`: `right_svd:312`, `up_svd:351`, `left_svd_pair:398`;
   - `t3_orthogonalization.py:259` (`t3_left_svd_tt_core`);
   - `fv_conversions.py:146` (`_end_core`);
   - `t3_svd.py:134` and `t3_svd.py:290`.
2. **Signature:**
```python
def left_svd(
        G0_i_a_j: NDArray, # shape=(..., ni, na, nj)
        min_rank: int = None, # 1 <= min_rank <= max_rank <= minimum(ni*na, nj)
        max_rank: int = None, # 1 <= min_rank <= max_rank <= minimum(ni*na, nj)
        rtol: float = None, # removes singular values satisfying sigma < maximum(atol, rtol*sigma1)
        atol: float = None, # removes singular values satisfying sigma < maximum(atol, rtol*sigma1)
) -> typ.Tuple[
    NDArray, # U_i_a_x, shape=(..., ni, na, r)
    NDArray, # ss_x,    shape=(.., r)
    NDArray, # Vt_x_j,  shape=(..., r, nj)
]:
```
3. **Checking today:** none in the body. It delegates to `truncated_svd` (`linalg.py:89`), which has two checks, about 12 lines:
   - `min_rank > max_rank` raises `'truncated_svd: min_rank=%d > max_rank=%d -- the contract is 1 <= min_rank <= max_rank'`.
   - `rtol`/`atol` with a stacked input raises: `'Cannot use truncated_svd with rtol or atol for stacked matrix A (len(A.shape) > 2).\n'`.

   Not as the comments say:
   - The comment promises `max_rank <= minimum(ni*na, nj)`; the code clamps instead.
   - `r = max(max_rank, min_rank)` can exceed what the slice returns.
   - The `ss_x` comment has a typo, `(.., r)`.
4. **Where the body reads sizes:**
```python
    stack_shape = G0_i_a_j.shape[:-3]
    ni, na, nj = G0_i_a_j.shape[-3:]
    G0_ia_j = G0_i_a_j.reshape(stack_shape + (ni*na, nj))
    ...
    nx = ss_x.shape[-1]
```
5. **Kinds of logic:**
   - one free leading group of axes ("over any leading axes");
   - integer arguments with range constraints between them;
   - an output size `r` that depends on the values (tolerances), not on input shapes;
   - a float argument (`rtol`) that, when given, forces the leading group to be empty.
6. **What the brief's language can say:**
   - *Can state:* the three trailing axes and a leading group, if it is given a letter.
   - *Cannot state:*
     - The comment's `...` is the anonymous group, which section 4 puts in "stays out". This file must therefore name the group (`C`? an unnamed `A`?), and no batch letter means "any leading axes".
     - "`rtol` given ⇒ that group is `()`" is a condition between an argument's value and another's shape.
     - `r` on the output is not determined by the inputs.
   - *Interesting question:* what letter does a generic helper use for "any leading axes", and is an output size that no input determines (`r`) a legal free variable in a return pattern?

---

## 3. `tt_zipper_left_to_right`: two chains that agree on some sizes and not others; ragged or uniform in one body; boundary alternatives; a scan body

1. **Where and who calls it.** `t3toolbox/backend/algebra/tt_operations.py:261`. Public. 6 call sites:
   - in `tt_operations.py`: `tt_zipper_right_to_left:300` and `tt_zipper_tangent_left_to_right:329,370`;
   - `utv_operations.py:637` (`utv_project_ut3_onto_tangent_space`);
   - `t3_linalg.py:757` and `t3_linalg.py:865`.

   Companions: `_tt_zipper_start:241` (private, builds the start from the boundary) and `_tt_zipper_step:229` (the scan body).
2. **Signature:**
```python
def tt_zipper_left_to_right(
        coresA:         typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rAi, ni, rA(i+1))
        coresB:         typ.Sequence[NDArray],  # len=d, elm_shape=stack_shape+(rBi, ni, rB(i+1))

        left_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(r0,) or stack_shape+(r0,)
        start:          typ.Optional[NDArray] = None,                            # Z_0 itself, shape=stack_shape+(rA0, rB0)
) -> typ.Tuple[NDArray, ...]:  # zipper matrices, len=d+1, elm_shape=stack_shape+(rAi, rBi)
```
   The scan body's signature:
```python
def _tt_zipper_step(
        Z:     NDArray,                      # carry: stack_shape+(rAi, rBi)
        GA_GB: typ.Tuple[NDArray, NDArray],  # (A_i, B_i): stack+(rAi,ni,rA(i+1)) ; stack+(rBi,ni,rB(i+1))
) -> typ.Tuple[NDArray, typ.Tuple[NDArray]]:   # (next carry, (Z,))
```
3. **Checking today:** none in the function itself. Spread over its helpers:
   - `_tt_zipper_start` (4 lines): an open leg needs `rA0 == rB0`; message `'an open boundary leg is contracted between the two chains, so its sizes must agree; got %d and %d'`.
   - `tt_boundary_vector` (4 lines): wrong vector shape. It runs once per chain, so an array closes both legs and forces `rA0 == rB0 == len(b)`.
   - `tt_boundary_is_open`: type and string.
   - `ragged_scan._common_length`: `'ragged_scan: the sequences have different lengths %s'`.

   Not checked, though the comments promise it:
   - **`ni` agreement between A and B.** A mismatch is a numpy einsum error, or a silent broadcast when one side is 1.
   - **Equal stacks.** `'...ij,...iak,...jal->...kl'` broadcasts `C=()` against `C=(2,)`.
   - The shape of `start`.
   - That A and B are the same form (both ragged or both uniform). Only `coresA` is inspected.
4. **Where the body reads sizes and structure:**
```python
    is_uniform = is_ndarray(coresA)   # uniform: ONE supercore; ragged: a tuple of cores
    Z0 = _tt_zipper_start(left_boundary, coresA[0], coresB[0]) if start is None else start
```
   In `_tt_zipper_start`:
```python
    if tt_boundary_is_open(boundary):
        if A0.shape[-3] != B0.shape[-3]:
        ...
        ss = np.broadcast_shapes(A0.shape[:-3], B0.shape[:-3])
        return xnp.broadcast_to(xnp.eye(A0.shape[-3], dtype=A0.dtype), ss + (A0.shape[-3],) * 2)
```
5. **Kinds of logic:**
   - two operands of one kind that must share `n[i]`, `d` and `C` but have independent rank families `rA`, `rB`;
   - a boundary alternative (`'ones' | None | (r,) | C+(r,)`) whose constraint differs by branch: `None` means `rA[0] == rB[0]`; an array means `rA[0] == rB[0] == len`; `'ones'` means no constraint;
   - a second optional argument (`start`) that overrides the first;
   - ragged or uniform in one body, while the annotation `typ.Sequence[NDArray]` says ragged only;
   - a `scan` body whose `'...'` einsum is its only statement about shapes.
6. **What the brief's language can say:**
   - *Can state:* both chains with their own `r` families, a shared `n` and `C`, `len=d+1` on the return, and the boundary alternatives (the "add" row).
   - *Cannot state, or only awkwardly:*
     - The constraints that differ per alternative. `None` ties `rA[0]` to `rB[0]`, which is a fact about the other operands, not about `left_boundary`; a pattern per alternative cannot say that unless one alternative can bind a variable shared with the operands. The parse reports which branch was taken, so the body could state the rest itself.
     - "`start` given ⇒ `left_boundary` not read", and `start`'s own pattern `C+(rA[0], rB[0])`.
     - The ragged or uniform polymorphism: the function would pick a pattern in Python, as section 3 says.
   - *Interesting question:* can one alternative of a boundary pattern carry an equation between two other arguments (`rA[0] == rB[0]` exactly when `None`), or does that stay a line of body code after the parse?

---

## 4. `t3_absorb_weights` (with `t3_weights_consistent`): broadcasting the library accepts on purpose; families of length `d` and `d+1` beside one object

1. **Where and who calls it.** `t3toolbox/backend/algebra/t3_operations.py:411`. Public. 4 call sites: the frontend `t3_absorb_weights` (`tucker_tensor_train.py:5351`), and `t3_linalg.py:659` (`t3_weighted_norm`) and `t3_linalg.py:671,672` (`t3_weighted_inner`). 4 test files. Its validator twin, `t3_weights_consistent` (`t3_operations.py:449`), is called once, by `T3Weights.is_consistent_with` (`tucker_tensor_train.py:5205`).
2. **Signature:**
```python
def t3_absorb_weights(
        x0:      typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores)
        weights: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_weights len=d, tt_weights len=d+1)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # weighted tucker_cores, len=d,   elm_shape=stack_shape+(ni, Ni)
    typ.Tuple[NDArray, ...],  # weighted tt_cores,     len=d,   elm_shape=stack_shape+(ri, ni, r(i+1))
]:
```
   and
```python
def t3_weights_consistent(
        x0:      typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_cores, tt_cores)
        weights: typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]],  # (tucker_weights len=d, tt_weights len=d+1)
) -> bool:                                                                 # True iff shape-consistent
```
3. **Checking today:**
   - `t3_absorb_weights` checks nothing (0 lines). Its `'...'` einsums broadcast any compatible weight stack, and `zip` truncates a short weight family silently.
   - `t3_weights_consistent` is 13 lines of a non-raising predicate requiring `w.shape == stack + (n,)`, the stack *exactly*.
   - The frontend guard `_require_t3_weights_consistent` (`tucker_tensor_train.py:5323`) allows the stack to be `()` as well: `'%s: weights stack_shape %s must equal the train stack_shape %s, or be () (one metric broadcast over the whole stack)'`.

   So three statements of one fact disagree:
   - the backend predicate is exact;
   - the frontend guard allows `C` or `()`;
   - the backend operation allows any numpy broadcast, including a `(1,)` stack.

   The weight comments give no shapes at all; the shapes are only in the docstring (`stack_shape+(ni,)`, `stack_shape+(ri,)`).
4. **Where the bodies read sizes:** in `t3_weights_consistent`:
```python
    d = len(tucker_cores)
    if len(tucker_weights) != d or len(tt_weights) != d + 1:
        return False
    stack = tucker_cores[0].shape[:-2]
    tucker_ranks = tuple(B.shape[-2] for B in tucker_cores)
    tt_ranks = tuple(G.shape[-3] for G in tt_cores) + (tt_cores[-1].shape[-1],)
```
   In `t3_absorb_weights`, sizes are read only implicitly, through `'...i,...io->...io'` and `'...iaj,...j->...iaj'`.
5. **Kinds of logic:**
   - a companion object whose families index the object's edges: `n[i]` for `i < d`, and `r[i]` for `i ≤ d`, so the TT weights cover both boundary legs;
   - broadcasting accepted on purpose (stack `()` against `C`);
   - a helper that exists only to validate, and is a predicate rather than a refusal.
6. **What the brief's language can say:**
   - *Can state:* `tucker_weights: len=d, elm_shape=C+(n[i],)` and `tt_weights: len=d+1, elm_shape=C+(r[i],)` against the T3's own `n` and `r`, including `r[0]` and `r[d]` from the end cores (the "family at a fixed position" addition).
   - *Cannot state:* "stack `C` or `()`". Numpy broadcasting is in "stays out"; the "size 1 on a marked stack" form (`~`) covers a `1` against a size, not an absent group. Section 6 lists this case as a known refusal risk.
   - *Interesting question:* is "the whole stack, or none" a third stack form beside exact and `~`? And which of the three current statements becomes the pattern? Once the pattern exists, `t3_weights_consistent` is a parse that answers a bool instead of raising: does the matcher offer a non-raising mode?

---

## 5. `fv_concatenate`: a sequence of objects with seam constraints

1. **Where and who calls it.** `t3toolbox/backend/algebra/fv_operations.py:280`. Public. 2 call sites: `T3Frame` concatenation (`tangent_vectors.py:643`) and `tv_concatenate` (`tv_operations.py:1052`). The plain-T3 sibling `t3_concatenate` (`t3_operations.py:215`) checks only one seam per pair and not the stacks.
2. **Signature:**
```python
def fv_concatenate(
        frames:  typ.Sequence[typ.Tuple[typ.Sequence[NDArray], ...]],  # pieces (D, U, L, R), in order; equal stacks C
) -> typ.Tuple[typ.Tuple[NDArray, ...], ...]:                          # (D, U, L, R), the stores joined
```
3. **Checking today:** 11 of the 13 body lines are checks. Three raises:
   - `'fv_concatenate needs at least one piece; got none'`;
   - different stacks;
   - `'fv_concatenate: at seam %d the %s basis has size %d on one piece and %d on the next; they must agree'`.

   Not checked:
   - each piece is a well-formed frame (four stores of equal length, ranks that chain inside the piece);
   - at a seam, the `U` cores' bonds against the `L`/`R` sizes;
   - mode sizes are not involved at all.
4. **Where the body reads sizes:**
```python
    stacks = {tuple(f[0][0].shape[:-2]) for f in frames}
    ...
            if a[store][-1].shape[-1] != b[store][0].shape[-3]:
```
5. **Kinds of logic:**
   - a sequence of objects of one kind, each with its own `d_k`, sharing `C`;
   - a constraint between neighbours in the sequence (seam ranks), on two of the four stores;
   - a result whose `d` is the sum of the `d_k`.
6. **What the brief's language can say:**
   - *Can state:* each piece as a frame (a named pattern), and "equal stacks" as one `C` across pieces.
   - *Cannot state:*
     - A sequence of objects, each with its own `d` and families, is not in section 4: the families would be indexed by piece and by mode.
     - The seam equation `rL^{(k)}[d_k] == rL^{(k+1)}[0]` relates the end of one piece's family to the start of the next.
     - The output `d = Σ d_k`.
   - *Interesting question:* does the language get "a list of patterns of one kind", with per-item variables and a relation between neighbours? Or does the function loop in Python, parse each piece, and compare the parse results itself? The second is probably the honest answer, and that seems fine.

---

## 6. `tv_retract`: a frame, centers at stack `C` and coordinates at stack `K+C` filling the frame's slots

1. **Where and who calls it.** `t3toolbox/backend/algebra/tv_operations.py:906`. Public. 4 call sites: `manifold.py:481` and `manifold.py:894`, and `backend/optimization/geometry.py:399,400`. 5 test files. Companion `_add_point_coordinates` (`tv_operations.py:973`).
2. **Signature:**
```python
def tv_retract(
        frame:        typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores. len=d, elm_shape=C+(nDi, Ni)
            typ.Sequence[NDArray],  # up_tt_cores.       len=d, elm_shape=C+(rLi, nUi, rR(i+1))
            typ.Sequence[NDArray],  # left_tt_cores.     len=d, elm_shape=C+(rLi, nDi, rL(i+1))
            typ.Sequence[NDArray],  # right_tt_cores.    len=d, elm_shape=C+(rRi, nDi, rR(i+1))
        ],
        centers:      typ.Tuple[
            typ.Sequence[NDArray],  # Vc, the Tucker centers. len=d, elm_shape=C+(nUi, Ni)
            typ.Sequence[NDArray],  # Hc, the TT centers.     len=d, elm_shape=C+(rLi, nDi, rR(i+1))
        ],
        coordinates:  typ.Tuple[
            typ.Sequence[NDArray],  # tucker_coordinates. len=d, elm_shape=K+C+(nUi, Ni)
            typ.Sequence[NDArray],  # tt_coordinates.    len=d, elm_shape=K+C+(rLi, nDi, rR(i+1))
        ],
        shared_data:  typ.Optional['sharing_module.SharedFrameData'] = None,  # tied retraction (SF-T3)
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],  # tucker_cores (retracted T3, the point's ranks). len=d, stack K+C
    typ.Tuple[NDArray, ...],  # tt_cores. len=d, stack K+C
]:
```
3. **Checking today:** none (0 lines), nor in `fv_point_cores` ("this function checks nothing") or `_add_point_coordinates`. Errors would surface deep inside `tv_to_t3`'s `concatenate` calls or in `t3svd`. Not checked:
   - the frame's internal fit;
   - the centers and coordinates filling the frame's slots;
   - `K+C` ending in `C`;
   - `shared_data` belonging to this frame.
4. **Where the body reads sizes:**
```python
    down_tucker_cores, point_tt_cores = fv_operations.fv_point_cores(frame, centers)
    ...
    down_ranks = tuple(D.shape[-2] for D in down_tucker_cores)
    tt_ranks = tuple(G.shape[-3] for G in point_tt_cores) + (point_tt_cores[-1].shape[-1],)
```
   In `_add_point_coordinates`, `tt_coordinates[-1] + centers[1][-1]` relies on `K+C` broadcasting against `C`. Further down in `tv_to_t3`:
```python
    ss = tucker_coordinates[0].shape[:-2] # stack_shape = K + C
```
5. **Kinds of logic:**
   - a frame `(D, U, L, R)` with its internal fit;
   - two objects filling the frame's slots: centers at `C`, coordinates at `K+C`;
   - the tangent stack `K` over the base-point stack `C`;
   - a return whose ranks are read from the frame (`nD[i]`, and `rL[0..d-1]` plus `rR[d]`);
   - an optional companion dataclass (`SharedFrameData`, fields with stack `C`, static `groups`).
6. **What the brief's language can say:**
   - *Can state:* this is the "fits today" row almost exactly ("the tie between a frame and what sits in its slots; the stacks"). The three named patterns (frame, centers, coordinates) share `d`, `C`, `nD`, `nU`, `rL`, `rR`, `N`, and `K` is free.
   - *Cannot state as written:*
     - The return's TT ranks mix two families: `rL[i]` for `i < d`, and `rR[d]` at the right end, because the point's cores are `L[0..d-2], Hc[d-1]`.
     - The fields of `shared_data`: a dataclass, not a tuple.
   - *Interesting question:* the cleanest test of named patterns stated once. Does one call parse `frame`, `centers` and `coordinates` with `C` bound by the first and `K` solved as "the coordinates' stack minus `C`"? That replaces `_tangent_stack_split` (`tv_operations.py:692`), a helper that exists only to read sizes. A second question: do dataclass arguments get patterns?

---

## 7. `tv_to_dense`: boundary vectors with three stacks; a return whose axes depend on which legs are open

1. **Where and who calls it.** `t3toolbox/backend/algebra/tv_operations.py:54`. Public. One library call site: `T3Tangent.to_dense` (`tangent_vectors.py:1527`). 10 test files. Companion `_over_stack` (`tv_operations.py:91`, private, 3 call sites).
2. **Signature:**
```python
def tv_to_dense(
        frame:      typ.Tuple[
            typ.Sequence[NDArray],  # down_tucker_cores
            typ.Sequence[NDArray],  # up_tt_cores
            typ.Sequence[NDArray],  # left_tt_cores
            typ.Sequence[NDArray],  # right_tt_cores
        ],
        coordinates: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_coordinates
            typ.Sequence[NDArray],  # tt_coordinates
        ],
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rL0,), C+(rL0,) or K+C+(rL0,)
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rRd,), C+(rRd,) or K+C+(rRd,)
) -> NDArray:  # dense tangent vector. shape=K+C+[rL0]+(N0,...,N(d-1))+[rRd]
```
   and the helper:
```python
def _over_stack(
        boundary:  typ.Union[NDArray, None, typ.Literal['ones']],   # a boundary argument; an array (r,) or a trailing part of stack+(r,)
        stack:     typ.Tuple[int, ...],                             # the coordinates' stack K + C
) -> typ.Union[NDArray, None, typ.Literal['ones']]:                 # an array broadcast to stack + (r,); the rest as given
```
3. **Checking today:** none in the body. The only check is reached deep down: `t3_to_dense_chain` calls `tt_boundary_vector`, which raises `'the %s boundary vector has shape %s; the leg needs shape (%d,) or stack_shape + (%d,) = %s'`, worded in `stack_shape` (meaning `K+C`) after `_over_stack` has already broadcast.
   - `_over_stack` accepts "a trailing part of stack+(r,)", which is any numpy-broadcastable suffix, for example `K[1:]+C+(r,)`. That is more than the three alternatives the comment names.
   - The frame and coordinate comments give no shapes at all (the shapes are in other functions' comments).
   - The sibling `tv_squash_tails` (`tv_operations.py:991`) accepts only `(r,)` or `C+(r,)` for the same kind of argument.
4. **Where the body reads sizes:**
```python
    tucker_coordinates, tt_coordinates = coordinates
    left_boundary, right_boundary = (_over_stack(b, tucker_coordinates[0].shape[:-2])
                                     for b in (left_boundary, right_boundary))

    num_cores = len(tucker_coordinates)
```
   In `_over_stack`:
```python
    if boundary is None or isinstance(boundary, str) or np.ndim(boundary) <= 1:
        return boundary
    ...
    return xnp.broadcast_to(boundary, tuple(stack) + boundary.shape[-1:])
```
5. **Kinds of logic:**
   - boundary arguments with three array stacks (`()`, `C`, `K+C`), plus `None` and `'ones'`;
   - a return with optional terms `[rL0]` and `[rRd]`, present exactly when the matching boundary is `None`;
   - a helper that does numpy broadcasting as its whole job;
   - an internal mixed-stack T3. Each term from `fv_to_t3` has one core at `K+C` and the rest at `C`, and `t3_to_dense` accepts that through `t3_broadcast_to_common_stack` (`t3_operations.py:39`).
6. **What the brief's language can say:**
   - *Can state:* the boundary as alternatives `'ones' | None | (rL[0],) | C+(rL[0],) | K+C+(rL[0],)` (the "add" row), and the return `K+C+[(rL[0],)]+(N[0],…)+[(rR[d],)]` as optional terms.
   - *Cannot state:*
     - That each bracketed term is present *iff* a particular alternative was chosen for a particular argument. The brief has optional terms and alternatives, but no link between them. Since the output seam is checked only in A2, that link matters to the A2 test mode, not to the run-time parse.
     - `_over_stack`'s "any trailing part" (broadcasting, which stays out).
   - *Interesting question:* is the presence of an optional term in a return pattern keyed to "which alternative was given" for an input? And is `K+C` (not only `C`) a legitimate boundary stack in the frame family, given that `tv_squash_tails` refuses it?

---

## 8. `t3svd`: a scalar or a sequence of length `d`; sharing labels; a flag that adds a precondition; return spectra of lengths `d` and `d+1` (expected to be hard)

1. **Where and who calls it.** `t3toolbox/backend/algebra/t3_svd.py:35`. Public. About 30 call sites in 14 files: the frontend (`tucker_tensor_train.py` ×8, `uniform_tucker_tensor_train.py` ×5, `tangent_vectors.py` ×2), `tv_retract`, `ranks.compute_continuation_ranks`, `t3_linalg.t3m_*` and others.
2. **Signature:**
```python
def t3svd(
        x:                 typ.Tuple[
            typ.Tuple[NDArray,...], # tucker_cores
            typ.Tuple[NDArray,...], # tt_cores
        ],
        max_tt_ranks:      typ.Sequence[int] = None,  # len=d+1
        max_tucker_ranks:  typ.Sequence[int] = None,  # len=d
        rtol:              float = None,
        atol:              float = None,
        assume_orthogonal: bool = False,
        sharing:           typ.Sequence = None,       # len=d, static; group labels (None = unshared)

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(r0,) or stack_shape+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',  # shape=(rd,) or stack_shape+(rd,)
) -> typ.Tuple[
    typ.Tuple[
        typ.Tuple[NDArray, ...],  # new_tucker_cores
        typ.Tuple[NDArray, ...],  # new_tt_cores
    ],
    typ.Tuple[NDArray,...], # Tucker singular values, len=d
    typ.Tuple[NDArray,...], # TT singular values, len=d+1
]:
```
3. **Checking today:** about 3 lines of its own, plus three helpers.
   - The conditional precondition. With `assume_orthogonal` and `d > 1`:
```python
        tt_operations.tt_require_open_or_size_one(right_boundary, x[1][-1].shape[-1], 'right',
                                                  't3svd(assume_orthogonal=True)')
```
   - `ranks.normalize_max_ranks` (4 lines): `'max-rank sequence has length %d, expected %d'`. It also accepts `None`, an int, or a sequence with `None` entries, so the annotation `typ.Sequence[int]` and the `len=d+1` comment both understate it.
   - `sharing.validate_sharing`: length `d`, hashable labels, and equal `N[i]` within a group (`'modes in a sharing group must have equal mode sizes ...'`).
   - `truncated_svd`'s stack-with-`rtol` refusal, reached deep inside.

   Not checked: the T3 itself (equal lengths, chaining ranks, one stack).
4. **Where the body reads sizes:**
```python
    num_cores = len(x[0])
    ...
    max_tucker_ranks = ranks.normalize_max_ranks(max_tucker_ranks, num_cores)
    max_tt_ranks = ranks.normalize_max_ranks(max_tt_ranks, num_cores + 1)

    if sharing is not None:
        shape = tuple(B.shape[-1] for B in x[0])
        groups = sharing_module.validate_sharing(sharing, shape)
```
5. **Kinds of logic:**
   - "a scalar or a sequence of length `d`" (and of `d+1`), with `None` entries;
   - static hashable labels of length `d` that induce an equality constraint within a group on a per-mode family. Here that is `N[i]`; `t3_tie_tucker_factors` (`sharing.py:306`) adds `n[i]` through `_validate_group_tucker_ranks:192`, a helper that exists only to validate;
   - a flag (`assume_orthogonal`) that adds "the right leg is open or of size 1";
   - `rtol`/`atol` that forbid a stack (inherited from `left_svd`);
   - return families whose entry sizes depend on the values.
6. **What the brief's language can say:**
   - *Can state:* `x` as a T3; the boundaries as alternatives; `sharing` as `len=d`; the return lengths `d` and `d+1`.
   - *Cannot state:*
     - "int, or `len=d` sequence of int or None" is an alternative of a scalar and a sequence. It is probably expressible with the alternatives addition, if alternatives may be of different sorts.
     - "within each group of `sharing`, `N[i]` is equal". The partition comes from a *value*, so this is a constraint across entries of a family indexed by data.
     - The flag-conditional precondition.
     - The value-dependent output sizes.
   - *Interesting question:* where does the parse stop and the body begin? A likely answer is: parse structure (`x`, boundaries, lengths), then let `validate_sharing` and the flag's precondition run as lines on the result. If so, the workshop should say so explicitly, because 280 boundary functions will face the same "parse, then one more line" shape.

---

## 9. `t3_to_ut3`: a converter from ragged to uniform; integer arguments bounded by sizes; masks as output

1. **Where and who calls it.** `t3toolbox/backend/algebra/ut3_conversions.py:33`. Public. 3 call sites: the frontend `UniformTuckerTensorTrain` (`uniform_tucker_tensor_train.py:623`), `backend/sampling/sampling_variables.py:2369`, and `ut3_conversions.py:188` (`ut3_corewise_from_t3`). 7 test files.
2. **Signature:**
```python
def t3_to_ut3(
        x: typ.Tuple[
            typ.Sequence[NDArray],  # tucker_cores, len=d, elm_shape=stack_shape+(ni, Ni)
            typ.Sequence[NDArray],  # tt_cores,     len=d, elm_shape=stack_shape+(ri, ni, r(i+1))
        ],
        N: int = None,              # padded mode dim   (default max(Ni)); pass to force a larger pad
        n: int = None,              # padded Tucker rank (default max(tucker_ranks))
        r: int = None,              # padded TT rank    (default max(tt_ranks))
) -> typ.Tuple[
    NDArray,                          # tucker_supercore, shape=(d,)+stack_shape+(n,N)
    NDArray,                          # tt_supercore,     shape=(d,)+stack_shape+(r,n,r)
    typ.Tuple[int, ...],              # shape = (N0,...,N(d-1)), static int tuple
    typ.Tuple[NDArray, NDArray],      # (tucker_edge_mask, tt_edge_mask), HOST bool, static
]:
```
3. **Checking today:** 2 lines, `require_pads_cover`, giving `'padded size %s=%d is too small: this object needs %s >= %d.%s'`, with a hint pointing to `resize`/`t3svd`.

   Not checked:
   - the ragged input fits (`n[i]` equal between Tucker and TT cores, ranks chain, one stack). A mismatch surfaces in `tt_change_core_shapes`/`pad_or_truncate` or silently pads.
   - The mask shapes are not in the return comment (`(d,)+C+(n,)`, `(d+1,)+C+(r,)`); they are only in `ut3_make_masks`'s comment.
4. **Where the body reads sizes:**
```python
    tucker_cores, tt_cores = x
    stack_shape = tucker_cores[0].shape[:-2]
    ones_stack = np.ones(stack_shape, dtype=int)  # np: ranks are mask (host) metadata, not supercore data

    shape        = tuple(B.shape[-1] for B in tucker_cores)
    tucker_ranks = np.stack([B.shape[-2] * ones_stack for B in tucker_cores])                  # (d,)   + stack
    tt_ranks     = np.stack([G.shape[-3] * ones_stack for G in tt_cores]
                            + [tt_cores[-1].shape[-1] * ones_stack])                            # (d+1,) + stack

    d = len(shape)
    N = max(shape)                if N is None else N
    n = int(np.max(tucker_ranks)) if n is None else n
    r = int(np.max(tt_ranks))     if r is None else r
```
5. **Kinds of logic:**
   - a converter between forms;
   - integer arguments that are padded widths, with defaults computed as maxima over a family and a constraint `≥ max`;
   - an output in the uniform form (leading mode axis, host masks, a static shape tuple);
   - a name clash: the argument `n` (a padded width) and the family `n[i]` (Tucker ranks) share a letter, as do `N` and `N[i]`, and `r` and `r[i]`.
6. **What the brief's language can say:**
   - *Can state:* the input as the ragged T3 pattern, and the parse returns `N`, `n`, `r` as families. The `max` and `≥` belong to the body.
   - *Cannot state:*
     - An inequality between an integer argument and a family (`N ≥ max N[i]`): the brief has no inequalities.
     - Defaults derived from a parse.
     - The scalar `n` and the family `n[i]` cannot share a name in one parse result (`s['n']` would be ambiguous).
   - *Interesting question:* the naming collision in the parse result. On the uniform side the padded widths are the shape's only sizes (decision 3). Does a uniform pattern write `n` (padded) where a ragged one writes `n[i]`, and what is `s['n']` when one call parses both forms?

---

## 10. `utv_corewise_inner`: uniform coordinates over `K+C` with masks; a run-time integer that splits a concatenated stack

1. **Where and who calls it.** `t3toolbox/backend/algebra/utv_operations.py:400`. Public. 6 call sites:
   - `uniform_tangent_vectors.py:1274` (`UT3Tangent.coordinate_dot`);
   - `backend/optimization/geometry.py:933` and `geometry.py:1234`;
   - `corewise_vectors.py:551`;
   - `utv_operations.py:840` and `utv_operations.py:856` (`ufv_weighted_norm`/`ufv_weighted_inner`).
2. **Signature:**
```python
def utv_corewise_inner(
        coordinates_a:  typ.Tuple[NDArray, NDArray],  # (V, H), supercore stack = K + C
        coordinates_b:  typ.Tuple[NDArray, NDArray],  # (V, H), the same shapes
        shape:          typ.Sequence[int],            # (N0,...,N(d-1))
        masks:          typ.Tuple,                    # (down, up, left, right) of the legs, each (d,)+K+C+(size,); HOST
        n_stack:        int,                          # number of leading stack axes (K + C) to keep; 0 -> a scalar
) -> NDArray:                                         # coordinate inner product, shape=(K+C)[:n_stack]
```
3. **Checking today:** none in the body. Downstream, `ufv_apply_coordinates_masks` runs `require_concrete_masks` (host, not traced) and then `reshape`s each mask to the supercore's stack; a mismatch is a numpy reshape error.

   Not checked:
   - `coordinates_b` has "the same shapes". `sa * sb` broadcasts, so `K=(1,)` against `K=(3,)` passes silently (section 6 names this risk).
   - `0 ≤ n_stack ≤ len(K+C)`.
   - `len(shape) == d`.
4. **Where the body reads sizes:**
```python
        total = total + xnp.sum(sa * sb, axis=(0,) + tuple(range(1 + n_stack, sa.ndim)))
```
   In `ufv_apply_coordinates_masks`:
```python
    d = tucker_coordinates_supercore.shape[0]
    ss = tucker_coordinates_supercore.shape[1:-2]
    nU = tucker_coordinates_supercore.shape[-2]
    N = tucker_coordinates_supercore.shape[-1]
    rL = tt_coordinates_supercore.shape[-3]
    nD = tt_coordinates_supercore.shape[-2]
    rR = tt_coordinates_supercore.shape[-1]
```
5. **Kinds of logic:**
   - a uniform twin: supercores with a leading mode axis `(d,)`, padded widths, and host boolean masks carrying the full `K+C` stack;
   - two operands that must match exactly but would broadcast;
   - the static `shape` tuple beside the arrays;
   - an integer that cuts a prefix out of the concatenation `K+C`, a split that does not respect the `K`/`C` boundary;
   - the four masks are the frame's masks after the gauge shift (`left[:-1]`, `right[1:]`), so each has length `d`, not `d+1`.
6. **What the brief's language can say:**
   - *Can state:* both coordinate supercores with `(d,)+K+C+(nU,N)` and `(d,)+K+C+(rL,nD,rR)`, one `K` and `C` for both; the masks' shapes `(d,)+K+C+(width,)` (container only, per decision 3); `shape: len=d`.
   - *Cannot state:*
     - The return `(K+C)[:n_stack]`: slicing a block concatenation by a run-time integer.
     - `K` and `C` cannot even be told apart here, since no frame is passed. The function sees only `K+C` as one group, so `n_stack` is the only split. A parse needs a single letter for "the coordinates' stack" or a `given=` length.
   - *Interesting question:* when a function cannot distinguish `K` from `C` (no frame among its arguments), does its pattern use one merged group? Is a return like `(K+C)[:n_stack]` a pattern at all, or a line in the docstring?

---

## 11. `fv_require_legs_open_or_size_one`: exists only to validate; ragged or uniform in one body; reads mask values (expected to be hard)

1. **Where and who calls it.** `t3toolbox/backend/algebra/fv_operations.py:172`. Public. 16 call sites:
   - frontend: `tangent_vectors.py:292,319,351` and `uniform_tangent_vectors.py:297,341`;
   - `tv_operations.py:137,199,393,441,865`;
   - `utv_operations.py:455,520,571,619`;
   - `ufv_operations.py:734` and `fv_operations.py:1055`.

   It is the "each boundary leg open or of size 1" precondition of tier 2.
2. **Signature:**
```python
def fv_require_legs_open_or_size_one(
        frame:           typ.Tuple,                                        # ragged (D, U, L, R), or uniform frame .data
        left_boundary:   typ.Union[NDArray, None, typ.Literal['ones']],
        right_boundary:  typ.Union[NDArray, None, typ.Literal['ones']],
        who:             str,                                              # the caller, for the message
) -> None:
```
3. **Checking today:** the whole body (about 20 lines) is checking. Two raises:
   - an array: `'%s takes no closing vector (%s_boundary is an array): ...'`;
   - `'ones'` on a wide leg: `"%s: the %s boundary leg has size %d, and %s_boundary='ones' would close it with ones, which the coordinate metric and the gauge cannot see through. ..."`.

   Not checked: that `frame` is a frame at all. Any 6-tuple is read as uniform, anything else as ragged.
4. **Where the body reads sizes and structure:**
```python
    if len(frame) == 6:                                               # uniform: (D, U, L, R, shape, masks), HOST masks
        left_size = int(np.max(np.asarray(frame[5][2])[0].sum(axis=-1), initial=0))
        right_size = int(np.max(np.asarray(frame[5][3])[-1].sum(axis=-1), initial=0))
    else:
        left_size, right_size = int(frame[2][0].shape[-3]), int(frame[3][-1].shape[-1])
```
5. **Kinds of logic:**
   - ragged or uniform told apart by the tuple's length;
   - on the uniform side, a leg's true size is the largest count of mask values over the stack;
   - a precondition across two boundary arguments, with three outcomes (`None` passes, `'ones'` passes iff size ≤ 1, an array always refuses);
   - a helper that exists only to validate, with a `who` parameter carrying the caller's name.
6. **What the brief's language can say:**
   - *Can state:* on the ragged side, the alternatives' "which one was given" result plus `rL[0]` and `rR[d]` from the frame pattern would make this "one line on the result", as decision 2 says.
   - *Cannot state:*
     - On the uniform side, the size it needs is a count of mask values, which decision 3 keeps out of the parse.
     - "Ragged or uniform" by tuple length is the case where "the function picks the pattern in Python"; here the function cannot pick without inspecting the argument.
   - *Interesting question:* this is the test of decision 3. On the ragged side the function dissolves into the parse; on the uniform side it still needs the mask helpers. Does it survive as a uniform-only helper, and does its ragged half disappear? It also decides whether "open or size 1" is a pattern form or a predicate on the parse result. 16 call sites depend on the answer.

---

## 12. `ut3_boundary_vector`: a uniform leg whose argument's size is a count of mask values (expected to be the hardest)

1. **Where and who calls it.** `t3toolbox/backend/algebra/ut3_masking.py:117`. Public. 9 call sites in 5 functions, each calling it once per leg:
   - `ut3_squash_tails` (`ut3_operations.py:92,93`);
   - `ut3_zipper_boundary` (`ut3_linalg.py:172,173`);
   - `utv_squash_tails` (`utv_operations.py:880`);
   - `ut3_to_dense` (`ut3_conversions.py:124,125`);
   - `ufv_squash_tails` (`ufv_operations.py:284,285`).

   Companion `ut3_end_slots` (`ut3_masking.py:97`, public, a mask reader).
2. **Signature:**
```python
def ut3_boundary_vector(
        boundary: typ.Union[NDArray, None, typ.Literal['ones']],  # a boundary argument; an array has shape (k,) or C+(k,)
        end_mask: NDArray,                                        # HOST bool, shape=C+(r,): the leg's end mask
        side:     typ.Literal['left', 'right'],                   # which end
        like:     NDArray,                                        # a supercore: gives the dtype and numpy or jax
) -> typ.Optional[NDArray]:  # the closing vector at the padded slots, shape=C+(r,), zero off the real slots; None if open
```
3. **Checking today:** about 6 lines here plus 4 in `ut3_end_slots`.
   - Here: the wrong string or type goes through `tt_boundary_is_open`. A wrong length raises `'the %s boundary vector has shape %s; the leg has %d real slots, so it needs shape (%d,) or stack_shape + (%d,) = %s'`.
   - In `ut3_end_slots`: a real length that differs across the stack raises `'the %s boundary leg has different real lengths across the stack (%s); a closing vector or an open leg needs one length'`.

   Not checked: `end_mask` is boolean and host (`np.asarray` silently converts); `like`'s stack against `C`.
4. **Where the body reads sizes:**
```python
    E_Ckr = ut3_end_slots(end_mask, side)
    stack_shape, k = E_Ckr.shape[:-2], E_Ckr.shape[-2]
```
   In `ut3_end_slots`:
```python
    counts = np.asarray(end_mask).sum(axis=-1)
    if counts.size and not np.all(counts == counts.flat[0]):
    ...
    k = int(counts.flat[0]) if counts.size else 0
```
5. **Kinds of logic:**
   - a boundary argument on the uniform layer;
   - the argument's size `k` is the true leg length, which is a count of mask values, and must agree across the stack;
   - the return has the padded width `r`, not `k`;
   - a host-bool mask argument;
   - an argument (`like`) that is there only for dtype and backend;
   - a `side` literal that picks which end.
6. **What the brief's language can say:**
   - *Can state:* `end_mask: C+(r,)` (container), the alternatives `'ones' | None | (k,) | C+(k,)` with `k` free, and the return `C+(r,)`.
   - *Cannot state:* what binds `k`. Under decision 3 it comes from mask values, so the pattern leaves `k` unconstrained and this function's only real check stays in the body. "HOST bool" is a dtype and placement fact; the brief's language has no slot for it, though comments already write it.
   - *Interesting question:* the sharpest form of decision 3. Either a uniform boundary pattern has a free `k` that the body pins from the masks, or the language gets "a size counted from a mask", which ties it to host masks and so to Part 2's traced-masks idea. Of all the candidates here, this one most needs a decision.

---

## Proposed workshop order (simplest first)

| # | Function | Why at this position |
|---|---|---|
| 1 | `t3_zeros` | Integers only; one object built from families; settles whether int sequences bind `N`, `n`, `r` for a return. |
| 2 | `left_svd` | One array; forces the question of the anonymous `...` and a free output size before anything is coupled. |
| 3 | `t3_absorb_weights` (+ `t3_weights_consistent`) | One object plus a companion of `d` and `d+1` families; the first deliberate broadcast (stack `()`). |
| 4 | `tt_zipper_left_to_right` (+ `_tt_zipper_start`, `_tt_zipper_step`) | Two operands with partial agreement; first boundary alternatives; a scan body; ragged/uniform polymorphism. |
| 5 | `fv_concatenate` | A sequence of objects with neighbour constraints: tests whether lists are in the language or in the body. |
| 6 | `tv_retract` | The frame/centers/coordinates tie with `K` over `C`: the language's home ground, with named patterns. |
| 7 | `tv_to_dense` (+ `_over_stack`) | Boundaries with three stacks and optional return terms keyed to them; internal mixed-stack T3s. |
| 8 | `t3svd` | Scalar-or-sequence, sharing groups, a flag-conditional precondition: where the parse ends and body lines begin. |
| 9 | `t3_to_ut3` | First uniform output: padded widths versus families, inequalities, and the `n` versus `n[i]` naming collision. |
| 10 | `utv_corewise_inner` | Uniform input with masks; `K+C` indistinguishable; a prefix slice in the return. |
| 11 | `fv_require_legs_open_or_size_one` | Ragged-or-uniform by inspection; the ragged half dissolves, the uniform half reads masks (decision 3, first form). |
| 12 | `ut3_boundary_vector` | An argument size defined only by mask counts (decision 3, sharpest form). |

---

## Kinds of type logic in this territory that no candidate covers

- **Per-core stacks within one object.** `t3_broadcast_to_common_stack` (`t3_operations.py:39`), comment `each shape = stack_i + (n, N)`. `t3_to_dense` accepts such a T3 through it. Mixed-stack T3s are made on purpose by `fv_to_t3` terms.
- **A return shaped as a tree over the stack, and tree depth as a type.** `ut3_to_t3` (`ut3_conversions.py:205`) returns one T3 when unstacked and a nested tuple when stacked. Also `t3_unstack`, `tv_unstack_frame_stack`, and `tv_stack_frame_stack` (`n_frame = stacking.tree_depth(paired_tree) - 3`), and all of `stacking.py`.
- **An argument that changes the return's kind, not just its shape.** `t3_sum` (`t3_operations.py:340`): `axis` covering every mode returns an array; otherwise it returns T3 data.
- **Size arithmetic in return comments.** `t3_pushforward` (`t3_operations.py:114`, `K+C+(2ni, Ni)`, ends `r0` and `rd` kept); `t3_add` (ranks summed); `t3_sum_stack` (ranks times `S`); `ufv_frame_widths` (`ufv_masking.py:51`: `min(n, N, r*r)`).
- **`contract` and `jet_contract` themselves** (`contractions.py:368`, `:740`). The type is the run-time string, and `_solve_group_lengths` is already a parser of grouped shapes (exact RREF over group lengths, `len_<G>=` as `given`). They are better treated as the matcher's sibling than as its subject, and decision 1 concerns them.
- **`ragged_scan` and `ragged_map`** (`common.py:153`, `:230`): callable arguments, a `CarryType` TypeVar, only length agreement; the scan bodies' shapes are stated by their callers.
- **Arbitrary trees.** `corewise_*` (`corewise.py`) take `NDArrayTree` with "same tree structure", an optional mask tree broadcast to each leaf, and `n_stack` (`corewise_stack_dot:226`).
- **Dataclass companions as arguments.** `SharedFrameData`, `LiftFactors`. `_check_lift_lengths` (`tv_operations.py:495`) is a validate-only helper that checks `d` Tucker and `d-1` bond factors against a frame.
- **Broadcasting "without growing".** `_check_gauge_scale_shape` (`tv_operations.py:889`): a scalar, `C` or `K+C`, accepted by `np.broadcast_shapes`.
- **Uniform supercores whose two bond legs have different padded widths** (the up store `(rL, n, rR)`, `_tt_squash_tails_uniform`, `tt_operations.py:166`), against the `(r,n,r)` assumed elsewhere. Gappy (non-prefix) masks after `+` and `×` (`ut3_to_t3`'s docstring).
- **Interpreter-like helpers in the frame algebra.** The message-passing steps in `padded_frames.py` and `uniform_padded_frames.py` (`_left_message_step`, `_u_left_edge_step`, ...) do real mathematics on pieces their caller assembled. I did not read them closely enough to propose one.
- **Spaces.** No signature comment in `algebra/` or `base/` declares a space today, so the language's name and space parts have no worked example from this territory.

