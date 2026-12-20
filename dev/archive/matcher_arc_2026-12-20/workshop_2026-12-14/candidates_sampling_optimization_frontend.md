# Worked examples for the matcher workshop: sampling, optimization, reference and frontend

Twelve candidates, read in the code on branch `graded-messages` (nothing was changed or run). They are listed in the order I propose for the workshop, simplest first. Each candidate follows the brief's six-point format. Line numbers are as of today.

## Corrections to the brief

The first two corrections bear directly on the design.

- **The bar form of kind-generic comments does not occur.** There are no trailing comments of the form `probe: ... | apply: ... | entries: ...` in the library. Kind-generic comments are written with semicolons, for example `# one per block: probe (d,)+F, apply F, entries ();` or `# z[i]. probe F+W+(Ni,); apply F+W; entries W`:
  - 48 such lines are in `backend/reference/sampling_definitions.py`.
  - About 13 are elsewhere, in `sampling_steps`, `jets`, `fitting`, `uniform_fitting` and `data_preparation`.
  - Many more are in docstrings ("probe: ``z[i]``, shape=F+W+(Ni,); apply: shape=F+W; entries: shape=W").

  The reader will have to accept `;` and `,` as the separator between kinds, and a kind name with or without a colon.
- **In `jet_contract` the jet group `P` is not one size across operands.** Each operand "has jet sizes of its own and is zero beyond them" (`contractions.py:752`). So a `jet_contract` string pins the number of P axes (through `lens.P`) but not their sizes. Principle 4 ("a body made of contraction strings is parsed by them") therefore holds for `W`, `K`, `C` and the letters, but not for `F` against `min(F_in_i, F)`. See candidate 1.
- **The dense reference refuses a stack `C`.** `_setting` raises "the dense reference has no stack C" (`sampling_definitions.py:307`). Its comments omit `C` throughout, for example `(r0,) | W+(r0,)` and `F+W+(Ni,)`. Checking them against the engine's table needs `C=()` substituted. See candidate 10.
- **Counts confirmed:** `HeldVariables` has 41 slots and `_SHAPES` has 40 rows. `_read_setting`, `_read_K` and `_bonds` exist as the brief says; they are covered inside candidate 12.

---

## 1. `nu_step`: one site, one `jet_contract`

1. **Where and who.** `t3toolbox/backend/sampling/sampling_steps.py:107`, private. It is called by four rows of the engine's graph: `nu`, `nu_L`, `nu_tilde`, `nu_L_tilde` (`sampling_variables.py:479, 481, 603, 607`). The engine dispatches it by name through `getattr(sampling_steps, step_name)` in `_sweep_body` (`sampling_variables.py:1783`).
2. **Signature.**
```python
def nu_step(
        nu_PWKCb:  NDArray,                 # the carry: the right of bond i+1, F+W+[K]+C+(rb,)
        G_Caib:    NDArray,                 # a TT core, C+(ra, n, rb): R[i] for nu, L[i] for nu_L
        xi_PWCi:   NDArray,                 # the leaf of site i, min(F_in, F)+W+C+(n,)
        *,
        lens:      contractions.GroupLengths,
        order:     typ.Tuple[int, ...],
        form:      str,
) -> NDArray:                               # the right of bond i, F+W+[K]+C+(ra,)
```
   The body is one statement: `contractions.jet_contract('Caib,PWCi,PWKCb->PWKCa', G_Caib, xi_PWCi, nu_PWKCb, lens=lens, order=order, over_orders=form)`.
3. **Checking today.** The function itself checks nothing (0 lines). `jet_contract` pins every group's axis count from `lens` ("an operand with a stray or a missing axis raises"). Not checked:
   - a size of 1 against another size on `a`, `b`, `i` or `C` (decision 1);
   - that `xi`'s jet sizes are at most `F`.
4. **Where it reads sizes.** Nowhere in the body. Whether `K` is present is not read from any array: it is `lens.K`, a static record the engine builds.
5. **Kinds of type logic.**
   - A per-site step: no container and no `len=d`, so the index `i` in the comments is free.
   - The `[K]` on the carry is governed by an external record.
   - The leaf's jet size is `min(F_in, F)`, the carry's is `F`.
   - Basis polymorphism: "R[i] for nu, L[i] for nu_L", so the space of the result follows which store was passed.
   - Tilde reuse: the same step makes `nu_tilde`, and then the carry is stored flipped.
6. **What the language can state.**
   - It can state the shapes as written, `C+(ra,n,rb)` and `F+W+[K]+C+(rb,)`, if `[K]` is an optional term.
   - It cannot read `min(F_in, F)` from these arguments: `F_in` is not an argument and `order` alone fixes `F`.
   - It cannot say that the result is `nu` in the `R` basis or `nu_L` in the `G` basis depending on which core came in. That is the name and space part, and it is decided by the caller.

   **Interesting question.** Is the contraction string the whole parse here (principle 4)? If so, the comments are only signposts, and the string's `P` cannot carry the `min(F_in, F)` fact. That says decision 1 alone does not make a `jet_contract` string exact.

## 2. `index_to_one_hot`: an integer index, sizes given as integers

1. **Where and who.** `t3toolbox/backend/sampling/jets.py:1884`, public and exported from `t3toolbox/__init__.py`. Its one library call is `sampling_steps.w_one_hot_step` (`sampling_steps.py:801`, `jets.index_to_one_hot(index, [np.shape(B)[-1] for B in D])`). It is also used in docs and examples.
2. **Signature.**
```python
def index_to_one_hot(
        index:  typ.Sequence[typ.Union[  # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W exactly (not
                    NDArray,             #   broadcast); a member is an array, an integer or a (nested) list of integers
                    numbers.Integral,
                    typ.Sequence]],
        shape:  typ.Sequence[int],       # the mode sizes N_i, len=d
) -> typ.Tuple[NDArray, ...]:            # e_index: V_i, len=d, elm_shape=W+(Ni,), in the default float dtype
```
3. **Checking today.** About 16 lines in the body, plus `packing._require_index_members` (13 lines, `packing.py:405`), which also converts each member to an array. The checks:
   - the container;
   - the count against `len(shape)`;
   - integer dtype and not bool;
   - one `W`, exactly;
   - on numpy only, each value inside `[-N_i, N_i)`.

   Quoted: `'index_to_one_hot: mode %d has the index or indices %s, outside [%d, %d)'`. Not checked: that `shape` holds integers (it is iterated as is). A jax index cannot be range-checked; out of range it gives a zero vector.
4. **Where it reads sizes.**
   - `if len(index) != len(shape):` (1957)
   - `index = packing._require_index_members(index, 'index_to_one_hot: ')` (1960)
   - `for i, N in enumerate(shape):` and `outside = (index[i] < -N) | (index[i] >= N)` (1964 to 1965)
5. **Kinds of type logic.**
   - An entries index whose dtype is part of the type: integer, not bool.
   - A member may be a non-array (an int or a nested list), whose shape is numpy's reading of it.
   - The per-mode sizes `N_i` are bound from a plain integer sequence, not from an array shape.
   - The output dtype is fixed by the library ("default float"), not by the inputs.
   - A check on values: the range.
6. **What the language can state.**
   - It can state `len=d` and `elm_shape=W` for `index`, if a member's shape is read with `np.shape`.
   - It cannot yet state that `shape` is "the per-mode family `N`" given as integers, so that `N[i]` is bound by a value rather than an axis.
   - It cannot state "an integer dtype, not bool", or "a member is an array, an int or a nested list".
   - It cannot state the range check (a value, not a shape).

   **Interesting question.** Does the language bind a family such as `N` from a non-array argument? Several functions here take mode sizes that way: `shape`, `mode_sizes`, `stack_shape`. If it does, does the parse also convert a nested list into an array, as `_require_index_members` does?

## 3. `pack_vectors`: the converter from ragged to packed

1. **Where and who.** `t3toolbox/backend/sampling/packing.py:216`, public.
   - Frontend: `PackedVectors` (`uniform_tucker_tensor_train.py:219`, `packing.pack_vectors(vectors, N, len(order))`).
   - Backend: `uniform_fitting.pack_batch` (`uniform_fitting.py:137, 140, 141`).
   - It is named in refusal messages across the engine.
2. **Signature.**
```python
def pack_vectors(
        vectors:  typ.Sequence[NDArray],           # len=d, elm_shape=F_in_i+lead+(Ni,); lead agrees across the modes
        N:        typ.Optional[int] = None,        # the packed width, static; None = max(Ni)
        len_P:    int = 0,                         # the number of leading jet axes (their sizes may differ by mode)
) -> NDArray:                                      # (d,)+F_in+lead+(N,): jet axes zero-filled, the edge zero-padded
```
3. **Checking today.** About 30 lines: the container; no mode; `len_P` and `N` are ints; `len_P >= 0`; each member is an array or a number; `ndim >= len_P + 1`; one `lead`; `N >= max(N_i)`. Quoted: `'pack_vectors: every vector must have the stack shape of the first after its %d jet axes: vector %d has shape %s, where the first gives %s'`. Not checked: nothing that the comment promises is left out.
4. **Where it reads sizes.**
   - `lead = tuple(arrays[0].shape[len_P:-1])` (285)
   - `widths = [int(v.shape[-1]) for v in arrays]` (291)
   - `F_in = tuple(max(int(v.shape[j]) for v in arrays) for j in range(len_P))` (299)
5. **Kinds of type logic.**
   - A converter whose input is one form and whose output is the other.
   - The number of jet axes is given by an integer argument (`len_P`), not read from shapes.
   - Per-mode jet sizes `F_in_i` become one `F_in` that is the maximum over the modes.
   - The output width is an argument with a default, `N = max(N_i)`, and an inequality `N >= max(N_i)`.
   - An anonymous group `lead`: it stands for `W` (input jets) or `F+W+C` (probe data with `len_P = 0`).
   - It is "the one packer" of both input jets and probe objects of the type of `z`.
6. **What the language can state.**
   - It can state the input if `lead` is a named group and `len_P` pins the length of the jet group (`given={'len_F_in': len_P}`, as in the sketch).
   - It cannot state the output's `F_in` as the maximum over `F_in_i`: a derived size, not a unification.
   - It cannot state `N >= max(N_i)`, or the default `N = max(N_i)`.
   - It has no single honest space for the output: input jets (`P_in_i⊗V_i`) and probe data (`Y*`) both pass, which is why the comment carries none.

   **Interesting question.** Does the language have derived sizes (max, and an inequality) in an output, or does the output comment stay a signpost here? Also: is `lead` a legitimate named group, or the anonymous `...` the brief keeps out?

## 4. `_CoordinatesAtFrame.__add__` and its checks: frontend, two operands

1. **Where and who.** `t3toolbox/tangent_vectors.py:1298`, public as an operator, through a private base class shared by `T3Tangent` and `T3Cotangent`.
   - `_check_same_frame` (1287) has 9 callers in `tangent_vectors.py` and 2 in `manifold.py`: `MANIFOLD.inner`, `T3Cotangent.pair`, `coordinate_dot`, `allclose`, `stack_tangents`.
   - The uniform twin, `uniform_tangent_vectors.py:1250`, has another 9.
2. **Signature.** None of the four has a trailing comment.
```python
    def __add__(self, other):
        """The sum; both at the same frame."""
```
```python
    def _check_same_frame(self, other, who: str, other_type: typ.Optional[type] = None) -> None:
```
   The class fields (`tangent_vectors.py:1201`):
```python
    frame:        T3Frame
    coordinates:  typ.Tuple[typ.Tuple[NDArray, ...], typ.Tuple[NDArray, ...]]  # (V: len=d, elm_shape=K+C+(nU[i], N[i]); H: len=d, elm_shape=K+C+(rL[i], nD[i], rR[i+1]))
```
3. **Checking today.**
   - `_check_same_frame` (8 lines): the class is identical (a `T3Tangent` plus a `T3Cotangent` raises `TypeError('%s takes a %s, not a %s' ...)`); then `_require_same_frame` (10 lines: the core shapes in every mode, then numerically equal cores in safe mode); then the same `K + C` (`'%s: different stacks K + C: %s and %s'`).
   - On construction, `validate()` (1209) calls `T3Frame.validate` (95 lines, 381 to 475) and `_check_coordinates` (30 lines, 1134), which checks that `V` and `H` fill the frame's slots with `K + C`.
4. **Where it reads sizes.**
   - `full = tuple(np.shape(first)[:-2])` and `K = full[:len(full) - len(C)]` (`_check_coordinates`, 1154 to 1155)
   - `full = self.coordinates[0][0].shape[:-2]` and `return full[:len(full) - len(self.frame_stack_shape)]` (`tangent_stack_shape`, 1240 to 1241)
5. **Kinds of type logic.**
   - A precondition relating two operands: the same frame, structurally and numerically.
   - Vector against covector, as the class (`X` against `X*`).
   - The same stack.
   - A `validate()` that restates the frame's pattern and the slot tie.
   - `K` is the residue of the coordinates' leading axes once `C` is known from the frame.
6. **What the language can state.**
   - It can state `coordinates` against the frame's slots: the tie, `K+C`, and `K` solved from the residue once `C` is known.
   - It can state the two operands' structural agreement (`d`, every size, `K+C`) if one parse unifies both.
   - It cannot state "the same frame" numerically. That is a precondition checked in safe mode only, outside the language by the brief's own division.
   - "A `T3Tangent`, not a `T3Cotangent`" is the class: the space `X` against `X*` would say it, but the class already carries it.

   **Interesting question.** In the frontend, is a parse across two objects (unify `self` and `other`) the right tool, or do named patterns stay per object, with "same frame" kept as a separate check? Note that `_check_coordinates`'s `K`-from-residue is the same deduction as the engine's `_read_K` (candidate 12): one named pattern could serve both.

## 5. `probe_data_metric`: the data metric `Y* -> Y` in either form

1. **Where and who.** `t3toolbox/backend/sampling/jets.py:1067`, public. Library call: `LeastSquaresBatch.data_metric` (`backend/optimization/fitting.py:224`). Also used in docstrings, as in `tv_probe_transpose`'s example.
2. **Signature.**
```python
def probe_data_metric(
        order:            typ.Tuple[int, ...],              # the jet shape; F = tuple(n+1 for n in order)
        r:                RaggedOrPacked,                   # Y*: len=d, elm_shape=F+W+[K]+C+(Ni,); or packed
                                                            #   (d,)+F+W+[K]+C+(N,)
        block_weight:     typ.Optional[NDArray],            # shape=(d,)+F exactly; None = ones
        full_weight:      typ.Optional[RaggedOrPacked],     # in r's form and rank: the mode, F and the edge exact,
                                                            #   each other axis 1 or r's size; None = ones

        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],   # gamma: a number or a 0-d array; None = 1
) -> RaggedOrPacked:                                        # M r: Y, in r's form
```
3. **Checking today.** The body has 2 lines; the helpers about 90:
   - `_read_scale` (4)
   - `_probe_pairs` (54, `jets.py:446`)
   - `_read_jet_axes` (8)
   - `_read_block_weight` (12)
   - `_read_full_weight` (14)

   They check: the jet shape; ragged or packed (a `PackedVectors` refused); each array leads with `F` exactly and has an edge; the block weight is exactly `(d,)+F`; the full weight is in `r`'s form, of `r`'s rank, with mode, `F` and edge exact and each axis between them 1 or `r`'s size; the scale is 0-d. Quoted: `'%s: the block weight has shape %s; the block weight of the %s kind%s has exactly the block shape %s (a block is %s)'`. Not checked, though the comment promises it: that the `d` arrays of a ragged `r` agree on `W+[K]+C`. Each mode is checked alone.
4. **Where it reads sizes.**
   - `F, m = tuple(n + 1 for n in order), len(order)` (463)
   - `d = len(r)` (470)
   - `_read_block_weight(block_weight, (int(np.shape(r)[0]),) + F, 'probe', order, name)` (489)
   - `_read_full_weight`'s positional rule, `a != b and (k < exact_lead or (edge and k == len(r_shape) - 1) or a != 1)` (435)
5. **Kinds of type logic.**
   - Duality on the data side: `Y*` to `Y`.
   - `RaggedOrPacked`: the form of the output follows the input.
   - The block weight, a table over the blocks `(d,)+F`.
   - The full weight: "1 or size" on axes the function cannot name ("the function is not told which of them are W, K or C").
   - An optional `[K]` that the function does not need to locate.
   - A 0-d scalar argument.
6. **What the language can state.**
   - It can state `r` in both forms, if alternatives cover ragged and packed and `F` is solved from `order`.
   - It can state the block weight exactly.
   - It cannot express the full weight's rule as written: "each axis between F and the edge 1 or r's size" with `W`, `[K]` and `C` unresolved. That works only if the function names a middle group, say `X = W+[K]+C`, and a "1 or the size" mark applies to a whole group. Then the group splits are never pinned, which is exactly principle 1's smell.
   - Packed `r` loses `N_i`: only `N` is known.

   **Interesting question.** Can a function stay agnostic about `W+[K]+C` (one opaque middle group) while the language still checks a full weight against it, axis by axis? Or must `probe_data_metric` learn `len(W)`, `len(K)` and `len(C)` from somewhere it does not have today?

## 6. `check_probe_full_weight`: the full weight, with "1 or full" on named stacks

1. **Where and who.** `t3toolbox/backend/sampling/packing.py:805`, public. One caller: `LeastSquaresBatch.check` (`backend/optimization/fitting.py:280`). Its siblings `check_probe_data`, `check_apply_full_weight` and the other three share the body `_check_data`.
2. **Signature.**
```python
def check_probe_full_weight(
        full_weight:  typ.Sequence[NDArray],      # len=d, elm_shape=F+W+C+(Ni,); each W and C axis its size or 1
        sample:       typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,), good
        order:        typ.Tuple[int, ...],        # the jet shape; F = tuple(n+1 for n in order)
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
```
3. **Checking today.** The body has 2 lines. The rest:
   - `_check_data` (50, `packing.py:641`)
   - `_check_against_z` (66, `packing.py:882`), the "one statement of the rule", shared with the engine and the oracle
   - `_require_input_jets` (34, re-reading the sample, which must be "good")
   - `_read_stack` (6)

   Quoted: `'%s of the %s kind%s has shape %s; it is of the type of z, whose array there has shape %s = %s %s: %s'`. Also checked: **"the d arrays have one pattern of size-1 W and C axes"** (`_check_against_z`, 942 to 947), which is what lets them pack into one array. Not checked: the sample's mode sizes against a model's (that is `check_vectors`'s job, run first).
4. **Where it reads sizes.**
   - `C = _read_stack(stack_shape)` (655)
   - `W = _require_input_jets(sample, None, m, 'sample')` (664)
   - `expected = [F + W + C + (int(np.shape(w)[-1]),) for w in sample]` (683)
   - `start = first if 'W' in size_one else first + len(W)` and `tuple(range(start, first + len(W) + len(C)))` (690 to 691)
5. **Kinds of type logic.**
   - The full weight, where a size of 1 is allowed on `W` and `C`; for `y`, on `C` only.
   - **One pattern of size-1 axes across the `d` modes**: a constraint between members of a container.
   - The stack `C` is given as a tuple argument, not read from a frame.
   - `W` and `N_i` come from another argument (the sample) that is a precondition ("good").
   - The rank is exact: never `K`.
6. **What the language can state.**
   - It can state "a size of 1 allowed on a marked stack" (section 4, "Fits today") for `W` and `C`.
   - It can state `F` from `order` and `C` from `stack_shape`, if a group can be bound from a tuple argument.
   - It cannot state that the `d` members share one pattern of 1s. The parse would have to bind "1 or W" per member and then require the same choice across `i`. That is a per-mode family of booleans, not a size.

   **Interesting question.** Is the size-1 pattern a variable of the parse, bound once and shared by every element of the container, like `W`? Or is it a separate check after the parse? `y` and the full weight in the engine (`_check_data_space`) and in the oracle (`_y_metric_y_terms`) rely on the same rule.

## 7. `tv_probe_transpose` and its frontend wrapper: `c` in `Y`, the result in `X*`

1. **Where and who.** `t3toolbox/backend/sampling/probing.py:145`, public. One library caller: `T3Frame.probe_transpose` (`tangent_vectors.py:671`, quoted below), which is a thin delegation. The uniform twin is candidate 8.
2. **Signatures.** The backend:
```python
def tv_probe_transpose(
        frame:             typ.Tuple,                    # the base point: (D, U, L, R)
        ww:                typ.Sequence[NDArray],        # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        c:                 typ.Sequence[NDArray],        # P*⊗V_i, len=d, elm_shape=F+W+[K]+C+[(r0,)]+(Ni,)+[(rd,)]
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],                         # V blocks: X*, len=d, elm_shape=[W]+[K]+C+(nUi,Ni)
        typ.Tuple[NDArray, ...],                         # H blocks: X*, len=d, elm_shape=[W]+[K]+C+(rLi,nDi,rR(i+1))
]:
```
   The frontend:
```python
    def probe_transpose(
            self,
            ww:                typ.Sequence[NDArray],      # input jets: len=d, elm_shape=F_in_i+W+(N[i],)
            c:                 typ.Sequence[NDArray],      # len=d, elm_shape=F+W+[K]+C+[(r0,)]+(N[i],)+[(rd,)]
            order:             typ.Tuple[int, ...] = (),   # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,                # False: keep the sample stack W

            left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
            right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
    ) -> 'T3Cotangent':                                    # stack [W]+[K] over C
```
3. **Checking today.**
   - The backend body checks 1 line (`_require_layout`). Then `jets._flipped_held(c, order, None)` flips `c` *before any check*, handing on "anything else as given", and the engine checks the held `JtJp_seed` against its table (`_check_held` and `_check_form`). Quoted: `'sampling_variables: the held %s has shape %s; expected %s'`.
   - The frontend runs `packing.check_vectors(ww, order, self.shape)`, then delegates, then wraps in `T3Cotangent(self, (V, H))`, which validates `K+C` again.
   - Not checked anywhere: that `c` is in `Y` and not in `Y*`. Passing `r` without the metric is the known misuse ("two examples still pass a Y* where a Y is due").
4. **Where it reads sizes.** The function reads none itself. With no `coordinates`, the engine reads `K` off the held seed as a residue (`sampling_variables.py:1324`):
   `held_K = shape[lead + m + len(W):len(shape) - len(C) - len(legs) - (1 if kind == 'probe' else 0)]`
   That needs `W` (from `ww`), `C` (from the frame), the open legs (from the boundary arguments) and `m` (from `order`).
5. **Kinds of type logic.**
   - Duality on both sides: `c` in `Y` (`P*⊗V_i`), the result in `X*`.
   - "Flipped" storage of the dual jet: the engine's seed is the flip of `c`. The `HeldVariables` comment writes this as a trailing word, `JtJp_seed: ... elm_shape=F+W+K+C+(Ni,), flipped`.
   - A comment that names a registered variable only indirectly (`JtJp`, `JtJp_seed`).
   - `[K]` solved as a residue.
   - The open legs `[(r0,)]` and `[(rd,)]`, present when a boundary argument is `None`.
   - The boundary alternatives with `W+C`.
   - `[W]` present in the output exactly when `sum_over_samples=False`: an optional group switched by a `bool`.
   - The frontend restates the backend's comments with another spelling (`N[i]` against `Ni`) and drops the space.
6. **What the language can state.**
   - It can state everything about `c`'s shape: `[K]` from the residue, `[(r0,)]` tied to `left_boundary`'s alternative `None`.
   - It can state the space `P*⊗V_i` if the vocabulary has it.
   - It cannot state that the presence of `[W]` in the output follows a boolean argument. Only the output seam, a comment checked in tests, may need it.
   - It cannot state that the engine sees `c` flipped (a change of representation inside the function).

   **Interesting question.** Does an optional term `[(r0,)]` take its presence from another argument's alternative (`left_boundary` is `None`)? That is the open-leg tie of section 3. Second question: who parses `c` here, given that this function hands it to the engine unchecked? Principle 2 says this function. Then the engine's held-seed check and `_read_setting`'s residue reading become duplicates.

## 8. `utv_probe_transpose` and `_gauge_masks_over_Knew`: the uniform twin

1. **Where and who.** `t3toolbox/backend/sampling/utv_sampling.py:127`, public. One caller: `UT3Frame.probe_transpose` (`uniform_tangent_vectors.py:626`). `_gauge_masks_over_Knew` (103) is private, with 1 caller through `_remasked_transpose_output` (116), which is used by all three uniform transposes.
2. **Signatures.**
```python
def utv_probe_transpose(
        frame:             typ.Tuple,                    # the base point: UT3Frame .data (D, U, L, R, shape, masks),
                                                         #   stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        c:                 NDArray,                      # P*⊗V_i, packed (d,)+F+W+[K]+C+[(r0,)]+(N,)+[(rd,)]
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | C+(r0,) | W+C+(r0,)
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | C+(rd,) | W+C+(rd,)
):  # -> X*: (V_tilde, H_tilde) at the frame; stack K_new + C
```
```python
def _gauge_masks_over_Knew(
        frame_data,      # UT3Frame .data
        out_supercore,   # a transpose-output coordinate supercore (d,)+K_new+C+(...), pins the stack
):  # -> the 4 coordinate rank masks, each (d,)+K_new+C+(size,)
```
3. **Checking today.**
   - One line (`_require_layout`; quoted: `"%s is the uniform layer's function: its point or frame is supercores ...; for a ragged object call %s"`).
   - `_flipped_held(c, order, 1)` flips the jet axes after the leading mode axis.
   - The engine checks the packed seed against its table. It does not check that a packed `c` was packed for these mode sizes ("one packed for other mode sizes at the same `N` is accepted with no error and read wrongly", from the module docstring).
   - `_masks_over_stack` checks `'coordinate stack %s does not end with the frame stack %s'`.
4. **Where it reads sizes.**
   - `ufv_masking.ufv_coordinate_masks_over_stack(frame_data[5], frame_data[0].shape[1:-2], out_supercore.shape[1:-2])` (112 to 113)
   - In `_masks_over_stack`: `K = tuple(out_stack[:len(out_stack) - len(frame_stack)])`
   - The return has no annotation; the output comment names a new stack `K_new`, which is `W+K` or `K` according to `sum_over_samples`.
5. **Kinds of type logic.**
   - The uniform layer: padded widths only.
   - Masks are host data with a stack of their own (`(d,)+C+(size,)`), broadcast to `(d,)+K_new+C+(size,)`.
   - A packed per-mode argument whose `N_i` are lost.
   - A new stack defined by a flag (`K_new`).
   - A private helper that reads one stack off another object's shape by a fixed trailing count (`[1:-2]` is right for `V`, with 2 core axes).
6. **What the language can state.**
   - It can state the container and the padded shapes: `(d,)+F+W+[K]+C+[(r0,)]+(N,)+[(rd,)]`.
   - It can state the masks' shapes, if host arrays are allowed as arguments.
   - It cannot state the true mode sizes or ranks, which are counts of mask values (decision 3). So a `c` packed for other `N_i` is undetectable by a pattern.
   - It cannot state `K_new` as "`W+K` if not summed, else `K`".

   **Interesting question.** Is `K_new` a group of its own in the output pattern, defined by an alternative keyed on `sum_over_samples`? Or does the output comment stay prose? With the parse in hand, does `_gauge_masks_over_Knew` disappear (principle 4: "a helper that exists to read sizes is replaced by the parse")?

## 9. `LeastSquaresBatch.take`: a function on a batch

1. **Where and who.** `t3toolbox/backend/optimization/fitting.py:322`, a public method.
   - Called by `optimizers.flat_draw` (`optimizers.py:677`, `batch.take(rng.choice(n, size=size, replace=False))`) and by the frontend `fitting.LeastSquaresBatch.take` (`t3toolbox/fitting.py:444`).
   - Helpers: `_W` (298), `_w_axes` (285), `_take_data_space` (548), `_take_W` (526), `_flat_gather` (45).
2. **Signature.**
```python
    def take(
            self,
            indices:  NDArray,                                # int, (b,): flat positions over W; len(indices) static
    ) -> 'LeastSquaresBatch':                                 # the drawn batch, W flattened to (b,)
```
   The fields it reads (class body, 144 to 162):
```python
    kind:             str                                         # 'probe' | 'apply' | 'entries'; static (aux_data)
    order:            typ.Tuple[int, ...]                         # the jet shape, Python ints; entries (); static
    sample:           typ.Union[                                  # P_in_i⊗V_i (the input jets ww) | index^d
                          typ.Sequence[typ.Union[                 #   (entries): ragged len=d (a member of an index
                              NDArray,                            #   an array, an integer or a nested list), or
                              numbers.Integral,                   #   packed (d,)+...
                              typ.Sequence]],
                          NDArray,
                      ]
    y:                typ.Optional[typ.Union[                     # Y*: probe len=d, F+W+C+(Ni,), or packed
                          typ.Sequence[NDArray], NDArray,         #   (d,)+F+W+C+(N,); apply F+W+C; entries W+C (a
                          numbers.Number]] = None                 #   number: 0-d)

    block_weight:     typ.Optional[typ.Union[NDArray, float]] = None   # probe (d,)+F, apply F, entries (); None = ones
    full_weight:      typ.Optional[typ.Union[                          # z's shape, W and C axes 1 or full, in y's
                          typ.Sequence[NDArray], NDArray,              #   form; None = ones
                          numbers.Number]] = None
    minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None   # gamma: n / b on a drawn batch; None = 1
    drawn_indices:    typ.Optional[NDArray] = None                     # int, (batch_size,): the draw, flat over W
```
3. **Checking today.**
   - In `_take_W`, 4 lines: every `W` axis of `y` or the full weight is 1 or its size. Quoted: `'LeastSquaresBatch.take: %s has shape %s, whose axes %d to %d are not the sample stack W = %s (each axis 1 or its size): it is not of the type of z'`.
   - `_W` refuses a sample in neither form; a ragged index is read by `_require_index_members`.
   - Not checked: `indices` is an integer array of rank 1; `y`'s other axes; anything about `C`. The batch is checked against a model only by `check` (candidate 6's family), which `take` does not call.
4. **Where it reads sizes.**
   - `_w_axes`: `return m, np.ndim(self.sample[0]) - m - 1` and `return 1 + m, np.ndim(self.sample) - m - 2` (295 to 296)
   - `_W`: `return tuple(int(n) for n in np.shape(lead)[start:start + n_w])` (314)
   - `take`: `start, n_w = self._w_axes()`, `W = self._W()`, `m = len(self.order)` (369 to 371)
   - `_take_data_space`: `(1 + m) if kind == 'probe' else m` (563)
5. **Kinds of type logic.**
   - A record whose fields are typed by its kind; the kind-generic comments are written with semicolons.
   - Where `W` sits depends on the kind and the form: after the jets in each ragged array, after the mode axis and jets when packed, at 0 in an index member.
   - A size-1 allowance on `W` that changes the output: kept as `(1,)` or gathered to `(b,)`.
   - The output stack `W` becomes `(b,)` with `b = len(indices)`.
   - An integer index argument.
   - A pytree whose `kind` and `order` are static.
6. **What the language can state.**
   - Each field per kind and form, if the pattern is chosen in Python by `kind` (principle: the parser does not guess) and by form (alternatives).
   - It cannot state that the result's `W` is `(b,)` (a new stack derived from another argument's length), or the "kept as `(1,)`" branch.
   - It cannot say that `sample`, `y` and `full_weight` must be read as one record, all against one `W`. A parse of three fields with shared variables would say it, but the fields are reached through `self`.

   **Interesting question.** Does a method on a record parse `self`'s fields at the top, as a named pattern of the record keyed on `kind`? Or does the record get parsed once, when built or checked, so that its methods trust it? Today `__init__` checks only `kind` and `order`.

## 10. `sampling_definitions.z`: the dense reference

1. **Where and who.** `t3toolbox/backend/reference/sampling_definitions.py:2900`, public within the reference module. Its callers are tests only:
   - `tests/test_sampling_apply.py:186`
   - `tests/test_block_sums.py:171, 348`
   - `tests/test_sampling_variables.py:177`
   - `tests/test_engine_data_space.py:175`
2. **Signature.**
```python
def z(
        kind:             str,                               # 'probe' | 'apply' | 'entries'
        frame:            typ.Tuple,                         # (D, U, L, R), each len=d
        sample:           typ.Any,                           # ww (input jets, F_in_i+W+(Ni,)) | index (entries)
        i:                typ.Optional[int] = None,          # the mode, 0 .. d-1 (probe only); None = all of it
        order:            typ.Tuple[int, ...] = (),          # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        *,
        coordinates:      typ.Optional[typ.Tuple] = None,    # (V, H), elm_shapes (nUi,Ni), (rLi,nDi,rR(i+1))
        core_directions:  typ.Optional[typ.Tuple] = None,    # (D_dot, G_dot), the shapes of D and G
        centers:          typ.Optional[typ.Tuple] = None,    # (Vc, Hc), elm_shapes (nUi,Ni), (rLi,nDi,rR(i+1))
        y:                typ.Optional[typ.Any] = None,      # the data, z's shape exactly: probe len=d, F+W+(Ni,)
        block_weight:     typ.Optional[typ.Any] = None,      # one per block: probe (d,)+F, apply F, entries ();
                                                             #   None = ones
        full_weight:      typ.Optional[typ.Any] = None,      # z's shape, each W axis 1 or W's size; None = ones
        w_tilde:          typ.Optional[typ.Any] = None,      # a seed of the type of z, stored flipped

        left_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (r0,) | W+(r0,); None: open
        right_boundary:   typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # (rd,) | W+(rd,); None: open
) -> typ.Any:                                                # z[i]. probe F+W+(Ni,); apply F+W; entries W
```
3. **Checking today.** About 75 lines in `_setting` (273), in the reference's own words: the jet shape, the kind, no jets for entries, four stores, `d` within the einsum letters, **no stack** (`'the dense reference has no stack C (D[0] has shape %s): apply it to each element of the stack'`), the sample's container, the index's count, dtype and shape, the centers' count, and the boundary shapes `(size,)` or `W+(size,)`. `_per_mode` refuses an `i` for apply and entries. Not checked: the input jets' `W` agree across modes; `N_i` against `D[i]`.
4. **Where it reads sizes.**
   - `d = len(D)` (304)
   - `if np.ndim(D[0]) != 2:` (307)
   - `leaf_sizes = [tuple(w.shape[:m]) for w in clipped]` (342)
   - `W = tuple(inputs[0].shape[m:-1])` (355)
   - The leg sizes `L[0].shape[0]` and `R[-1].shape[2]` (357)
5. **Kinds of type logic.**
   - Kind-generic, with the semicolon form in the return comment.
   - **The return's form depends on an argument's value**: `i` is `None` (a tuple of `d`) or an int (one array).
   - Omitted `C` throughout, so the comments differ from the engine's table by `C=()`.
   - The open legs are not in the return comment at all, although the function supports `None` boundaries.
   - `w_tilde` "stored flipped".
   - The rule "the definitions may not call the matcher": checked from outside.
   - The module uses `G` for the grid axes (`M = G + W`, `_Setting` at 252) as well as for the TT cores: a letter clash for any reader of its comments.
6. **What the language can state.** Once `kind` and `i` are fixed by the test, it can state `frame`, `sample`, `y` and the weights, with `C=()`. It cannot state:
   - "probe with `i` None: `len=d`; with `i` given: one array";
   - the return without open legs (the comment is incomplete, so a test-mode check of the return would fail when a leg is open);
   - "W's size or 1" for the full weight with no `C`.

   **Interesting question.** How does A2/A3 compare a reference comment with the engine's table: by substituting `C=()` and a kind, or by declaring the reference's comments as a separate set of facts? And does the dense reference count as a "function with implicit type constraints" that must open with a parse? It cannot (it shares no code), so its comments are checked only from outside.

## 11. `local_model`: arguments known by what they can do (`typ.Any`)

1. **Where and who.** `t3toolbox/backend/optimization/optimizers.py:488`, public; the body is `_local_model_phases` (561).
   - Callers: `_mc_sgd_step` (831), `_adam_step` (856), `gradient_descent` (1244), `newton_cg` (through `_local_model_phases` with a clock), and the frontend `fitting.LocalModel` (`t3toolbox/fitting.py:1290`).
   - It calls the geometry member `require_frame_structure`. Its uniform version is quoted below (`geometry.py:1040`).
2. **Signatures.**
```python
def local_model(
        geom:               typ.Any,                       # a Geometry (backend.optimization.geometry.*GeometryOps)
        oracle:             typ.Any,                       # an Oracle (backend.optimization.fitting.LeastSquaresOracle)
        batch:              typ.Any,                       # its batch (a LeastSquaresBatch; None for an oracle with no data)
        x_cores:            Cores,                         # the point to linearize at (uniform: the bare supercore pair)
        regularizer:        typ.Any = None,                # optional backend.optimization.regularization.Regularizer
        hessian:            str = 'gauss_newton',          # or 'exact' (case-insensitive): the model's Hessian
        curvature_damping:  typ.Optional[float] = None,    # exact only: the lift damping; None -> the geometry's
        base_point:         typ.Any = None,                # (frame, centers) of x_cores to linearize at; None -> geom.base_point(x_cores)
) -> LocalModel:
```
```python
    def require_frame_structure(
            self,
            x_cores:  typ.Tuple,   # bare (tucker_supercore, tt_supercore) at this geometry's masks
            frame:    typ.Tuple,   # a candidate frame .data of x_cores
    ) -> None:                     # raises ValueError unless `frame` has the structure of this geometry's frame at x_cores
```
   `Cores` is `typ.Tuple[typ.Sequence[NDArray], typ.Sequence[NDArray]]` (`optimizers.py:73`). The comment says "uniform: the bare supercore pair", which the alias does not describe.
3. **Checking today.**
   - In `_local_model_phases`, about 15 lines: the `hessian` mode (`_check_hessian`); damping only with exact; `_require_exact_capable` ("the oracle lists `Kp` in `optional_outputs`; the geometry has the four exact-mode members", checked by `callable(getattr(geom, name, None))`); `require_unstacked_for_regularizer(geom.stack_shape(x_cores), ...)`; `_require_base_point` (a pair with centers); and the geometry's `require_frame_structure`, if it has one.
   - The uniform `require_frame_structure` has 36 lines: 6 parts; the shape against the held `shape`; **mask values** equal to the held coordinate masks; the far boundary bonds' masks are prefixes of computed counts; the supercores' padded widths agree with the masks' widths; the up core's bond widths; the padded `N`.
   - Quoted: `"%s does not implement %s, which hessian=%r needs (the exact-mode geometry members: %s); it still works with hessian='gauss_newton'"`.
   - Not checked, by design: orthonormality, and centers of the right point ("the caller's to vouch for").
4. **Where it reads sizes.** In `local_model`, only through the geometry: `geom.stack_shape(x_cores)`, `frame, centers = geom.base_point(x_cores)`. In `require_frame_structure`:
   - `widths = ((D.shape[-2], masks[0].shape[-1]), (U.shape[-2], masks[1].shape[-1]), ...` (1067 to 1068)
   - `down_n, left_n, right_n = (np.asarray(m).sum(axis=-1) for m in (masks[0], masks[2], masks[3]))` (1060)
   - `if D.shape[-1] != x_cores[0].shape[-1]:` (1074)
5. **Kinds of type logic.**
   - Arguments typed by capability: "has `query`, has `optional_outputs` containing `Kp`, has `curvature_precompute`".
   - A point whose layout (ragged or uniform) the geometry decides.
   - A pair `(frame, centers)` as one argument.
   - A uniform geometry that holds shape and masks as fields, against which an argument is checked; the checks read **mask values** and counts derived from them.
   - Two structures of one object must agree: a supercore's padded width against its mask's width.
6. **What the language can state.**
   - For `local_model`, almost nothing: `typ.Any` arguments are known by their members, and the brief leaves this to the `typ.Any` audit (decision 5).
   - For `require_frame_structure`, it can state the padded-width agreements (`D.shape[-2]` with `masks[0].shape[-1]`, and so on) as a uniform frame pattern.
   - It cannot state the mask-value checks (equal to held masks, prefix of a count): decision 3 territory.
   - It cannot compare against values held on `self` unless they can be passed as `given=`.

   **Interesting question.** Where does the matcher stop in `optimization`? I expect `local_model` gets no parse: everything goes through a capability-typed object. `require_frame_structure` is a validator whose size checks a pattern could replace and whose value checks it cannot. That makes it a clean test of decision 3 and of principle 4's "a helper that exists to validate is replaced by the parse".

## 12. `sampling_variables`: the engine's entry (`_read_setting`, `_read_K`, `_bonds`, `_check_stacks`)

1. **Where and who.** `t3toolbox/backend/sampling/sampling_variables.py:2425`, public. About 38 call sites:
   - 6 each in `probing`, `apply` and `entries`;
   - 13 in `ut3_sampling`;
   - 6 in `utv_sampling`;
   - the oracle's `query` (`backend/optimization/fitting.py:692`).

   Its readers: `_read_setting` (1275), `_read_K` (1232), `_bonds` (1214), `_check_stacks` (1338), `_check_data_space` (1436), `_check_boundary` (1641), `_check_held` (1574), `_require_ragged_engine_sample` (2275), `_require_uniform_engine_arguments` (2320), `_leg_sizes` (1628).
2. **Signature.**
```python
def sampling_variables(
        kind:              str,                              # 'probe' | 'apply' | 'entries'
        frame:             typ.Tuple,                        # the base point (D, U, L, R), four tuples of d arrays; or
                                                             #   the point (B, G): X
        sample:            typ.Union[                        # ww: P_in_i⊗V_i, the input jets, len=d,
                               typ.Sequence[typ.Union[       #   elm_shape=F_in_i+W+(Ni,); entries: index^d, len=d,
                                   NDArray,                  #   elm_shape=W, an integer dtype (not bool), one W
                                   numbers.Integral,         #   exactly, a member an array, an integer or a
                                   typ.Sequence]],           #   (nested) list; on the uniform layout one array,
                               NDArray,                      #   (d,)+F_in+W+(N,) or (d,)+W
                           ],
        want:              typ.Sequence[str],                # variable names; the return is aligned with them

        order:             typ.Tuple[int, ...] = (),         # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        y:                 typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
                                                             # the data: Y*, z's shape, only its C axes may be 1:
                                                             #   probe len=d, elm_shape=F+W+C+(Ni,), or uniform
                                                             #   (d,)+F+W+C+(N,); apply F+W+C; entries W+C
        block_weight:      typ.Optional[typ.Union[NDArray, float]] = None,   # one per block, exact: probe (d,)+F;
                                                                             #   apply F; entries (); None = ones
        full_weight:       typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
                                                             # one per measured number: y's form, z's shape, its W
                                                             #   and C axes 1 or full, never K; None = ones
        coordinates:       typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # X, (V, H): len=d each, elm_shapes K+C+(nUi,Ni),
                                                             #   K+C+(rLi,nDi,rR(i+1)); uniform two supercores
        core_directions:   typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # X, (D_dot, G_dot): the shapes of D, G with K+C
        centers:           typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # (Vc, Hc): len=d each, elm_shapes C+(nUi,Ni),
                                                             #   C+(rLi,nDi,rR(i+1)); uniform two supercores
        sum_over_samples:  bool = True,                      # on the blocks; False: W joins their stack, W+K+C
        held:              typ.Optional[HeldVariables] = None,   # held variables; shapes checked, values trusted

        left_boundary:     typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # the environment's data at bond 0:
                                                                                     #   a vector, (r0,) | C+(r0,) |
                                                                                     #   W+C+(r0,); None: open
        right_boundary:    typ.Union[NDArray, None, typ.Literal['ones']] = 'ones',   # at bond d: (rd,) | C+(rd,) |
                                                                                     #   W+C+(rd,); None: open
) -> typ.Tuple[typ.Any, ...]:                                # aligned with want; types and shapes in the module's table
```
3. **Checking today.** About 215 lines across the readers, all structural. Among them:
   - `frame_form` reads the layout from `frame[0]`'s type, then the count. "A count of four is a ragged frame or a uniform point."
   - The ragged sample's container, members and count; an index's integer members; a packed sample's `d` and `N`.
   - The stacks: `C` exact on every core and center; `W` exact on every input; `K + C` on every direction; core sizes against the stores.
   - `y` and the full weight by `packing._check_against_z`.
   - The block weight exactly.
   - The boundary is one of `(r,)`, `C+(r,)`, `W+C+(r,)`.
   - Every held variable against `_expected(name, setting)`, derived from `_SHAPES`.

   Quoted: `'sampling_variables: the directions must share one stack of directions K and the frame\'s stack C: %s[%d] has shape %s, where %s[0] gives K = %s and the frame C = %s, so K + C + (the %d axes of the core) is expected'`. Not checked (documented): the sample's jet sizes beyond their count; a packed sample's widths; anything numerical.
4. **Where it reads sizes** (the lines a parse result would replace).
   - `_read_setting`, ragged: `F_in, W = tuple(tuple(np.shape(w)[:m]) for w in sample), tuple(np.shape(sample[0])[m:-1])` (1315); `sizes = dict(rL=_bonds(L), rR=_bonds(R), nD=tuple(np.shape(B)[-2] for B in D), nU=tuple(np.shape(G)[-2] for G in U), N=tuple(np.shape(B)[-1] for B in D))` (1316 to 1317); `sizes['rG'] = sizes['rL'][:-1] + sizes['rR'][-1:]` (1318). On the uniform layout, padded widths repeated `d` times (1306 to 1309).
   - `_bonds`: `return tuple(np.shape(G)[-3] for G in tt) + (np.shape(tt[-1])[-1],)`
   - `_read_K`: `K = tuple(shape0[:max(len(shape0) - core_ndim0 - len(C), 0)])` (1264), with `C` handed in from `frame_stack_shape`.
   - The held seed's `K` as a residue (1324, quoted in candidate 7).
   - `_leg_sizes` on the uniform layout: the count of real slots of the end masks (1637 to 1638), a value read.
5. **Kinds of type logic.** It has all of them at once:
   - the kind, changing `z`'s type (`_KIND_SHAPES`);
   - ragged against packed by the frame's layout, and manifold against corewise by the count (12 combinations);
   - optional arguments, each with its own pattern, needed according to `want` through the graph's closure;
   - `held=`, 41 slots, each with the table's shape (including `min(F_in_i, F)` for leaves and "flipped" for tilde variables);
   - jets with `order`, `F_in_i` per mode, and `F`;
   - `y` with a size of 1 allowed on `C`, the full weight with 1 allowed on `W` and `C`, the block weight exact;
   - the three-way boundary alternatives plus `None` (open legs, then run as extra `W` axes);
   - `rG` stitched from two stores;
   - `K` read from directions or else from a held seed;
   - an integer index that is never cast.
6. **What the language can state.**
   - Most of the per-argument shapes, if a pattern is chosen in Python for each `(kind, layout, call)` and the optional arguments are optional terms.
   - The held variables' patterns, if generated from `_SHAPES`, as the brief plans.
   - It cannot state:
     - which optional arguments are required, which depends on `want` through the graph;
     - `rG` as a mix of `rL` and `rR`, unless a family can be defined piecewise;
     - "`K` from `coordinates`, else from the held seed";
     - the uniform leg sizes, which are mask counts.
   - The size of 1 on `y`'s `C` but not its `W` is the marked-stack rule, which fits.

   **Interesting question.** This is the brief's B4, "last". The workshop question is whether one parse call can cover this signature, or whether the entry keeps a small Python dispatch (kind, layout, call) that picks among a few named patterns. The second keeps "each case in a line".

---

## Proposed order for the workshop

| # | Candidate | Why at this position |
|---|---|---|
| 1 | `nu_step` | One site, no container, one contraction: tests principle 4 and the per-operand `P` sizes before anything else. |
| 2 | `index_to_one_hot` | Small; introduces sizes bound from an int sequence, dtype as part of the type, and a check on values that stays out. |
| 3 | `pack_vectors` | The converter: one argument (`len_P`) pins a group, the output has derived sizes (max, inequality), and an anonymous `lead`. |
| 4 | `_CoordinatesAtFrame.__add__` and `validate` | Frontend named patterns; two operands in one parse; where "same frame" leaves the language. |
| 5 | `probe_data_metric` | First real space change (`Y*` to `Y`), `RaggedOrPacked`, the block weight, and a full weight against an unnamed middle group. |
| 6 | `check_probe_full_weight` | "1 or full" on named stacks, and the size-1 pattern shared across modes. |
| 7 | `tv_probe_transpose` and `T3Frame.probe_transpose` | `X*` out, `[K]` as a residue, open legs tied to the boundary alternatives, `[W]` switched by a bool, flipped storage, the frontend restatement. |
| 8 | `utv_probe_transpose` and `_gauge_masks_over_Knew` | The same on the uniform layer: padded widths, lost `N_i`, host masks with a stack, `K_new`. |
| 9 | `LeastSquaresBatch.take` | A record keyed on `kind` and form; the position of `W` moves; a new stack from an argument's length. |
| 10 | `sampling_definitions.z` | Checked from outside; return depends on `i`; `C` omitted; legs missing from the return comment. |
| 11 | `local_model` and `require_frame_structure` | Hard: capability-typed arguments, and a validator half shapes and half mask values. |
| 12 | `sampling_variables` | Hard: everything at once; last, as in the brief's B4. |

## Kinds of type logic in my territory that no candidate covers

- **The Taylor and derivative converters.** `probe_taylor_to_derivatives` (`jets.py:1418`) takes `# Y* in Taylor coordinates (or Y in derivative ones: the contragredient): len=d, elm_shape=F+X+(Ni,)`. Its space is generic over duality, and `X` is an explicitly anonymous group ("any axes after the jet axes"). This is a strong further hard case.
- **A variadic argument fixing the jet shape.** `affine_jet(ww, *directions)` (`jets.py:1769`): the output is `(2,)*m+W+(Ni,)` with `m = len(directions)`, so the number of jet axes is the number of arguments.
- **An output jet size from a corner computation.** `eta_tilde_top_step` (`sampling_steps.py:222`): `a = min(F_in, F)` is read off `w_PWo` ("only its jet sizes are read"), and one argument is commented "as for eta_tilde_step".
- **The ambient transpose.** `t3_probe_ambient_transpose` (`probing.py:200`) returns `E*` CP factors, `ith elm_shape=stack_shape+(R, Ni)`, with `R = d` or `d|W|` by a flag. Its `c` is written `V_i` (not `P*⊗V_i`) with `W+C`. It reads `W` and `C` by hand: `nW = ww[0].ndim - 1`, `C = c[0].shape[nW:-1]`.
- **Mode scales and data preparation.** `data_preparation.check_mode_scales` and `ut3_unscale_modes` are not looked at.
- **The index packers.** `pack_index` and `unpack_index`, and the engine's `_uniform_index`.
- **The CG and optimizer state on stacked arrays.** `_cg_core`, `_adam_step`: shapes of `C`-stacked scalars carried through loops.
- **The dtype rules as a type.** The lowest floating precision among the counted inputs; an integer index never counted or cast; `_factorials` returning "HOST float64". Only touched through `index_to_one_hot`.
- **Value-hashed geometry fields used as compilation keys.** `shape` and the host masks held on `UniformManifoldGeometryOps`: what a parse may assume about `self`.
- **Display and timing.** `optimizer_display` has no type logic worth a case.
