# K5's texts: the refusals, the signatures, the public docstrings

**Revision 1** (after `../K5_DESIGN_REVIEW_r1.md`: F1's ending `<end>` and `_packed_refusal_end`, §0; E8, E9 as built in `proto_edit_r2.py`; F3, §1 and §4; F4's sentence in §2 (both modules) and §3; the doctests rerun on `remake_proto.sh DIR r2`). Revision 0 (the K5 implementer, plan phase, 2026-12-03, on `b7f54141`; the library K4's `614676f9`). Companion of
`../K5_DESIGN_NOTE.md`. **Written in full:** §0 (every refusal, with its exact words), §1 (every signature K5 writes or
changes, as it will stand), §2 (the twins' modules: every docstring), §3 (the engine's texts). **§4 and §5 give each
other changed text as an exact replacement** (the sentence or the paragraph, new words in full; the build's step
scripts assert each old string once). The doctests marked *run* were run on the prototype (`remake_proto.sh DIR r1`),
outputs pasted (revision 1: rerun on `remake_proto.sh DIR r2`, all pass). No text names a slice, a part or a design row.

The rule of exceptions (the sampling layer's, decision 85(c)): a wrong container is a `TypeError`; a wrong count, shape,
size or dtype a `ValueError`. A test's regex matches the words before the first `;`, and a second assertion the fix.
`<given>` is `packing._given`'s words, `a tuple (ragged)`, `a list (ragged)`, `one array (packed)`, `a <type name>`.
**Every packed-only refusal ends one way** (rows E1 to E5, E8 to E10, S2, O1), by one private helper of `packing` beside
K4's `_ragged_refusal_end`: `<end>` is `; got a PackedVectors (its .array is the packed array)` for the frontend's
class (recognised by its type's name, the one place the backend does so; the backend imports nothing of the
frontend), with no fix after it (the object is packed: its `.array` is what is due), and `; got <given>; <fix>` for
anything else. `<N>` is the frame's padded width, `<m>` `len(order)`.

```python
def _packed_refusal_end(
        value:  typ.Any,                    # what a caller was given where one array, the packed form, is due
        fix:    typ.Optional[str],          # the fix for anything else: the packer, with its arguments; None: none
) -> str:                                   # how the refusal ends: what was given, then the fix
    '''The end of a refusal where the packed form, one array, is due: the frontend's ``PackedVectors`` is told its
    ``.array`` (recognised by its type's name, as in :py:func:`_ragged_refusal_end`: the backend does not import the
    frontend); anything else is named, then the fix.'''
    if type(value).__name__ == 'PackedVectors':
        return '; got a PackedVectors (its .array is the packed array)'
    return '; got %s%s' % (_given(value), '' if fix is None else '; ' + fix)
```

In the rows below `; got <given>; <fix>` stands for `<end>` with that fix.

---

## 0. Every refusal K5 adds or changes

### The engine on a uniform frame or point (`sampling_variables`, `computed_names` does not read arrays and raises none of these)

Checked on entry, after `frame_form` and before any shape is read, by one private reader, in this order:

| row | condition | exception | words |
|---|---|---|---|
| E1 | probe, apply: the sample is not one array | `TypeError` | `sampling_variables: on a uniform frame the input jets are one packed array, (d,)+F_in+W+(N,); got <given>; pack them once with packing.pack_vectors(ww, N=<N>)`, with `, len_P=<m>` before the `)` when `order` is not `()` |
| E2 | entries: the index is not one array (a tuple, a list, a nested list, `(True, 0, 1)`) | `TypeError` | `sampling_variables: on a uniform frame the entries index is one integer array, (d,)+W; got <given>; pack numpy's multi-index with packing.pack_index(index)` |
| E3 | probe: `y` given and not one array | `TypeError` | `sampling_variables: on a uniform frame y of the probe kind is one packed array, (d,)+F+W+C+(N,); got <given>; pack it with packing.pack_vectors(y, N=<N>)` |
| E4 | probe: the full weight given and not one array | `TypeError` | `sampling_variables: on a uniform frame the full weight of the probe kind is one packed array, (d,)+F+W+C+(N,); got <given>; pack it with packing.pack_vectors(full_weight, N=<N>)` |
| E5 | probe: a held variable of the type of `z` (`z`, `r`, `w_tilde`, `Jp`: the `c` of a transpose, the `r` of a Hessian) not one array | `TypeError` | `sampling_variables: on a uniform frame the held <name> is one packed array, (d,)+F+W+[K]+C+(N,); got <given>; pack it with packing.pack_vectors(c, N=<N>)` for a held `Jp` or `r` (what a transpose or a Hessian holds of the `c` its caller passed: the fix names the caller's word), `packing.pack_vectors(<name>, N=<N>)` for a held `z` or `w_tilde` |
| E6 | any layout: a held variable whose table form is one array (`f`, `r_block_sumsq`, `Jp_norm_sq`; apply's and entries' `z`, `r`, `w_tilde`, `Jp`; on a uniform frame every indexed variable) given a tuple or a list | `TypeError` | `sampling_variables: the held <name> is one array of shape <expected>; got a <type> of length <n>` (was `ValueError: ... has shape tuple`) |
| E7 | any layout: a `PackedVectors` held where one array is due | `TypeError` | `sampling_variables: the held <name> is one array of shape <expected>; got a PackedVectors (` + `its .array is the packed array)` for a variable with a mode axis, `an apply or entries c has no mode axis: its .array is not one either)` for one without (was `ValueError: ... has shape ()`) |
| E8 | `variations` given and `V` or `H` not one supercore | `TypeError` | `sampling_variables: on a uniform frame the direction <name> is one supercore, (d,)+K+C+<core>; got <given>; a UT3Variations' .data[:2] is (V, H), and ufv_conversions.t3variations_to_ut3variations converts ragged variations`, `<core>` `(nU,N)` for `V`, `(rL,nD,rR)` for `H`; checked before anything reads the directions (a tuple of cores of their ragged sizes meets it, not numpy's error) |
| E9 | `core_directions` given and `D_dot` or `L_dot` not one supercore | `TypeError` | `sampling_variables: on a uniform frame the direction <name> is one supercore, (d,)+K+C+<core>; got <given>; a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3 converts a ragged one`, `<core>` `(nD,N)` for `D_dot`, `(rL,nD,rL)` for `L_dot` |
| E10 | `Vc` given and not one supercore | `TypeError` | `sampling_variables: on a uniform frame Vc is one supercore, (d,)+C+(nU,N); got <given>` |
| E11 | a store, `Vc` or a direction of another `d` or `C` (a size-1 `C` on one supercore included) | `ValueError` | `sampling_variables: every supercore must have the frame's d and its stack C, read off D: <name> has shape <shape>, where d = <d> and C = <C>, so (d,) + C + (the <k> axes of the core) is expected` (was `<name>[0] has shape ...`, one slice) |
| E12 | a direction whose core axes are not the stores' | `ValueError` | `sampling_variables: every direction must have the frame's d and its core sizes: <name> has shape <shape>, where d = <d> and the stores give the core axes <axes>` |
| E13 | the directions' `K + C` | `ValueError` | `sampling_variables: the directions must share one stack of directions K and the frame's stack C: <name> has shape <shape>, where <name0> gives K = <K> and the frame C = <C>, so (d,) + K + C + (the <k> axes of the core) is expected` |
| E14 | probe, apply: the packed sample has fewer than `2 + m` axes (the mode, the `m` jet axes, the edge; a sample packed for another jet shape) | `ValueError` | `sampling_variables: the packed sample must have the mode axis, the <m> jet axes of the jet shape and the edge: it has shape <shape>, so (d,) + F_in + W + (N,) with at least <2+m> axes is expected` (today, per mode: `every input must have the sample stack W, read off w[0]: ...`; on the packed form `W` is read off the sample itself, so only its rank can be wrong) |
| — | the packed sample's `d` or `N` | `ValueError` | unchanged: `sampling_variables: the packed sample must have the frame's d and N: it has shape <shape>, where d = <d> and N = <N>` |
| — | the index's dtype (bool or not an integer), its rows, a numpy coordinate out of range | `ValueError`, `ValueError`, `IndexError` | unchanged |

**The rules stated once (both layouts).** `y` and the full weight are checked by `packing._check_against_z` (the words
of the checkers and of the oracle's sums: `the data y of the probe kind (mode 1) has shape (3, 4); it is of the type of
z, whose array there has shape F+W+C+(N_1,) = (3, 5) (F = (), W = (3,), C = ()): exactly that shape, but that each C axis
may be 1 (data shared by a stack); never the stack of directions K`), the block weight by `jets._read_block_weight` with
the name `sampling_variables` (`sampling_variables: the block weight has shape (2,); the block weight of the probe kind at
the jet shape (2,) has exactly the block shape (3, 3) (a block is a mode at a slot)`). The engine's own words for these
(`sampling_variables: y (mode 0) has shape ...`, `the d arrays of a probe y have one pattern ...`, `the block weight of
the probe kind at the jet shape ... has exactly the block shape ...; got shape ...`) go. The exceptions are unchanged
(a `ValueError` for a shape, a `TypeError` for an apply or entries `y` or a block weight given as a tuple or a list).

### The twins (`ut3_sampling`, `utv_sampling`: all 19 public functions, 13 and 6; "17" before the build counted them short, build notes R-1)

| row | condition | exception | words |
|---|---|---|---|
| T1 | the point or frame is ragged (tuples of cores) | `TypeError` | `<name> is the uniform layer's function: its point or frame is supercores (a UniformTuckerTensorTrain's .data, a UT3Frame's); got a ragged one (tuples of cores); for a ragged object call <module>.<twin>` (K3's `_require_layout`, its uniform branch, unchanged) |

`<module>.<twin>`: `ut3_probe` → `probing.t3_probe`; `ut3_apply` → `apply.t3_apply`; `ut3_entries` →
`entries.t3_entries`; each `ut3_<kind>_corewise_tangent`, `_transpose`, `_hessian` → `<module>.t3_<kind>_corewise_...`
of the same tail; `ut3_full_sum` → `t3_operations.t3_sum`; `utv_<kind>` → `<module>.tv_<kind>`, `utv_<kind>_transpose`
→ `<module>.tv_<kind>_transpose` (`<module>` `probing`, `apply`, `entries`).

### `data_preparation.ut3_unscale_coordinates`

| row | condition | exception | words |
|---|---|---|---|
| S1 | `x` is ragged (its first element a tuple of cores) | `TypeError` | `ut3_unscale_coordinates is the uniform layer's function: x is a UniformTuckerTensorTrain's .data (supercores); got a ragged one (tuples of cores); for a ragged tensor call t3_unscale_coordinates` |
| S2 | `scales` not one array | `TypeError` | `ut3_unscale_coordinates: scales is one packed array, (d, N) = <(d, N)>, one scale per coordinate; got <given>; pack it with packing.pack_vectors(scales, N=<N>)` |
| S3 | `scales` of another shape | `ValueError` | `ut3_unscale_coordinates: scales has shape <shape>; one scale per coordinate, packed: (d, N) = <(d, N)>` |
| S4 *(added by the part R closer, 2026-12-04, decision 151 (b); for the reviewer)* | `x`'s TT supercore not one array (a tuple of cores) | `TypeError` | `ut3_unscale_coordinates: x[1] (the TT supercore) is one array, (d,)+C+(r,n,r); got <given>` |
| S5 *(the same)* | `x[0]` of fewer than 3 axes; or a part of `x` not of the shape its Tucker supercore gives (the TT supercore of another rank or `r`, the mode sizes of another length, a mask of another shape), checked before anything is selected | `ValueError` | `ut3_unscale_coordinates: x[0] (the Tucker supercore) has shape <shape>; (d,)+C+(n,N), at least 3 axes, is expected`; else `ut3_unscale_coordinates: <part> has shape <shape>; <pattern> = <expected> is expected (d, C and n read off the Tucker supercore x[0], of shape <shape>; r off the TT supercore's last axis)`, `<part>` `x[1] (the TT supercore)` `(d,)+C+(r,n,r)`, `x[2] (the mode sizes)` `(d,)`, `x[3][0] (the Tucker edge mask)` `(d,)+C+(n,)`, `x[3][1] (the TT edge mask)` `(d+1,)+C+(r,)` |

`UniformTuckerTensorTrain.unscale_coordinates`' own row U6 (`scales has shape ...; one scale per coordinate, packed
(d, N)`) goes: S3 states it (decision D9 of the note).

### `uniform_fitting.pack_batch`

| row | condition | exception | words |
|---|---|---|---|
| B1 | a per-mode member (the sample; probe `y`, full weight) given and not ragged | `TypeError` | `pack_batch: packs a ragged batch, once: each per-mode member a tuple or a list of d arrays; <member> is <given>`, `<given>` `one array (packed already)` for an array; `<member>` `the sample`, `y`, `the full weight` |
| B2 | no per-mode member (no sample; for probe no `y` and no full weight either) | `ValueError` | `pack_batch: this batch has no per-mode member (no sample, no y and no full weight): there is nothing to pack` (apply, entries: `(no sample)`) |
| — | members whose mode sizes or modes disagree; `N` below a width | `ValueError` | unchanged |

### The oracle, the backend batch, the frame reader

| row | condition | exception | words |
|---|---|---|---|
| O1 | `LeastSquaresOracle.query` for its own sums (`y_block_sumsq`, `f_resolution`) on a uniform frame: a probe `y` or full weight not one array | `TypeError` | `LeastSquaresOracle.query: on a uniform frame <what> of the probe kind is one packed array, (d,)+F+W+C+(N,); got <given>; pack the batch once with uniform_fitting.pack_batch(batch, N=<N>)`, `<what>` `the data y`, `the full weight` |
| O2 | the same sums on a uniform frame: the sample not packed | `TypeError` | E1 or E2's words (the engine's own reader, called by the oracle as K3's ragged one is) |
| W1 | the backend `LeastSquaresBatch`'s reader of `W` (`take`, `n_measurements`, `check`) given a `PackedVectors` sample | `TypeError` | `LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array whose first axis is the mode (packed); got a PackedVectors (its .unpack() is the ragged form, its .array the packed one)` (the rest of the message unchanged) |
| F1 | `sampling_variables.frame_padded_width` of a ragged frame or point | `TypeError` | `frame_padded_width: a ragged frame or point has no padded width (its per-mode objects are tuples or lists of d arrays, never packed); got a ragged one (tuples of cores)` |
| — | `frame_padded_width` of anything that is not a frame | `ValueError` | `frame_form`'s |

### Unchanged, measured (for the record of what a user meets)

The ragged layer's refusals (K3's) and the frontend's (K4's, but for U6) do not change. *[Corrected by the part R closer, from the build
reviewer's preparation, for the reviewer:]* but for the words of `y`, the full weight and the block weight, which are
the rules stated once on both layouts: on the ragged layout too the engine's own words (`sampling_variables: y (mode
0) has shape ...`, `the d arrays of a probe y have one pattern ...`, `the full weight (mode 0) has shape ...`, `the d
arrays of a probe full weight have one pattern ...`, `y of the probe kind has exactly d = 3 arrays ...`, `y of the
apply kind is one array, of the type of z; got a tuple`, `the block weight of the probe kind at the jet shape ... has
exactly the block shape ...; got shape ...`) become `packing._check_against_z`'s (`the data y of the probe kind (mode
0) has shape ...; it is of the type of z, ...`, `the data y of the probe kind: the d arrays have one pattern of size-1
C axes; ...`, `the full weight of the probe kind ...`, `the data y of the probe kind has exactly d = 3 arrays, one per
mode: a tuple or a list of length d; got 2 arrays`, `the data y of the apply kind is one array, of the type of z; got a
tuple of length 1`; these carry no `sampling_variables:` prefix, as the paragraph "The rules stated once" above says)
and `jets._read_block_weight`'s (`sampling_variables: the block weight has shape (2,); the block weight of the probe
kind at the jet shape () has exactly the block shape (3,) ...`). The exceptions do not change. `ut3_operations.pack_vectors`,
`unpack_vectors`, `is_packed`, `pack_if_ragged` and `uniform_fitting.pack_sample` are an `AttributeError` (Python's).

---

## 1. Every signature K5 writes or changes, as it will stand

`t3toolbox/backend/ut3_sampling.py` (`UT3Data` is the module's existing name for the point's `.data`):

```python
def ut3_entries(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        index:             NDArray,                      # index^d, packed (d,)+W, an integer dtype (not bool)
) -> NDArray:                               # z: ℝ, shape=W+C

def ut3_apply(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
) -> NDArray:                               # z: P, shape=F+W+C

def ut3_probe(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
) -> NDArray:                               # z: P⊗V_i*, packed (d,)+F+W+C+(N,), zero padding

def ut3_full_sum(
        data:              UT3Data,                      # the point: its .data (B, G, shape, masks), stack C
) -> NDArray:                               # shape=C (a numpy scalar unstacked): the sum over ALL physical modes

def ut3_apply_corewise_tangent(x, ww: NDArray, core_directions, order) -> NDArray      # ww as ut3_apply; the rest as today
def ut3_apply_corewise_transpose(x, ww: NDArray, c, order, sum_over_samples)          # ww as ut3_apply; the rest as today
def ut3_apply_corewise_hessian(x, ww: NDArray, c, core_directions, order, sum_over_samples)   # likewise
def ut3_entries_corewise_tangent(x, index: NDArray, core_directions) -> NDArray        # index as ut3_entries
def ut3_entries_corewise_transpose(x, index: NDArray, c, sum_over_samples)            # likewise
def ut3_entries_corewise_hessian(x, index: NDArray, c, core_directions, sum_over_samples)     # likewise

def ut3_probe_corewise_tangent(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        core_directions:   typ.Tuple[NDArray, NDArray],  # X, (B_dot, G_dot): supercores (d,)+K+C+(...), the point's
                                                         #   sizes
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
) -> NDArray:                               # J x_dot: P⊗V_i*, packed (d,)+F+W+K+C+(N,), zero padding

def ut3_probe_corewise_transpose(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        c:                 NDArray,                      # P*⊗V_i, packed (d,)+F+W+[K]+C+(N,)
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C
) -> typ.Tuple[
        NDArray,                                         # Tucker block: X*, (d,)+[W]+[K]+C+(n,N)
        NDArray,                                         # TT block:     X*, (d,)+[W]+[K]+C+(r,n,r)
]:

def ut3_probe_corewise_hessian(
        x:                 UT3Data,                      # the point: X, its .data (B, G, shape, masks), stack C
        ww:                NDArray,                      # input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)
        c:                 NDArray,                      # P*⊗V_i, packed (d,)+F+W+C+(N,)
        core_directions:   typ.Tuple[NDArray, NDArray],  # X, (B_dot, G_dot): supercores (d,)+K+C+(...), the point's
                                                         #   sizes
        order:             typ.Tuple[int, ...] = (),     # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C
) -> typ.Tuple[
        NDArray,                                         # Tucker block: X*, (d,)+[W]+K+C+(n,N)
        NDArray,                                         # TT block:     X*, (d,)+[W]+K+C+(r,n,r)
]:
```

The one-line forms above stand for today's full signatures with only the named parameter's line changed: its type
`Vectors` becomes `NDArray` and its comment `# input jets: P_in_i⊗V_i, len=d, F_in_i+W+(Ni,); or packed` /
`#   (d,)+F_in+W+(N,)` (two lines) becomes the one line `# input jets: P_in_i⊗V_i, packed (d,)+F_in+W+(N,)`; an index's
comment `# index^d, shape=(d,)+W, int: the grid points` becomes `# index^d, packed (d,)+W, an integer dtype (not bool)`.
The columns do not move (the type column is as wide as today's).

`t3toolbox/backend/utv_sampling.py`: `utv_probe(frame, variations, ww: NDArray, order) -> NDArray` (`# Jp: P⊗V_i*,
packed (d,)+F+W+K+C+(N,), zero padding`), `utv_apply(frame, variations, ww: NDArray, order)`, `utv_entries(frame,
variations, index: NDArray)`, `utv_probe_transpose(frame, ww: NDArray, c: NDArray, order, sum_over_samples)` (`c`: `#
P*⊗V_i, packed (d,)+F+W+[K]+C+(N,)`), `utv_apply_transpose(frame, ww: NDArray, c, order, sum_over_samples)`,
`utv_entries_transpose(frame, index: NDArray, c, sum_over_samples)`: the lines of `ww`, `index`, `c` and the probe
return as in `ut3_sampling`; `frame` and `variations` keep `typ.Tuple` (their annotations are not this slice's: the
frame is not a per-mode object).

`t3toolbox/backend/sampling_variables.py`:

```python
def frame_padded_width(
        frame:  typ.Tuple,                  # a uniform frame (D, U, L, R, shape, masks) or point (B, G, shape, masks)
) -> int:                                   # N, the padded width of the supercores' mode axis, >= max(shape)

def sampling_variables(
        kind:              str,                              # 'probe' | 'apply' | 'entries'
        frame:             typ.Tuple,                        # the base point (D, U, L, R), four tuples of d arrays; or
                                                             #   the point (B, G): X; uniform: supercores, + (shape,
                                                             #   masks)
        sample:            typ.Union[                        # ww: P_in_i⊗V_i, the input jets, len=d,
                               typ.Sequence[typ.Union[       #   elm_shape=F_in_i+W+(Ni,); entries: index^d, len=d,
                                   NDArray,                  #   elm_shape=W, an integer dtype (not bool), one W
                                   numbers.Integral,         #   exactly, a member an array, an integer or a
                                   typ.Sequence]],           #   (nested) list; on the uniform layout one array,
                               NDArray,                      #   (d,)+F_in+W+(N,) or (d,)+W
                           ],
        want:              typ.Sequence[str],                # variable names; the return is aligned with them

        order:             typ.Tuple[int, ...] = (),         # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        y:                 typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]] = None,
                                                             # the data: Y*, z's shape, only its C axes may be 1:
                                                             #   probe len=d, elm_shape=F+W+C+(Ni,), or uniform
                                                             #   (d,)+F+W+C+(N,); apply F+W+C; entries W+C
        block_weight:      typ.Optional[typ.Union[NDArray, float]] = None,   # one per block, exact: probe (d,)+F;
                                                                             #   apply F; entries (); None = ones
        full_weight:       typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]] = None,
                                                             # one per measured number: y's form, z's shape, its W
                                                             #   and C axes 1 or full, never K; None = ones
        variations:        typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # X, (V, H): len=d each, elm_shapes K+C+(nUi,Ni),
                                                             #   K+C+(rLi,nDi,rR(i+1)); uniform two supercores
        core_directions:   typ.Optional[typ.Tuple[typ.Union[typ.Sequence[NDArray], NDArray],
                                                  typ.Union[typ.Sequence[NDArray], NDArray]]] = None,
                                                             # X, (D_dot, L_dot): the shapes of D, L with K+C
        Vc:                typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray]] = None,
                                                             # the frame's Tucker centers: len=d, elm_shape=C+(nUi,Ni);
                                                             #   uniform one supercore
        sum_over_samples:  bool = True,                      # on the blocks; False: W joins their stack, W+K+C
        held:              typ.Optional[HeldVariables] = None,   # held variables; shapes checked, values trusted
) -> typ.Tuple[typ.Any, ...]:                                # aligned with want; types and shapes in the module's table
```

The order of the parameters is today's. A parameter whose written type is too long for the column (`y`, `full_weight`,
`variations`, `core_directions`, `Vc`) carries its comment on the lines below it, aligned in the comment column (the
style note's rule for a large spread of type lengths: never a staircase). `computed_names`' `y`, `full_weight`, `variations`, `core_directions` and `Vc` take the same types (they are
an engine call's arguments; presence only); its `sample` stays `typ.Any` (accepted and not read, `None` allowed).
**Removed `typ.Any`s:** 4 in `sampling_variables` (`y`, `full_weight` of the engine and of `computed_names`); the
engine's private readers that K5 deletes take theirs with them (`_data_space_arrays` 1, `_check_y` 1,
`_check_full_weight` 1). **Left:** the engine's return (heterogeneous by `want`), `computed_names`' `sample`, the
private `_closure_facts`' and `_read_setting`'s `held_Jp`, `_check_form`'s `value` (any object, in order to refuse a
wrong one), `_mask_variable`'s `value`; the steps' (`_modes`, `_with_K`, `_weighted_sum`, `w_tilde_step`, `r_step`,
`f_step`, `r_block_sumsq_step`, `Jp_norm_sq_step`: an object of the type of `z`, ragged or packed, the step reads it
in the form the engine hands it): these take `RaggedOrPacked` where the form passed is the form returned
(`w_tilde_step`, `r_step`: today `typ.Any`) and the written union where it is only read (`_modes`, `_weighted_sum`,
`f_step`, `r_block_sumsq_step`, `Jp_norm_sq_step`, `_with_K`'s `full_weight`) — the build's `typ.Any` table lists each.
*[Changed by the part R closer, decision 152 (C-R4), for the reviewer:]* `_with_K` returns its `full_weight` placed in
the form it was given, so it is a form passed and returned: `typ.Optional[RaggedOrPacked]` in and out (`stepR6.py`),
not the written union.

`t3toolbox/backend/data_preparation.py`:

```python
def ut3_unscale_coordinates(
        x:       typ.Tuple[
                     NDArray,                           # tucker_supercore, shape=(d,)+C+(n,N)
                     NDArray,                           # tt_supercore,     shape=(d,)+C+(r,n,r)
                     typ.Tuple[int, ...],               # shape, len=d: the mode sizes Ni
                     typ.Tuple[NDArray, NDArray],       # (tucker_edge_mask, tt_edge_mask), host bool
                 ],                                     # fitted in rescaled coordinates
        scales:  NDArray,                               # packed, shape=(d,N): one scale per coordinate
) -> typ.Tuple[
        NDArray,                                        # tucker_supercore, shape=(d,)+C+(n,N): the last axis scaled,
                                                        #   its padding zero
        NDArray,                                        # tt_supercore: its real slots as given, its padding zero
        typ.Tuple[int, ...],                            # shape, as given
        typ.Tuple[NDArray, NDArray],                    # masks, as given
]:
```

`t3toolbox/backend/uniform_fitting.py`: `pack_batch(batch: 'bfit.LeastSquaresBatch', N: typ.Optional[int] = None)`,
the comments `# ragged: every per-mode member a tuple or a list` and `# the packed mode width; None = the largest mode
size of its ragged members`; the return comment `# the sample of probe and apply, a probe y and full weight packed;
an entries index packed`.

`t3toolbox/backend/sampling_steps.py`: `w_one_hot_step`'s return comment becomes `# w = e_index: ragged len=d,
elm_shape=W+(Ni,); uniform (d,)+W+(N,), in D's dtype`; `_modes`' return gains its fifth element, `int, # the mode axes
leading: 1 for a packed probe object, else 0`.

---

## 2. The twins: `ut3_sampling` and `utv_sampling`, every docstring

**`ut3_sampling`'s module docstring** (replaces it whole):

```text
Uniform plain-layer sampling: probe/apply/entries on ut3 data, their corewise derivative, transpose and
Hessian, and the full sum.

Grouped by OBJECT type, deliberately asymmetric with the ragged by-sampling-type modules
(``docs/naming_conventions.md``). The twins of the ragged sampling functions (``ut3_probe``, ``ut3_apply``,
``ut3_entries`` and their ``*_corewise_tangent``, ``*_corewise_transpose``, ``*_corewise_hessian``) take the
ragged functions' signatures, with ``x`` the uniform point's ``.data`` and every per-mode argument packed: the input
jets one array ``(d,)+F_in+W+(N,)``, the entries index one integer array ``(d,)+W``, a probe ``c`` one array
``(d,)+F+W+[K]+C+(N,)``, ``N`` the supercores' padded width
(:py:func:`~t3toolbox.backend.sampling_variables.frame_padded_width`). Each is one call of the engine
(:py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`) and returns the packed form: a probe result is
one array, its padding exactly zero. A ragged point is refused, naming the ragged twin; a ragged per-mode argument is
refused by the engine, naming the packer. The workflow of a backend user: check the ragged data
(:py:mod:`~t3toolbox.backend.packing`'s checkers), pack once (:py:func:`~t3toolbox.backend.packing.pack_vectors`,
:py:func:`~t3toolbox.backend.packing.pack_index`), sample here, unpack a probe result with
:py:func:`~t3toolbox.backend.packing.unpack_vectors` and the mode sizes ``x[2]``. The padding of a per-mode argument
may hold anything, ``inf`` and ``nan`` included: the engine selects it away on entry, before any arithmetic. **A
packed array carries no mode sizes:** one packed for other mode sizes at the same ``N`` is accepted with no error and
read wrongly (its slots beyond a mode's size are dropped, a missing one is read as zero). Keep that precondition:
check the ragged data first (:py:mod:`~t3toolbox.backend.packing`'s checkers, against
:py:func:`~t3toolbox.backend.sampling_variables.frame_shape`), or use the frontend's ``PackedVectors``, which carries
them and is checked.
```

The block comment above the transposes (`# ----- corewise (non-manifold) tangents and transposes`) keeps its text but
for its fourth line, `# supercores) -- the uniform mirror ...  -- with their padding exactly zero: the engine masks every
input on entry and every output on exit.` → `... the engine selects every input's padding away on entry and every
output's on exit.`

**Each twin's docstring** (the first sentence of each is today's; what changes is bold here, plain in the file):

- `ut3_entries`: Entries of a uniform Tucker tensor train at ``index``: the uniform twin of
  :py:func:`~t3toolbox.backend.entries.t3_entries`, one call of the engine on ``x`` wanting ``z``. **``index`` is one
  integer array ``(d,) + W`` (numpy's multi-index packed: :py:func:`~t3toolbox.backend.packing.pack_index`).**
- `ut3_apply`: Contract a uniform Tucker tensor train with the input jets in all modes: the uniform twin of
  :py:func:`~t3toolbox.backend.apply.t3_apply`, one call of the engine on ``x`` wanting ``z`` **(``ww`` packed; one
  array per sample comes out)**.
- `ut3_probe`: Probe a uniform Tucker tensor train (all modes but one contracted, for each mode in turn): the uniform
  twin of :py:func:`~t3toolbox.backend.probing.t3_probe`, one call of the engine on ``x`` wanting ``z``. **``ww`` is
  packed, and so is the result, its padding exactly zero: :py:func:`~t3toolbox.backend.packing.unpack_vectors` with
  ``x[2]`` gives the ragged twin's ``d`` arrays.**
- `ut3_full_sum`: Sum the represented dense tensor over all physical modes: ``apply`` with all-ones vectors (the
  **engine selects the ones' padding away, so ones over ``N`` sum only the real ``Ni``**).
- `ut3_apply_corewise_tangent`, `ut3_entries_corewise_tangent`: today's texts (they say nothing of the form).
- `ut3_probe_corewise_tangent`: ... The corewise forward derivative on supercores: the uniform twin of
  :py:func:`~t3toolbox.backend.probing.t3_probe_corewise_tangent`, ``J x_dot`` along ``core_directions``. One call of
  the engine on ``x`` wanting ``Jp`` (its raw route); the engine masks the directions with the point's masks, so their
  padding is never read. **Packed in, packed out, as :py:func:`ut3_probe`.** (Replaces "**Mirrors** the sample's
  form, as :py:func:`ut3_probe`.")
- `ut3_probe_corewise_transpose`: ... The engine's ``JtJp`` with ``c`` held as ``Jp`` **(``ww`` and ``c`` packed)**;
  the output is masked by the point's masks. (Replaces "(a ragged ``c`` packed here)".)
- `ut3_apply_corewise_transpose`, `ut3_entries_corewise_transpose`: today's texts.
- `ut3_probe_corewise_hessian`: ``theta`` is masked with its masks, ``theta_hat`` with the SAME masks, **``c`` and
  ``ww`` packed**, and the output re-masked; per stack element the real block is the ragged two-hole of the real
  blocks, whatever the padding holds. (Replaces "``c`` / ``ww`` packed to ``N``".) Its example, *run*:

```python
    Examples
    --------
    With garbage in every padded slot of the direction, the real block is the ragged two-hole's and the padding is
    exactly zero:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.packing as packing
    >>> import t3toolbox.backend.probing as t3p
    >>> import t3toolbox.backend.ut3_masking as ut3m
    >>> import t3toolbox.backend.ut3_sampling as ut3s
    >>> np.random.seed(0)
    >>> rng = np.random.default_rng(0)
    >>> shape, W = (4, 5, 3), 6
    >>> theta, direction = (t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> ww, zt = ([rng.standard_normal((W, N)) for N in shape] for _ in range(2))
    >>> u = ut3.UniformTuckerTensorTrain.from_t3(theta, N=6, n=4, r=4).data
    >>> ud = ut3.UniformTuckerTensorTrain.from_t3(direction, N=6, n=4, r=4).data
    >>> pad = [1.0 - m for m in ut3m.ut3_apply_masks((np.ones_like(ud[0]), np.ones_like(ud[1]), ud[2], ud[3]))]
    >>> dirty = (ud[0] + 1e3 * pad[0], ud[1] + 1e3 * pad[1])               # garbage in the direction's padding
    >>> KB, KG = ut3s.ut3_probe_corewise_hessian(u, packing.pack_vectors(ww, N=6), packing.pack_vectors(zt, N=6), dirty)
    >>> ref = t3p.t3_probe_corewise_hessian(theta.data, ww, zt, direction.data)
    >>> all(np.allclose(KG[i][:G.shape[0], :G.shape[1], :G.shape[2]], G) for i, G in enumerate(ref[1]))
    True
    >>> float(np.abs(KG * pad[1]).max()), float(np.abs(KB * pad[0]).max())   # the padding: exactly zero
    (0.0, 0.0)
```

  (The two `pack_vectors` calls are the change; the line is 119 columns with its indent.)
- `ut3_apply_corewise_hessian`: The uniform twin of :py:func:`~t3toolbox.backend.apply.t3_apply_corewise_hessian`
  (``theta`` and ``theta_hat`` masked with ``theta``'s masks, ``ww`` packed, the output re-masked), as
  :py:func:`ut3_probe_corewise_hessian`. (Unchanged: "``ww`` packed" was already true of what it takes.)
- `ut3_entries_corewise_hessian`: The uniform twin of
  :py:func:`~t3toolbox.backend.entries.t3_entries_corewise_hessian` (**``index`` one integer array ``(d,) + W``**;
  the one-hot vectors are never formed: the kernel gathers and scatters columns), as
  :py:func:`ut3_apply_corewise_hessian`. (Replaces "(``index`` unpacked -- the one-hot vectors are built packed inside
  the kernel)", which was false: the entries kind's kernels gather.)

**`utv_sampling`'s module docstring**, its first paragraph (the second, on the transposes, unchanged):

```text
Uniform tangent sampling (UT3Tangent probe / apply / entries).

The uniform mirror of the ragged ``T3Tangent`` sampling frontend. The functions ``utv_{probe,apply,entries}`` and
their transposes take the ragged ``tv_*`` signatures, with every per-mode argument packed (the input jets one array
``(d,)+F_in+W+(N,)``, the entries index one integer array ``(d,)+W``, a probe ``c`` one array ``(d,)+F+W+[K]+C+(N,)``),
and are one call of the engine (:py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`) on the frame's
six elements: the engine selects away the padding of the frame, of **the variations, with the frame's masks** (the
variations' own masks are not read; a uniform tangent's variation masks are the frame's gauge masks) and of the
sample, and of every output. A ragged frame is refused, naming the ragged twin; ``utv_probe`` returns the packed
form. **A packed array carries no mode sizes:** one packed for other mode sizes at the same ``N`` is accepted with no
error and read wrongly; check the ragged data first (:py:mod:`~t3toolbox.backend.packing`'s checkers), or use the
frontend's ``PackedVectors``, which carries them and is checked.
```

- `utv_probe`: ... one call of the engine on the frame wanting ``Jp``. Only ``variations[:2]`` is read, masked by the
  FRAME's masks (a uniform tangent's variation masks are derived from its frame's; their own are not read). **``ww``
  is packed, and so is the result, its padding exactly zero.** (Replaces the "**Mirrors** ..." sentence.)
- `utv_probe_transpose`: ... the engine's ``JtJp`` with ``c`` held as ``Jp`` **(``ww`` and ``c`` packed)**, then the
  result variation masks attached, ... (Replaces "(a ragged ``c`` packed here)".)
- `utv_apply`, `utv_entries`, `utv_apply_transpose`, `utv_entries_transpose`: today's texts.

---

## 3. The engine's texts (`backend/sampling_variables.py`)

**The module docstring, the entries paragraph** (`:194-198`), its second sentence:

> Its sample is the integer ``index``, numpy's multi-index: on the ragged layout ``d`` integer arrays of one shape ``W``
> (a member may be a Python integer or a list, read once, on entry), on the uniform layout one integer array
> ``(d,) + W``, packed (:py:func:`~t3toolbox.backend.packing.pack_index`).

(Replaces "...on the uniform layout one array ``(d,) + W`` (a sequence given there is read as one array).")

**"The stacks."** (`:296-302`), its first sentence:

> ``W`` is read once off the sample (``w[0]`` after its jet axes, or the axes of a packed sample between its jet axes
> and its edge; for entries off ``index[0]``, or the axes of a packed index after its first), ``C`` by
> :py:func:`frame_stack_shape` and ``K`` off ``V[0]`` or ``D_dot[0]`` (off the supercore ``V`` or ``D_dot`` on the
> uniform layout); the steps see only their lengths ...

(the rest of the paragraph unchanged).

**"The ragged layout takes sequences only."** (`:304-315`): its last sentence, "On the uniform layout the index is
read as one array (a sequence first by ``np.asarray``), its dtype (an integer, not bool) and its values against the real
mode sizes.", is deleted (the next paragraph says it).

**"The uniform layout."** (`:317-337`) replaced whole:

> **The uniform layout takes the packed form only.** A uniform frame is ``(D, U, L, R, shape, masks)``, today's
> uniform frame ``.data``, and a uniform point ``(B, G, shape, masks)``, ``UniformTuckerTensorTrain.data`` (the
> layout first, by ``is_ndarray``, then the count). The supercores have the site index ``d`` leading; the masks and
> ``shape`` are host values, static: a traced mask raises (under ``jit``, pass the frame inside its object, where the
> masks and ``shape`` are ``aux_data``, or close over them). Every per-mode argument is one array, its mode axis
> first: the input jets ``(d,)+F_in+W+(N,)``, the entries index ``(d,)+W`` (an integer dtype, not bool), a probe ``y``
> and full weight ``(d,)+F+W+C+(N,)``, a held variable of the type of ``z`` likewise; every direction and ``Vc`` is
> one supercore. Anything else is refused on entry with a ``TypeError`` naming the packer and the frame's padded width
> (:py:func:`~t3toolbox.backend.packing.pack_vectors` ``(ww, N=...)``,
> :py:func:`~t3toolbox.backend.packing.pack_index`): the engine never converts a form. The packer brings the modes'
> jet axes to their largest size by zero coefficients, which are data; only the mode edge is padding. The sizes are
> read off the supercores' own shapes and the packed sample's, not slice by slice. **A packed array carries no mode
> sizes, and the engine holds none for it:** the frame's ``shape`` says where each mode's real slots end, and a
> per-mode argument packed for other mode sizes at the same ``N`` is accepted with no error and read against them
> (slots beyond ``N_i`` dropped, missing ones read as zero). Keeping the widths right is the caller's precondition:
> check the ragged form with the checkers of :py:mod:`~t3toolbox.backend.packing` before packing, or use the
> frontend's ``PackedVectors``, which carries its mode sizes and is checked against the tensor's.
>
> **Junk in the padding is never read.** The engine selects every input's padding away on entry, ``where(mask, x,
> 0)`` with the zero of ``x``'s own dtype and on ``x``'s own array module, before the dtype is chosen and anything is
> cast or computed: the stores with their own masks; ``V``, ``H`` and ``Vc`` with the frame's variation masks;
> ``D_dot`` and ``L_dot`` with the frame's ``D`` and ``L`` masks, never the point's (a superset at TT slack); every
> Tucker-shaped input, the sample and probe's ``y`` and full weight with the shape mask on the mode axis ``N`` (the
> sample's jet axes untouched: their slots are coefficients); a held variable with its table's masks. The block weight
> and apply's and entries' data have no edge and nothing to select. So the padding of every input may hold anything,
> ``inf`` and ``nan`` included, and every output is what it is with zero padding: a selection does no arithmetic on
> what it discards, where a product by the mask would make ``0 * inf`` a ``nan``. *[Added by the part R closer,
> decision 147's correction (F-S1):]* Selecting before the cast keeps the junk out of the cast as well: cast first,
> the numbers would be the same (the selection would discard what the cast made of the junk), but a float64 ``1e200``
> cast to float32 overflows, with numpy's warning. (The rest of the uniform library masks by a product: the padding
> of the cores of a uniform tensor must be finite there.) The start values carry ones on the real slots of their end
> bond only. The entries kind's numpy index outside ``[-N_i, N_i)`` raises an
> ``IndexError`` as on ragged, and a negative one counts from ``N_i``; a jax index is not checked (out of range it
> reads a zero column). The steps see no mask: the site rows go through ``xmap`` and the sweeps through ``xscan``
> over the leading ``d``, the terms with ``over_orders='scan'``; a whole step acts on one packed array at once (a map
> over the modes is one array operation, the mode axis leading). On exit every output is selected by its table
> (``_mask_variable``), **the** ``'w'`` **of probe and apply included** (the sample as read, its padding zero): every
> output's padding is exactly ``0``. The masks are layered (each family alone keeps the real parts right when every
> other operand is masked). A uniform call returns the uniform layout: a variable is one array, its index leading
> (``(d,)`` or ``(d + 1,)``).

**The engine's docstring** (`sampling_variables`): four places.

1. The checks paragraph, its sentence "On a ragged frame every per-mode argument is a tuple or a list (one array: a
   ``TypeError`` naming ``tuple(index)`` or :py:func:`~t3toolbox.backend.packing.unpack_vectors`), and an index has
   exactly ``d`` members of an integer dtype (not bool) and one shape ``W`` (a ``ValueError``)." gains after it:
   "On a uniform frame every per-mode argument is one array and every direction and ``Vc`` one supercore (anything
   else: a ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.pack_vectors` or
   :py:func:`~t3toolbox.backend.packing.pack_index` with the frame's padded width)." Its sentence "the ``d`` arrays of
   a probe ``y`` or full weight agree in everything but the edge, and the block weight has the block shape exactly, or
   a ``ValueError``" keeps its words; "(the checkers of :py:mod:`~t3toolbox.backend.packing` do, on the ragged form)"
   gains "; the rule of ``y`` and the full weight is theirs (``packing``'s rule core), stated once".
2. The dtype paragraph, its sentence "For probe and apply the sample ``w``, when wanted, is returned as given; for
   entries ..." becomes "For probe and apply the sample ``w``, when wanted, is returned as given, not cast (on the
   uniform layout its padding selected to zero); for entries ...".
3. The parameters `sample`, `y`, `full_weight`, `held`:
   - `sample`: "... On the ragged layout a tuple or a list, never one array. On the uniform layout one array, never a
     tuple or a list: the input jets packed, ``(d,)+F_in+W+(N,)`` (:py:func:`~t3toolbox.backend.packing.pack_vectors`
     with ``len_P=len(order)``), the index ``(d,)+W`` (:py:func:`~t3toolbox.backend.packing.pack_index`); its padding
     may hold anything." (Replaces "On the uniform layout the input jets may come packed, ``(d,)+F_in+W+(N,)``, or
     ragged (the engine packs them), and the index packed, ``(d,)+W``, or ragged (read as one array here).")
   - `y`: "... Needed for ``r`` and what reads it. On the uniform layout probe data are one packed array,
     ``(d,)+F+W+C+(N,)``, its padding anything." (Replaces "On the uniform layout probe data may come ragged (packed
     here) or packed, ``(d,)+F+W+C+(N,)``.")
   - `full_weight`: "For probe the form of ``y`` (on the uniform layout one packed array ``(d,)+F+W+C+(N,)``, its
     padding anything), ..." (Replaces "For probe the forms of ``y`` (on the uniform layout ragged, packed here, or
     packed ``(d,)+F+W+C+(N,)``), ...".)
   - `held`: "Variables computed earlier at this frame and sample (on the uniform layout one array each, its padding
     selected away on entry)." (Replaces "... masked on entry).")
4. `Raises`, `TypeError`: "If ``order`` is not a tuple of integers, ``held`` is not a ``HeldVariables``, a block
   weight is a tuple or a list, an apply or entries ``y`` or full weight is a tuple or a list, a held variable whose
   form is one array is a sequence, or a per-mode argument (or, on a uniform frame, a direction or ``Vc``) is not in
   the form of the frame's layout: one array on a ragged frame, a tuple or a list on a uniform one."

**`frame_padded_width`** (new; after `frame_stack_shape`, in `__all__` after it), *run*:

```python
def frame_padded_width(
        frame:  typ.Tuple,                  # a uniform frame (D, U, L, R, shape, masks) or point (B, G, shape, masks)
) -> int:                                   # N, the padded width of the supercores' mode axis, >= max(shape)
    '''The padded width ``N`` of a uniform frame or point: the last axis of its Tucker supercore, to which every
    per-mode object of the uniform layout is packed (``N >= max(shape)``; a uniform tensor may be padded wider than its
    largest mode). With :py:func:`frame_shape` and :py:func:`frame_stack_shape` it is what a backend user needs to
    check and pack data for a frame: :py:func:`~t3toolbox.backend.packing.pack_vectors` ``(ww,
    N=frame_padded_width(frame))``. A ragged frame or point has no padded width (its per-mode objects are never
    packed): a ``TypeError``. Anything else raises as :py:func:`frame_form` does. A Python int, read from a static
    shape, so it runs under ``jax.jit``.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling_variables import frame_padded_width
    >>> Bsc, Gsc = np.ones((2, 2, 6)), np.ones((2, 2, 2, 2))        # supercores padded to N = 6
    >>> frame_padded_width((Bsc, Gsc, (4, 5), None)), frame_padded_width((Bsc, Gsc, Gsc, Gsc, (4, 5), None))
    (6, 6)
    >>> B, G = (np.ones((2, 4)), np.ones((2, 5))), (np.ones((1, 2, 2)), np.ones((2, 2, 1)))
    >>> frame_padded_width((B, G))                                  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: frame_padded_width: a ragged frame or point has no padded width ...
    '''
    layout, _ = frame_form(frame)
    if layout != 'uniform':
        raise TypeError('frame_padded_width: a ragged frame or point has no padded width (its per-mode objects are '
                        'tuples or lists of d arrays, never packed); got a ragged one (tuples of cores)')
    return int(np.shape(frame[0])[-1])
```

**`frame_stack_shape`'s docstring**, its sentence "With :py:func:`frame_shape` it is what the data checkers of
:py:mod:`~t3toolbox.backend.packing` need from a frame." becomes "With :py:func:`frame_shape` it is what the data
checkers of :py:mod:`~t3toolbox.backend.packing` need from a frame, and with :py:func:`frame_padded_width` what the
packers need of a uniform one." **`frame_shape`'s** docstring: unchanged.

**`_masked`** (the private helper, its body selection; the name kept, the patch point of the negative controls):

```python
def _masked(
        x:      NDArray,                    # (lead,) + stacks + core: lead d or d+1, the stacks ending in C
        spec:   typ.Tuple,                  # one (family, part) per trailing core axis
        masks:  typ.Dict[str, NDArray],     # the families, host numpy
) -> NDArray:                               # x with its padding zero, by selection: x's dtype and array module
    """``where(mask, x, 0)``: the masks of ``spec``, each a host array ``(lead,) + C + (size,)`` (``N``'s with no
    ``C``) placed on its axis, right-aligned against the stacks so that a ``W`` or ``K`` before ``C`` broadcasts, and
    their AND formed on the host. The zero has ``x``'s dtype and the selection is made by ``x``'s own array module, so
    nothing is promoted or moved; nothing of the padding is read into an arithmetic operation (``inf`` and ``nan``
    there come out ``0``). No mask, no change."""
```

**The steps' block comment** (`sampling_steps.py:914-920`), its sentence "_modes gives the arrays of a value of the type
of z, each with its block row, its full weight's array and the number of mode-edge axes after its stacks" becomes
"_modes gives the arrays of a value of the type of z (one per mode of a tuple, or the one packed array whole, its mode
axis leading), each with its block row (the whole table for a packed array), its full weight's array, the number of
mode-edge axes after its stacks and the number of mode axes before its jets". `_modes`' docstring gains: "A packed probe
object is one entry, the whole block table with it, the mode axis summed or kept by the caller: the map over the modes
is one array operation." `w_tilde_step`'s "(packed in, packed out on the uniform layout)" stays true; `w_one_hot_step`'s
docstring, its last two sentences become "The index as the engine holds it: the tuple of ``d`` members on the ragged
layout (:py:func:`~t3toolbox.backend.jets.index_to_one_hot`), one array on the uniform one, where the vectors are one
comparison of the index against ``arange(N)`` (the engine has checked it against the real ``N_i`` and wrapped a negative
one), zero beyond each mode's size. Made only when ``'w'`` is wanted: nothing else reads it."

---

## 4. The other library texts that change (exact replacements)

| file | where | new text |
|---|---|---|
| `backend/ut3_operations.py` | module docstring, its second paragraph | "``ut3_squash_tails``/``ut3_reverse``, stack/unstack + leaf structure. The per-mode objects of the uniform layer (packing, unpacking, the form reader) are :py:mod:`~t3toolbox.backend.packing`'s." |
| `backend/uniform_fitting.py` | module docstring, first paragraph | ":py:func:`pack_batch` packs the loop-invariant sample and data of a ragged :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` ONCE (with :py:func:`~t3toolbox.backend.packing.pack_vectors` and :py:func:`~t3toolbox.backend.packing.pack_index`), so the optimizers run fully packed -- no per-matvec pack/unpack: ``newton_cg(geom, oracle, pack_batch(batch, N), (x_sc[0], x_sc[1]))`` with a uniform geometry (...)." (the rest unchanged) |
| `backend/uniform_fitting.py` | the block comment above `pack_batch` | "Packing a batch. Packs a ragged batch's LOOP-INVARIANT sample and data ONCE (the input jets to the supercore mode width N; the probe y and full weight, d-lists -> packed (d,)+F+W+C+(N,) arrays; the entries index (d,)+W), so the backend LocalModel/optimizers run FULLY PACKED ..." (the rest unchanged) |
| `backend/uniform_fitting.py` | `pack_batch`'s docstring, first paragraph | "Pack a ragged :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` once for the uniform layout, by its kind and jet shape: the input jets with :py:func:`~t3toolbox.backend.packing.pack_vectors` and ``len_P=len(order)``, which brings each jet axis to its largest size across the modes by writing zero coefficients (data, not padding: an input jet is zero beyond its slots, O-45), and a probe ``y`` and full weight with the same packer, each to ``(d,)+F+W+C+(N,)`` with zero padding; the entries index with :py:func:`~t3toolbox.backend.packing.pack_index`, ``(d,) + W`` (it has no edge: nothing is padded and ``N`` does not apply). The data and the full weight of apply and entries (one array, no edge), the block weight (the same array on both layouts), the scale and the drawn indices are not packed. ``N=None`` is the largest mode size of the batch's ragged members (the sample's, or ``y``'s, or the full weight's)." Its "**What raises**" paragraph gains first: "a ``TypeError`` for a member already packed (one array: the batch is packed once; a packed batch is not packed again), a ``ValueError`` for a batch with no per-mode member;". Its examples unchanged but the last, which gains, *run*: `>>> pack_batch(LeastSquaresBatch('probe', (), packing.pack_vectors(ww, len_P=1), None))` with `TypeError: pack_batch: packs a ragged batch, once: ...` (+IGNORE_EXCEPTION_DETAIL; the doctest imports `t3toolbox.backend.packing as packing`) |
| `backend/fitting.py` | `LeastSquaresOracle`'s docstring, the sentence "what the engine computes (``f``, ``r_block_sumsq``, ...) the engine masks, by a product." | "what the engine computes (``f``, ``r_block_sumsq``, ...) the engine masks, by selection too: junk in either padding, ``inf`` and ``nan`` included, reaches no output. On a uniform frame the batch is packed (:py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`): a ragged sample, ``y`` or full weight is refused, whatever is asked." |
| `backend/fitting.py` | `_y_metric_y_terms`' docstring, "on a uniform frame a ragged object mode by mode against ``N_i``, a packed one whole against ``(d,) + F + W + C + (N,)``" and "a ragged ``y`` or full weight, once checked, is packed (``pack_if_ragged``, as the engine does), then both are masked" | "on a uniform frame one packed array, whole against ``(d,) + F + W + C + (N,)`` (a tuple or a list: a ``TypeError`` naming ``pack_batch``)"; "``y`` and the full weight are masked" |
| `backend/fitting.py` | `LeastSquaresBatch`'s docstring, "``(d,)+F_in+W+(N,)`` on the uniform layout, :py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`" | unchanged (true) |
| `backend/data_preparation.py` | `ut3_unscale_coordinates`' docstring | its second paragraph: "The uniform twin of :py:func:`t3_unscale_coordinates`: the last axis of the Tucker supercore is multiplied by the scales of its mode, at all modes at once. ``scales`` is the ragged sequence that was given to :py:func:`rescale_coordinates`, packed: one array ``(d, N)`` (:py:func:`~t3toolbox.backend.packing.pack_vectors` ``(scales, N)``, ``N`` the supercore's width)." Its third, "The ranks do not change, so the masks, the shape and the TT supercore are returned as given.", becomes "The ranks do not change: the masks and the shape are returned as given." Its paragraph "What holds in the padding." becomes: "**What holds in the padding.** The scales' padding (beyond each mode's size ``Ni``) and the Tucker supercore's (beyond its rank and its mode sizes, by the masks and the shape it holds) are selected away before anything is computed, so they may hold anything, ``inf`` and ``nan`` included, and the output's padding is exactly zero on both axes. The TT supercore is returned with its real
slots as given and its padding selected to zero (the left bonds and the down mask): every padded slot of the output is
zero. The real entries depend on no padding." Its paragraph "``scales`` is not checked here." becomes: "**What is checked.** ``scales`` is one array of shape ``(d, N)`` (a tuple or a list: a ``TypeError``; another shape: a ``ValueError``); its widths cannot be checked once packed: :py:func:`check_coordinate_scales` checks the ragged form first." The parameter `scales`: "NDArray / Packed, shape ``(d, N)``: one scale per coordinate." Its `Raises` section (new): "TypeError: If ``x`` is ragged or ``scales`` is not one array. ValueError: If ``scales`` is not of shape ``(d, N)``." Its example's call becomes `prep.ut3_unscale_coordinates(ux, packing.pack_vectors(scales, N=6))` with `import t3toolbox.backend.packing as packing` (*run*: the output lines unchanged). |
| `backend/data_preparation.py` | `check_coordinate_scales`' docstring, "``ut3_unscale_coordinates``" in its first paragraph's list of functions that take the ragged form | "the ragged form :py:func:`rescale_coordinates` and :py:func:`t3_unscale_coordinates` take (and, packed, :py:func:`ut3_unscale_coordinates`)" |
| `backend/jets.py` | `_metric`'s docstring, "masking them is the caller's (the engine's, by a product; the oracle's, by selection)" | "masking them is the caller's (the engine's and the oracle's, by selection)" |
| `uniform_tucker_tensor_train.py` | `apply`, `probe`, `probe_corewise_transpose`, `unscale_coordinates`: "its padding may hold any finite value; it does not reach a real entry" (4 places) | "its padding may hold anything, ``inf`` and ``nan`` included; it does not reach any entry of the result" |
| `uniform_tucker_tensor_train.py` | `unscale_coordinates`: its own shape check (U6) and its `Raises` "or its array not ``(d, N)``" | the check deleted; the `Raises` line: "If its mode sizes are not this tensor's ``shape`` or its width not this tensor's ``N``; or (from :py:func:`~t3toolbox.backend.data_preparation.ut3_unscale_coordinates`) its array is not ``(d, N)``." |
| `uniform_manifold.py` | the two `UT3Tangent` sentences "its padding may hold any finite value" | as above |
| `t3toolbox/optimizers.py` | the translation's three `ut3_operations.unpack_vectors(` | `packing.unpack_vectors(` (code; P17 deletes the translation) |

---

## 5. The pages (the definitional lines K5 makes false; the narrative stays P19's)

- **`docs/uniform_equivalence_contract.md`**, the section "The vector I/O boundary — packedness mirror" (`:95-127`):
  its title becomes "The vector I/O boundary — one form per layer"; its first paragraph: "The sampling ops (``probe`` /
  ``apply`` / ``entries`` and their derivatives) take mode-**vectors** across the ragged/uniform seam, and ``probe``
  returns them too. **The container is the form**: a tuple or a list of ``d`` arrays is ragged, one array (its mode axis
  first, every mode zero-padded to the common width ``N``) is packed. The ragged layer takes the ragged form, the
  uniform layer the packed one, in the backend and in the frontend (where the packed form is a ``PackedVectors``, the
  array with its mode sizes); neither converts for its caller."; its two bullets become one: "Here the contract holds
  *after unpacking*: ``unpack(op_uniform(pack(v))) == op_ragged(v)``, equivalently ``op_uniform(pack(v)) ==
  pack(op_ragged(v))``, up to zero coefficients on the jet axes of input jets whose jet sizes differ by mode (the same
  polynomial)."; its paragraph "So the contract is not weakened ..." keeps its first two sentences and ends: "A backend
  user packs once with :py:func:`~t3toolbox.backend.packing.pack_vectors` / ``pack_index`` (the width
  :py:func:`~t3toolbox.backend.sampling_variables.frame_padded_width`) and unpacks a probe result with
  ``unpack_vectors``." (replacing "the ragged form is the drop-in ... the exposed ``pack_vectors`` / ``unpack_vectors`` /
  ``pack_if_ragged`` helpers."). **"The fill must be finite."** becomes: "**What the padding may hold.** The sampling
  layer selects the padding of every input away (``where(mask, x, 0)``), so there the padding of data may hold
  anything, ``inf`` and ``nan`` included; the rest of the uniform library masks by a product, and ``0 × NaN = NaN``,
  so the padding of a uniform tensor's cores must be finite. Zeros are the robust fill, and every packed object the
  library returns has them; packed vectors always travel with their shape information (the fill is never used to infer
  shape)."
- **`docs/naming_conventions.md:219-221`** (Fitting/optimization is role-named): "``pack_sample``/``pack_data``, and
  the packedness utilities (``is_packed``, ``pack_if_ragged``)" becomes "``pack_batch``; the packers and the form
  reader are :py:mod:`~t3toolbox.backend.packing`'s".
- **`docs/glossary.md:113`**, the entry "packed vectors": "(``pack_vectors``, ``unpack_vectors``, ``pack_if_ragged``;
  also: packedness mirror)" becomes "(:py:mod:`~t3toolbox.backend.packing`; the frontend's ``PackedVectors``)" and its
  sentence on the mirror, if any, "each layer takes its own form; nothing converts for its caller" (the build reads the
  entry whole and writes the replacement into this file before it is applied).
- `docs/contributor/testing_strategy.md:77-80` ("Garbage means FINITE garbage. The masks act by multiplication"),
  `docs/uniform_masks_vs_ranks.md`, `docs/contributor/weighted_internals.md`, `verification_records.md`,
  `fitting_internals.md` (the text scan's FINITE and PRODUCT lines): **P19's and K7's** (the narrative; the testing note
  with K7's hostile fixtures), listed by line in §6.

---

## 6. The text scan, classed (`text_scan.py`; record `text_scan_b7f54141.txt`, 121 lines)

| family | lines | K5 |
|---|---|---|
| DELETED | 43 | the code and texts of the deleted names (`ut3_operations` 11, `ut3_sampling`, `utv_sampling`, the engine, `uniform_fitting` 12, `fitting`, `data_preparation`, `optimizers` 3) go with them; the three pages' lines in §5 |
| MIRROR, EITHER, AUTOPACK | 45 | the twins' (§2), the engine's (§3), `ut3_operations`' (§4), `data_preparation:573` (§1): rewritten. **Kept, true after K5:** `common.py:81` (`RaggedOrPacked`), `jets.py:919`, `:1485-1515` (`probe_data_metric` and `affine_jet` are parametric, the plan's §3.3), `packing.py:898` (the core's own description), `optimizers.py:446` (the frontend's batch) |
| FINITE, PRODUCT | 25 | the frontend's six "any finite value" (§4); `jets._metric`, `LeastSquaresOracle` (§4); the engine's `_masked` and module text (§3); the contract page (§5). **P19 / K7:** `testing_strategy.md` (2), `uniform_masks_vs_ranks.md`, `weighted_internals.md`, `verification_records.md`, `fitting_internals.md`, `utv_operations.py:2` (the uniform library outside sampling: true, they multiply), `ut3_conversions.py` (likewise) |
| ECHO, SEQINDEX | 8 | the engine's (§3) |

The build's last check: the scan on the built tree finds only the lines classed "kept" or "P19 / K7" above.
