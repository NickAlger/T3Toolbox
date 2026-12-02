# K3: the texts (revision 3)

Revision 0 and 1: the designer, 2026-12-01, against `569baaa6`. **Revision 2: part A's implementer, 2026-12-01 night,
against `f5ba7b30` (library, tests, pages and examples identical to `569baaa6`).** The design is `K3_DESIGN_NOTE.md`
(revision 2). Every public text K3 changes, before and after; doctest outputs pasted from runs on the part-A text
prototype (`k3/proto_edit.py`, `k3/proto_edit_r1.py`, then `k3/protoA.py`, applied to a `git archive` of the tree;
the drafted blocks in `k3/partA_doctests_draft.txt`, run by `k3/partA_rundocs.py`: 10 blocks, 132 examples, 0
failed). A docstring describes the tree it is in and names no slice or part. `file:line` refer to `f5ba7b30`.

**Revision 3 (part A's implementer, after `K3_partA_TEXTS_REVIEW_r1.md` and the orchestrator's rulings; every
finding answered in `K3_partA_TEXTS_RESPONSE_r1.md`).** The prototype `k3/protoA.py` extended to it (S2, S4, P1 to
P3, M1, M2, M10, M13), the drafted doctests rerun on it (10 blocks, 133 examples, 0 failed), its attack recorded
(`k3/attackA_records.txt`), the battery rerun (315 records, 0 differ). What changed: §0 (R3 reachable on every path,
S2; R1u for the uniform index, S4; D2b; E1, E2, A4, A7, A8, E5's words); §3 rewritten, every index signature written
out as it will stand (S3, S5); §5.1 (M6, M7, M8, S4's `_uniform_index`), §5.3 (e) (M3, M5), §5.4 (c) (S2, S5, S7),
§5.5 (a) (M3, M4), §5.6 (S6: a `See Also` per face), §5.7 (S5, S7, S2's `take`), §5.14 (D2b, P1 ruled), §6 (S1, the
README). P1 to P3 are ruled yes (decision 102): rows A7, A8 and B0 are the design.

**Revision 4 (part A's second builder, 2026-12-02; decision 106).** R1u's row (§0) and `_uniform_index`'s docstring
(§5.1 (c')), with the last sentence of §5.1 (b)'s paragraph, say exactly what is refused: the dtype of the index read
as one array, so a sequence mixing bools and integers passes (numpy promotes it), as in 2026.5.0. §3's
`_index_member`: the first comment moved one column left, to its group's column.

**Revision 5 (part A's third builder, 2026-12-02; decision 107).** Row E5 and `_check_form`'s docstring (§5.1 (f)):
the refusal of a held indexed variable given as one array on a ragged frame states the count the variable has; "one
per mode" and `unpack_vectors` only for a per-mode variable of the type of `z`; a site variable "one per core", a bond
variable `d + 1` arrays "one per bond (the two ends included)", the pair of `g` two tuples.

**Revision 6 (part A's closer, 2026-12-02; decisions 110 (b) and 111).** §5.9: `_sample_shape` returns `None` for
what is not a sequence, so that row C1 on the frontend ambient transposes states no count ("d arrays") where it said
"0 arrays". §5.7 (h): the oracle's own sums on a ragged frame read the sample by the engine's entry rule (rows E1,
E2, E3, the engine's words, through one private helper both call), so that one batch is refused by `'f'` and by
`'y_block_sumsq'` alike. §5.4 (c): `_require_index_members`' docstring says that a member's dtype is numpy's
reading of it (a list mixing bools and integers reads as integers; row R1). §8: the open grid made by `np.ix_`.

**Revision 7 (after the build review, 2026-12-02; the orchestrator's rulings on its points).** §9, made by
`k3/steps/step8.py`: the page passage and `TuckerTensorTrain.entries`' docstring say how numpy reads a list on every
supported version (the line printing it is dropped); two comments of the page's block corrected; the engine's check of
the sample renamed `_require_ragged_engine_sample`, and it and K2's `packing._require_ragged_sample` each name the
other. The blocks of §1, §5.7 (h) and §8 that §9 replaces stay as they were (steps 3, 4 and 5x read them); a note at
each says so.

**Status (revision 2).** Everything is in full: §0 (every refusal: revision 2 adds R0, A5, A6, A7, A8, D3, B0 and
corrects E3 and A4, decision 100 and §8 of the note), §1 to §4 and §6 as revision 1 had them (§7 lists their
corrections), and §5, part A's texts, in full (revision 1's list replaced). Rows A7, A8 and B0 are designed but wait
for the orchestrator's ruling (note §9).

## 0. Every refusal K3 adds or changes (the design, which tests match)

`<given>` is `packing._given(value)`: `one array (packed)`, `a tuple (ragged)`, `a dict`, ... `<d>` is the count the
function knows (`d` where it does not). A regex in a test matches the words before the first `;`.

| row | function | condition | exception | message |
|---|---|---|---|---|
| C1 | `packing.check_vectors` (and so every frontend probe / apply method, the batch's `check`) | `vectors` not a tuple or a list (read before `shape`, S1) | `TypeError` | `vectors must be a tuple or a list of <d> arrays, one per mode, the i-th of shape <form> (the ragged form: check before packing, since a packed array has lost the widths N_i); for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` (K2's message with the clause added, M2) |
| C2 | `packing.check_probe_data`, `check_probe_full_weight` (and the batch's `check`) | `y` / the full weight not a tuple or a list | `TypeError` | K2's message, the clause `; for one packed array use packing.unpack_vectors(packed, mode_sizes)` inserted before `; got <given>` |
| C3 | `packing.check_index` (every frontend entries method, the batch's `check`) | `index` not a tuple or a list | `TypeError` | K2's, unchanged: `index must be a tuple or a list of <d> integer arrays, one per mode, each of shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got <given>` |
| E1 | `sampling_variables` on a ragged frame (so every ragged entries face) | the index not a tuple or a list | `TypeError` | `sampling_variables: on a ragged frame the entries index is a tuple or a list of <d> integer arrays, each of shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got <given>` (revision 3: `<d>`, the number, M2) |
| E2 | `sampling_variables` on a ragged frame (every ragged probe / apply face) | the input jets not a tuple or a list | `TypeError` | `sampling_variables: on a ragged frame the input jets are a tuple or a list of <d> arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` (revision 3: `<d>`) |
| E3 | `sampling_variables` on a ragged frame | an index of `len != d` | `ValueError` | `sampling_variables: the entries index has one member per mode, d = <d>; got <n>` |
| E4 | `sampling_variables._data_space_arrays` | ragged frame, a probe `y` / full weight as one array | `TypeError` | `sampling_variables: on a ragged frame <what> of the probe kind is a tuple or a list of d arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` |
| E4b | the same | an apply / entries `y` or full weight given as a tuple or a list (both layouts) | `TypeError` (was `ValueError`) | unchanged words: `sampling_variables: <what> of the <kind> kind is one array, of the type of z; got a <type>` |
| E5 | `sampling_variables._check_form` (held variables) | ragged frame, a held indexed variable given as one array (revision 5, decision 107: the words by what its tuple runs over) | `TypeError` | a per-mode variable of the type of `z` (`Jp`, the `c` of a probe transpose, `r`, `z`, `w_tilde`): `sampling_variables: on a ragged frame the held <name> (the c of a transpose, the r of a Hessian) is a tuple or a list of <d> arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got one array (packed)`; any other: `sampling_variables: on a ragged frame the held <name> is a tuple or a list of <n> <per>; got one array (packed)`, `<n>` its count and `<per>` `arrays, one per core` (a site variable, `xi`, `eta`, ...: `d`), `arrays, one per bond (the two ends included)` (a bond variable, `mu`, `nu`, ...: `d + 1`), `tuples (the blocks of the Tucker cores, those of the TT cores)` (the pair `g`, `JtJp`, `Kp`: 2; each of its two members a site variable) |
| R1 | `packing._require_index_members`, called with the prefixes `sampling_variables: `, `index_to_one_hot: `, `dense_entries: `, `t3_entries_ambient_transpose: `, `LeastSquaresBatch: ` | a member of a dtype that is not integer (bool, float, a string); the dtype is numpy's reading of the member, so a list mixing bools and integers, `[True, 0]`, reads as integers and passes, as in 2026.5.0 (revision 6, the build review's preparation; for P19) | `ValueError` | K2's: `<prefix>index[<i>] must be an integer array; got dtype <dtype>` |
| R2 | the same | members of different shapes (`(7,)` and `(1,)`, either order) | `ValueError` | K2's: `<prefix>index[<i>] has shape <s>, where index[0] has <s0>: the d arrays of an index have one shape W, exactly (they are not broadcast)` |
| R3 | the same (`_index_member`; revision 3: reachable on every path, since the reader runs before anything converts a member, S2) | a member numpy (or jax, for traced leaves, B3) cannot read as one array | `ValueError` | K2's: `<prefix>index[<i>] is neither an integer array nor an integer or a (nested) list of integers of one shape: numpy cannot read it as one array` |
| L1 | `sampling_variables._require_layout` (the 18 ragged faces) | a uniform point or frame | `TypeError` | `<face> is the ragged layer's function: its point or frame is tuples of cores (a TuckerTensorTrain's .data, a T3Frame's); got a uniform one (supercores); for a uniform object call <module>.<twin>` (e.g. `ut3_sampling.ut3_probe`, `utv_sampling.utv_entries`) |
| A1 | `index_to_one_hot`, `dense_entries`, `t3_entries_ambient_transpose`, the dense reference's `_setting` | the index not a tuple or a list | `TypeError` | `<function>: the index is a tuple or a list of d integer arrays, each of shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got <given>` |
| A2 | `t3_probe_ambient_transpose`, `t3_apply_ambient_transpose`, `dense_probe`, `dense_apply`, the reference's `_setting` | `ww` not a tuple or a list | `TypeError` | `<function>: the input jets ww are a tuple or a list of d arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` |
| A3 | `t3_probe_ambient_transpose` | the probe `c` not a tuple or a list | `TypeError` | `t3_probe_ambient_transpose: c is a tuple or a list of d arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` |
| D2 | the dense reference's `_setting` (its own statement: it imports nothing of the library) | a member of a dtype not integer, or bool; members of two shapes | `ValueError` | `the dense reference: index[<i>] is an integer array (not bool); got dtype <dtype>`; `the dense reference: index[<i>] has shape <s>, where index[0] has <s0>: one shape W, not broadcast` |
| D1 | the dense reference's `_setting` | a stacked frame (`np.ndim(D[0]) != 2`) | `ValueError` | `the dense reference has no stack C (D[0] has shape <s>): apply it to each element of the stack` |
| K1 | `packing._check_against_z`, a probe object read mode by mode (the oracle's own sums on a ragged frame) | one array | `TypeError` | `<what> of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form); for one packed array use packing.unpack_vectors(packed, mode_sizes); got one array (packed)` |
| K2 | `packing._check_against_z`, one array read whole | a tuple or a list | `TypeError` (was `ValueError`) | unchanged words: `<what> of the <kind> kind is one array, of the type of z; got a <type> of length <n>` |

**Revision 2 (decision 100; note §3.13, §8, §9).** The count is checked **before** the members wherever an index is
read, and an empty index is a `ValueError` on every path (it leaked an `IndexError` from the member reader). Rows
changed and added:

| row | function | condition | exception | message |
|---|---|---|---|---|
| E3 (changed: before the members) | `sampling_variables` on a ragged frame | an index of `len != d`, `()` and `[]` included; checked after E1, before R1 to R3 | `ValueError` | `sampling_variables: the entries index has one member per mode, d = <d>; got <n>` |
| A4 (changed: before the members) | `index_to_one_hot` | `len(index) != len(shape)`, the empty index included; after A1, before R1 to R3 | `ValueError` | `index_to_one_hot: the index has one member per mode, len(shape) = <d>; got <n>` (revision 3: A6's words, M1) |
| A5 (new; replaces `dense_entries`' `an index with <d> rows for a tensor with <n> axes`) | `dense_entries` | no member, or more members than `T` has axes; after A1, before R1 to R3 | `ValueError` | `dense_entries: the index has one member per mode, 1 <= d <= T.ndim = <n>; got <d>` |
| A6 (new, F2) | `t3_entries_ambient_transpose` | `len(index) != len(shape)` (a (d+1)-th member was dropped silently, a (d-1)-th one leaked an `IndexError`); after A1, before R1 to R3 | `ValueError` | `t3_entries_ambient_transpose: the index has one member per mode, len(shape) = <d>; got <n>` |
| D3 (new) | the dense reference's `_setting` | `len(index) != d`; after A1, before D2 | `ValueError` | `the dense reference: the index has one member per mode, d = <d>; got <n>` |
| R0 (new) | `packing._require_index_members`, every caller (its own guard, for a caller that does not know `d`: the batch's `_W`, under `n_measurements` and `take`) | no member | `ValueError` | `<prefix>the index has no member: one integer array per mode, d >= 1` |
| A7 (new; P1, ruled yes) | the dense reference (`_modes_of_data`: `y` and the full weight of the probe kind; `w_tilde` is not read through it) | one array | `TypeError` | `the dense reference: <what> of the probe kind is a tuple or a list of d arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got one array` |
| A8 (new; P1, ruled yes) | the same, apply and entries | a tuple or a list | `TypeError` (was `ValueError`) | `the dense reference: <what> of the <kind> kind is one array, got a <type>` (the prefix added, M13) |
| D2b (new, revision 3: S2) | the dense reference's `_setting` (its own lines) | a member numpy cannot read as one array (an uneven nested list) | `ValueError` | `the dense reference: index[<i>] is not one array of integers (numpy cannot read it)` |
| R1u (new, revision 3: S4, ruled) | `sampling_variables._uniform_index` (every uniform entries call: `ut3_entries` and its twins, a uniform entries fit, `ux.entries`) | an index whose dtype, read as one array (a sequence is read by `np.asarray` first), is not integer or is bool | `ValueError` | `sampling_variables: the entries index must be an integer array; got dtype <dtype>` (R1's words for one array; only the dtype is read, so it holds under `jit`). **Not refused** (revision 4, decision 106): a sequence mixing bools and integers, `(True, 0, 1)`, which numpy reads as one integer array, the bool as 1, as in 2026.5.0; K4/K5 close it by construction (the uniform layer takes one array only); listed for P19 |
| B0 (new; P2, ruled yes) | `LeastSquaresBatch._W` (so `n_measurements`, `take`) | a sample of neither form (`None`, a generator, a dict) | `TypeError` | `LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array whose first axis is the mode (packed); got <given>` |

**C1, made exact.** `check_vectors` reads the form before `shape` (S1); its `<d>` is `len(shape)` when `shape` is a
tuple or a list, else `d`. **The order on each path** (what a test of two faults meets first): the container, then the
count, then the members (dtype, then shape, member by member), then the range (numpy only). The frontend meets
`check_index`'s own order (the shape, the container, the count, the members), the uniform frontend until K4 the same
through `_check_sample`.

## 1. `TuckerTensorTrain.entries` (`tucker_tensor_train.py:3458-3566`)

Signature, before (`:3458-3461`):

```text
    def entries(
            self,
            index:  NDArray,                    # index^d, shape=(d,)+W, int (a nested list is converted)
    ) -> NDArray:                               # z: ℝ, shape=W+C
```

After:

```text
    def entries(
            self,
            index:  typ.Sequence[typ.Union[     # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W
                        NDArray,                #   exactly (not broadcast); a member is an array, an integer or a
                        numbers.Integral,       #   (nested) list of integers
                        typ.Sequence]],
    ) -> NDArray:                               # z: ℝ, shape=W+C
```

`Parameters` / `Raises`, before (`:3471-3486`):

```text
        index: NDArray
            Index array or convertible to ``NDArray`` with ``dtype=int`` and
            ``shape=(d,)+idx_stack_shape``. numpy index semantics throughout (``entries`` and all three
            transposes agree): a negative index wraps. An out-of-range index raises under numpy but
            **clamps silently under jax** (gather semantics) -- validate indices yourself on the jax path.
...
        Raises
        ------
        ValueError
            If ``len(index)`` is not equal to Tucker tensor train dimension
```

After:

```text
        index: Sequence[NDArray]
            The grid points as numpy's multi-index: a tuple or a list of ``d`` integer arrays, all of one shape
            ``W`` (``idx_stack_shape``; not broadcast), ``index[i]`` the coordinates in mode ``i``. A member may be a
            Python integer or a (nested) list of integers. For a tuple and an unstacked ``x`` the same object
            indexes the dense tensor: ``x.entries(idx)`` is ``x.to_dense()[idx]`` (a list is not: to numpy it is a
            fancy index along axis 0). numpy index semantics throughout (``entries`` and all three
            transposes agree): a negative index wraps. An out-of-range index raises under numpy but
            **clamps silently under jax** (gather semantics) -- validate indices yourself on the jax path.
...
        Raises
        ------
        TypeError
            If ``index`` is one array (of shape ``(d,) + W``: pass ``tuple(index)``) or not a tuple or a list.
        ValueError
            If ``index`` has not ``d`` members, a member is not of an integer dtype, or the members' shapes differ
            (:py:func:`~t3toolbox.backend.packing.check_index`).
```

Examples, before: the first block (`:3496-3506`). After (the first block replaced by the two below, the gotcha block
added after them; the stacked, jit and grad blocks unchanged: they pass a list of arrays and the tuple `(1,2,3)`):

```text
        Compute one entry, at a tuple of ``d`` integers:

        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((14,15,16), (4,5,6), (1,3,2,1))
        >>> result = x.entries((9, 4, 7))
        >>> result2 = x.to_dense()[9, 4, 7]
        >>> print(np.allclose(result, result2))
        True

        The index is numpy's multi-index: for a tuple and an unstacked ``x``, ``x.entries(idx)`` and
        ``x.to_dense()[idx]`` take the same object, for example the grid points ``np.nonzero`` returns:

        >>> idx = np.nonzero(x.to_dense() > 3.0)                  # a tuple of 3 integer arrays, each of shape W
        >>> print(len(idx), x.entries(idx).shape == idx[0].shape)
        3 True
        >>> print(np.allclose(x.entries(idx), x.to_dense()[idx]))
        True

        One array of shape ``(d,) + W`` is not an index (``tuple`` makes it one):

        >>> rows = np.array([[9, 0], [4, 1], [7, 2]])            # (d,) + W, W = (2,)
        >>> x.entries(rows)                                      # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        TypeError: index must be a tuple or a list of 3 integer arrays, one per mode, ... pass tuple(index) ...
        >>> print(np.allclose(x.entries(tuple(rows)), x.to_dense()[tuple(rows)]))
        True
```

(Run: `k3/doc_entries_draft.txt` on the prototype, 11 examples, passed; `k3/doc_one_hot_draft.txt` for §2.)

Revision 7: the parameter's sentence "(a list is not: to numpy it is a fancy index along axis 0)" is replaced by a
version note; the paragraph as it stands is §9 (c).

Body, before (`:3564-3566`) / after:

```text
        index = _as_index(index)
        jets.check_sample('entries', (), index, self.shape)
        return entries.t3_entries(self.data, index)
```

```text
        packing.check_index(index, self.shape)
        return entries.t3_entries(self.data, index)
```

The other sampling methods of the class change their check line only: `jets.check_sample('probe', order, ww, X)` →
`packing.check_vectors(ww, order, X)`; `jets.check_sample('entries', (), index, X)` → `packing.check_index(index, X)`,
the line `index = _as_index(index)` deleted (5 entries methods, 10 vector methods). The comment block at `:57-61`:

```text
# Inseparable from the classes (the razor's exception): the backend's checker ``jets.check_sample`` is called here,
# and the form of a direction is guarded here; everything else is the engine's (graded messages, P13).
```

after:

```text
# Inseparable from the classes (the razor's exception): the backend's checkers ``packing.check_vectors`` and
# ``packing.check_index`` are called here, and the form of a direction is guarded here; everything else is the engine's.
```

## 2. `jets.index_to_one_hot` (`backend/jets.py:1596-1676`)

Signature after (§3.5 of the note):

```text
def index_to_one_hot(
        index:  typ.Sequence[typ.Union[  # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W exactly (not
                    NDArray,             #   broadcast); a member is an array, an integer or a (nested) list of integers
                    numbers.Integral,
                    typ.Sequence]],
        shape:  typ.Sequence[int],       # the mode sizes N_i, len=d
) -> typ.Tuple[NDArray, ...]:            # e_index: V_i, len=d, elm_shape=W+(Ni,), in the default float dtype
```

The second paragraph gains, after "Index semantics are numpy's indexing, ...": nothing; `Parameters` and `Raises`,
before (`:1616-1631`):

```text
    index: NDArray
        The grid points, one row per mode. dtype=int, shape=(d,)+W
...
    Raises
    ------
    ValueError
        If ``index`` is not of an integer dtype, or has not one row per mode.
    IndexError
        If ``index`` is a numpy array and an index of mode ``i`` is outside ``[-N_i, N_i)``.
```

after:

```text
    index: typ.Sequence[NDArray]
        The grid points as numpy's multi-index: ``d`` integer arrays of one shape ``W`` (a member may be a Python
        integer or a list), ``index[i]`` the coordinates in mode ``i``. len=d, elm_shape=W
...
    Raises
    ------
    TypeError
        If ``index`` is one array (of shape ``(d,) + W``: pass ``tuple(index)``) or not a tuple or a list.
    ValueError
        If ``index`` has not one member per mode, a member is not of an integer dtype, or the members' shapes differ.
    IndexError
        If ``index`` is numpy and an index of mode ``i`` is outside ``[-N_i, N_i)``.
```

Examples, after (run on the prototype, passed):

```text
    >>> import numpy as np
    >>> from t3toolbox.backend.jets import index_to_one_hot
    >>> index = ([0, 2], [1, -1])                             # d = 2 arrays, each of shape W = (2,)
    >>> e = index_to_one_hot(index, (3, 4))
    >>> print([x.shape for x in e], e[0].dtype)
    [(2, 3), (2, 4)] float64
    >>> print(e[0].tolist(), e[1].tolist())
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    An index outside the grid has no one-hot vector (structural gotcha):

    >>> index_to_one_hot(([0, 3], [1, 0]), (3, 4))      # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    IndexError: index_to_one_hot: mode 0 has the index or indices [3], outside [-3, 3)
```

## 3. The signature of every ragged index argument (revision 3: S3, S5; replaces revision 1's)

**One type, written out, everywhere K3 writes a ragged index** (decision 92 as ruled on S5):
`typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]]`, a member being an array, an integer or a (nested)
list. `numbers.Integral` holds for numpy's integer scalars on both generations (measured: `int8`, `int32`, `int64`,
`uint16`, `intp` on numpy 2.4.6 / Python 3.11 and numpy 1.22.4 / Python 3.9). A Python `bool` is an `Integral` too,
and is refused at run time (R1); `np.bool_` is not one, and is refused likewise; the comment says "not bool", what the
type cannot. The type is longer than any column it sits in, so it is wrapped, one name a line, under its bracket, and
the comment keeps its group's column, continued under its own first line (`signature_style.md`, "Pathologically long
types"). Where the column is too close for the bracket line, the whole signature's comment column moves right (said
at each). The modules that did not import it import `numbers` (`entries`, `jets`, `tucker_tensor_train`, `manifold`;
`packing` has it; `fitting` gains it with D9). Where the index's members are already arrays (inside the engine, after
the reader; `w_one_hot_step`), the exact type is `typ.Union[typ.Sequence[NDArray], NDArray]`. Every block of the
public functions below is generated from the tree's signature with only the index lines changed (`k3/partA_sigs.py`);
every line within 120 columns.

#### `backend/entries.py:35` `t3_entries`
```text
def t3_entries(
        x:                 typ.Tuple,                    # the point: X, (tucker_cores, tt_cores), elm_shapes
                                                         #   C+(nDi,Ni), C+(ri,nDi,r(i+1))
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
) -> NDArray:                               # z: ℝ, shape=W+C
```
#### `backend/entries.py:63` `t3_entries_ambient_transpose` (the comment column moved 1 to the right for the whole signature)
```text
def t3_entries_ambient_transpose(
        index:              typ.Sequence[typ.Union[  # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W
                                NDArray,             #   exactly (not broadcast); a member is an array, an integer or a
                                numbers.Integral,    #   (nested) list of integers
                                typ.Sequence]],
        shape:              typ.Sequence[int],       # ambient dims (N0,...,N(d-1)) -- to size the one-hots
        c:                  NDArray,                 # ℝ, shape=W+C
        sum_over_samples:   bool = False,            # True: W becomes the CP rank (scatter-adds collisions)
) -> typ.Sequence[NDArray]:  # canonical (CP) factors: E*, len=d, ith elm_shape=stack_shape+(R, Ni)
```
#### `backend/entries.py:88` `tv_entries`
```text
def tv_entries(
        frame:             typ.Tuple,                    # the base point: (D, U, L, R)
        variations:        typ.Tuple,                    # X, (V, H), elm_shapes K+C+(nUi,Ni), K+C+(rLi,nDi,rR(i+1))
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
) -> NDArray:                               # Jp: ℝ, shape=W+K+C
```
#### `backend/entries.py:115` `tv_entries_transpose`
```text
def tv_entries_transpose(
        frame:             typ.Tuple,                    # the base point: (D, U, L, R)
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
        c:                 NDArray,                      # ℝ, shape=W+[K]+C
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],                         # V blocks: X*, len=d, elm_shape=[W]+[K]+C+(nUi,Ni)
        typ.Tuple[NDArray, ...],                         # H blocks: X*, len=d, elm_shape=[W]+[K]+C+(rLi,nDi,rR(i+1))
]:
```
#### `backend/entries.py:157` `t3_entries_corewise_tangent`
```text
def t3_entries_corewise_tangent(
        x:                 typ.Tuple,                    # the point: X, (B, G), whose cores the directions vary
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
        core_directions:   typ.Tuple,                    # X, (B_dot, G_dot), the shapes of B, G with K+C
) -> NDArray:                               # J x_dot: ℝ, shape=W+K+C
```
#### `backend/entries.py:196` `t3_entries_corewise_transpose`
```text
def t3_entries_corewise_transpose(
        x:                 typ.Tuple,                    # the point: X, (tucker_cores, tt_cores)
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
        c:                 NDArray,                      # ℝ, shape=W+[K]+C
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],                         # Tucker-core blocks: X*, len=d, elm_shape=[W]+[K]+C+(nDi,Ni)
        typ.Tuple[NDArray, ...],                         # TT-core blocks:     X*, len=d,
                                                         #   elm_shape=[W]+[K]+C+(ri,nDi,r(i+1))
]:
```
#### `backend/entries.py:238` `t3_entries_corewise_hessian`
```text
def t3_entries_corewise_hessian(
        x:                 typ.Tuple,                    # the point: X, (B, G), whose cores the directions vary
        index:             typ.Sequence[typ.Union[       # index^d: the grid points, len=d, elm_shape=W, an integer
                               NDArray,                  #   dtype (not bool), one W exactly (not broadcast); a member
                               numbers.Integral,         #   is an array, an integer or a (nested) list of integers
                               typ.Sequence]],
        c:                 NDArray,                      # ℝ, shape=W+C
        core_directions:   typ.Tuple,                    # X, (B_dot, G_dot), the shapes of B, G with K+C
        sum_over_samples:  bool = True,                  # False: W joins the stack, W+K+C
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],                         # Tucker block: X*, len=d, elm_shape=[W]+K+C+(nDi,Ni)
        typ.Tuple[NDArray, ...],                         # TT block:     X*, len=d, elm_shape=[W]+K+C+(ri,nDi,r(i+1))
]:
```
#### `backend/entries.py:287` `dense_entries` (the comment column moved 1 to the right for the whole signature)
```text
def dense_entries(
        T:      NDArray,                 # E, shape=C+(N0,...,N(d-1))
        index:  typ.Sequence[typ.Union[  # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W exactly (not
                    NDArray,             #   broadcast); a member is an array, an integer or a (nested) list of integers
                    numbers.Integral,
                    typ.Sequence]],
) -> NDArray:                            # z: ℝ, shape=W+C
```
#### `backend/jets.py:1596` `index_to_one_hot` (the comment column moved 1 to the right for the whole signature)
```text
def index_to_one_hot(
        index:  typ.Sequence[typ.Union[  # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W exactly (not
                    NDArray,             #   broadcast); a member is an array, an integer or a (nested) list of integers
                    numbers.Integral,
                    typ.Sequence]],
        shape:  typ.Sequence[int],       # the mode sizes N_i, len=d
) -> typ.Tuple[NDArray, ...]:            # e_index: V_i, len=d, elm_shape=W+(Ni,), in the default float dtype
```
#### `backend/packing.py:390` `pack_index`
```text
def pack_index(
        index:  typ.Sequence[typ.Union[            # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W
                    NDArray,                       #   exactly (not broadcast); a member is an array, an integer or a
                    numbers.Integral,              #   (nested) list of integers
                    typ.Sequence]],
) -> NDArray:                                      # index^d: shape=(d,)+W, int
```
#### `backend/packing.py:535` `check_index`
```text
def check_index(
        index:  typ.Sequence[typ.Union[       # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W exactly
                    NDArray,                  #   (not broadcast); a member is an array, an integer or a (nested) list
                    numbers.Integral,         #   of integers
                    typ.Sequence]],
        shape:  typ.Sequence[int],            # the mode sizes (N_0, ..., N_(d-1))
) -> None:
```
#### `backend/packing.py:713` `check_entries_data`
```text
def check_entries_data(
        y:            typ.Union[NDArray, numbers.Number],   # Y*: shape=W+C or a number; each C axis C's size or 1

        index:        typ.Sequence[typ.Union[     # index^d, good: len=d, elm_shape=W, an integer dtype (not bool), one
                          NDArray,                #   W exactly (not broadcast); a member is an array, an integer or a
                          numbers.Integral,       #   (nested) list of integers
                          typ.Sequence]],
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
```
#### `backend/packing.py:792` `check_entries_full_weight`
```text
def check_entries_full_weight(
        full_weight:  typ.Union[NDArray, numbers.Number],   # shape=W+C or a number; each W and C axis its size or 1

        index:        typ.Sequence[typ.Union[     # index^d, good: len=d, elm_shape=W, an integer dtype (not bool), one
                          NDArray,                #   W exactly (not broadcast); a member is an array, an integer or a
                          numbers.Integral,       #   (nested) list of integers
                          typ.Sequence]],
        stack_shape:  typ.Tuple[int, ...] = (),   # C, the model's stack of base points; () unstacked
) -> None:
```
#### `tucker_tensor_train.py:3458` `entries`
```text
    def entries(
            self,
            index:  typ.Sequence[typ.Union[     # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W
                        NDArray,                #   exactly (not broadcast); a member is an array, an integer or a
                        numbers.Integral,       #   (nested) list of integers
                        typ.Sequence]],
    ) -> NDArray:                               # z: ℝ, shape=W+C
```
#### `tucker_tensor_train.py:3933` `entries_ambient_transpose`
```text
    def entries_ambient_transpose(
            index:             typ.Sequence[typ.Union[     # index^d: len=d, elm_shape=W, an integer dtype (not bool),
                                   NDArray,                #   one W exactly (not broadcast); a member is an array, an
                                   numbers.Integral,       #   integer or a (nested) list of integers
                                   typ.Sequence]],
            shape:             Sequence[int],              # the mode sizes (N0, ..., N(d-1))
            c:                 NDArray,                    # ℝ, shape=W+C
            sum_over_samples:  bool = False,               # True: W becomes the CP rank (collisions scatter-add)
    ) -> Sequence[NDArray]:                                # CP factors: E*, len=d, elm_shape=stack+(R,Ni)
```
#### `tucker_tensor_train.py:4041` `entries_corewise_transpose`
```text
    def entries_corewise_transpose(
            self,
            index:             typ.Sequence[typ.Union[     # index^d: len=d, elm_shape=W, an integer dtype (not bool),
                                   NDArray,                #   one W exactly (not broadcast); a member is an array, an
                                   numbers.Integral,       #   integer or a (nested) list of integers
                                   typ.Sequence]],
            c:                 NDArray,                    # ℝ, shape=W+[K]+C
            sum_over_samples:  bool = True,                # False: W joins the stack
    ) -> Tuple[
            Tuple[NDArray, ...],                  # Tucker-core blocks: X*, len=d, elm_shape=[W]+[K]+C+(ni,Ni)
            Tuple[NDArray, ...],                  # TT-core blocks:     X*, len=d, elm_shape=[W]+[K]+C+(ri,ni,r(i+1))
    ]:
```
#### `tucker_tensor_train.py:4122` `entries_corewise_tangent`
```text
    def entries_corewise_tangent(
            self,
            index:             typ.Sequence[typ.Union[     # index^d: len=d, elm_shape=W, an integer dtype (not bool),
                                   NDArray,                #   one W exactly (not broadcast); a member is an array, an
                                   numbers.Integral,       #   integer or a (nested) list of integers
                                   typ.Sequence]],
            core_directions:   Tuple,                      # X, (tucker_dirs, tt_dirs): the cores' shapes with K
    ) -> NDArray:                                          # J x_dot: ℝ, shape=W+K+C
```
#### `tucker_tensor_train.py:4197` `entries_corewise_hessian`
```text
    def entries_corewise_hessian(
            self,
            index:             typ.Sequence[typ.Union[     # index^d: len=d, elm_shape=W, an integer dtype (not bool),
                                   NDArray,                #   one W exactly (not broadcast); a member is an array, an
                                   numbers.Integral,       #   integer or a (nested) list of integers
                                   typ.Sequence]],
            c:                 NDArray,                    # ℝ, shape=W+C
            core_directions:   Tuple,                      # X, (tucker_dirs, tt_dirs): the cores' shapes with K
            sum_over_samples:  bool = True,                # False: W joins the blocks' stack
    ) -> Tuple[
            Tuple[NDArray, ...],                           # Tucker blocks: X*, len=d, elm_shape=[W]+K+C+(ni,Ni)
            Tuple[NDArray, ...],                           # TT blocks:     X*, len=d, elm_shape=[W]+K+C+(ri,ni,r(i+1))
    ]:
```
#### `manifold.py:876` `entries`
```text
    def entries(
            self,
            index:  typ.Sequence[typ.Union[     # index^d: len=d, elm_shape=W, an integer dtype (not bool), one W
                        NDArray,                #   exactly (not broadcast); a member is an array, an integer or a
                        numbers.Integral,       #   (nested) list of integers
                        typ.Sequence]],
    ) -> NDArray:                               # Jp: ℝ, shape=W+K+C
```
#### `manifold.py:957` `entries_transpose`
```text
    def entries_transpose(
            frame:             bvf.T3Frame,
            index:             typ.Sequence[typ.Union[     # index^d: len=d, elm_shape=W, an integer dtype (not bool),
                                   NDArray,                #   one W exactly (not broadcast); a member is an array, an
                                   numbers.Integral,       #   integer or a (nested) list of integers
                                   typ.Sequence]],
            c:                 NDArray,                    # ℝ, shape=W+[K]+C
            sum_over_samples:  bool = True,                # False: keep the sample stack W (W+K tangents)
    ) -> 'T3Tangent':                                      # X*, in a T3Tangent at frame (before the projection);
                                                           #   tangent stack [W]+[K], frame stack C
```

#### `backend/sampling_variables.py:1778` `sampling_variables`: `sample` (the other arguments unchanged)
```text
        sample:            typ.Union[                        # ww: P_in_i⊗V_i, the input jets, len=d,
                               typ.Sequence[typ.Union[       #   elm_shape=F_in_i+W+(Ni,); entries: index^d, len=d,
                                   NDArray,                  #   elm_shape=W, an integer dtype (not bool), one W
                                   numbers.Integral,         #   exactly, a member an array, an integer or a
                                   typ.Sequence]],           #   (nested) list; on the uniform layout packed,
                               NDArray,                      #   (d,)+F_in+W+(N,) or (d,)+W
                           ],
```
#### `backend/sampling_variables.py:1061` `_read_setting`: `sample` (a group of its own; the members are arrays here)
```text
        stores:           typ.Dict[str, typ.Sequence[NDArray]],   # D, U, L, R; or on a corewise point D, L only

        sample:           typ.Union[typ.Sequence[NDArray], NDArray],   # the input jets; or the entries kind's index,
                                                                       #   its members arrays: ragged len=d,
                                                                       #   elm_shape=W; uniform (d,)+W

        order:            typ.Tuple[int, ...],
```
#### `backend/sampling_variables.py:1100` `_check_stacks`: `sample` (a group of its own)
```text
        stores:   typ.Dict[str, typ.Sequence[NDArray]],     # D, U, L, R; or on a corewise point D, L

        sample:   typ.Union[typ.Sequence[NDArray], NDArray],   # the input jets; or the entries kind's index, its
                                                               #   members arrays: ragged len=d, uniform (d,)+W

        Vc:       typ.Optional[typ.Sequence[NDArray]],
```
#### `backend/sampling_steps.py:847` `w_one_hot_step`: `index` (a group of its own)
```text
        index:  typ.Union[typ.Sequence[NDArray], NDArray],   # index^d, int: ragged len=d, elm_shape=W; uniform (d,)+W

        D:      typ.Sequence[NDArray],      # the Tucker cores, read for the mode sizes N_i and the dtype
```
#### `backend/packing.py:358` `_index_member` and `:373` `_require_index_members`
```text
def _index_member(
        member:  typ.Union[NDArray, numbers.Integral, typ.Sequence],  # one mode's member of an index: an array, an
                                                                      #   integer or a (nested) list of integers
        where:   str,                                                 # 'pack_index: index[1]', for the message
) -> NDArray:                                                         # the member as one array: itself if an array,
                                                                      #   else read by the array module of its leaves


def _require_index_members(
        index:  typ.Sequence[typ.Union[       # index^d: len=d, the members as given (an array, an integer or a
                    NDArray,                  #   (nested) list of integers)
                    numbers.Integral,
                    typ.Sequence]],
        name:   str,                          # the caller's prefix for the messages, 'sampling_variables: '
) -> typ.Tuple[NDArray, ...]:                 # the members as arrays: len=d, elm_shape=W, an integer dtype (not bool)
```
#### `backend/fitting.py:120` the batch's fields (`__init__` takes the same three types, written out on one line each, with no comment, as today)
```text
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
```

## 4. The batch (`backend/fitting.py`)

The class docstring's `sample` bullet, before (`:82-84`):

```text
    - ``sample``: the input jets ``ww`` (probe, apply: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, or packed
      ``(d,)+F_in+W+(N,)`` on the uniform layout, :py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`), or the
      integer ``index`` ``(d,)+W`` (entries).
```

after:

```text
    - ``sample``: the input jets ``ww`` (probe, apply: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, or packed
      ``(d,)+F_in+W+(N,)`` on the uniform layout, :py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`), or the
      integer ``index`` (entries: ``len=d``, ``elm_shape=W``, numpy's multi-index; packed ``(d,)+W``).
```

The `y` bullet: "(a tuple or a list of ``d`` arrays, or one array whose first axis is the mode; packed
``(d,)+F+W+C+(N,)`` on the uniform layout)" becomes "(a tuple or a list of ``d`` arrays; packed ``(d,)+F+W+C+(N,)``
on the uniform layout)".

`check`'s docstring, before (`:197-205`): "... on its ragged form (check before packing): the sample against the jet
shape and ``shape`` (:py:func:`~t3toolbox.backend.jets.check_sample`), ``y`` against the sample and the model's stack,
``z``'s shape exactly but that each ``C`` axis may be 1 (``check_data``); the full weight ..." After:

```text
        '''Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape``, on its
        ragged form (check before packing), with the checkers of :py:mod:`~t3toolbox.backend.packing` for its kind:
        the sample (:py:func:`~t3toolbox.backend.packing.check_vectors`, or for entries
        :py:func:`~t3toolbox.backend.packing.check_index`), ``y`` (``check_<kind>_data``: ``z``'s shape exactly but
        that each ``C`` axis may be 1) and the full weight (``check_<kind>_full_weight``: ``z``'s shape but that each
        ``W`` and each ``C`` axis may be 1, the ``d`` arrays of a probe full weight with one pattern of them); the block
        weight exactly the block shape, ``(d,) + F``, ``F`` or ``()``. A wrong container (a packed member: check before
        packing) is a ``TypeError``, anything else a ``ValueError`` naming what is wrong. The ranks are exact, so
        neither ``y`` nor a weight carries the stack of directions ``K``, and data of a stacked model checked without
        its ``stack_shape`` fail by rank. A checker: the oracle's ``query`` does not call it; the frontend does,
        where a batch enters.
```

(The doctest of `check` is unchanged: its two refusals are `ValueError`s by shape.)

`take`'s docstring gains one sentence after "Traceable, ``b`` static.": "A ragged entries index is drawn member by
member and returned as a tuple."

## 5. Part A's texts, in full (revision 2; replaces revision 1's list)

Each item: where, what it says now (quoted, or its lines when the whole span is replaced), what it says after. A
doctest output below was pasted from the run named in the header. Lines wrap at 120 columns, checked in the build.
Code changes that carry no text (a call moved, a line of logic) are the note's (§3), not repeated here.

### 5.1 `backend/sampling_variables.py`

**(a) The module docstring, the entries kind (`:194-196`).** Before: "**The entries kind** is the apply kind at the unit
vectors ``e_index``, with no jets (``order = ()`` only). Its sample is the integer ``index``, ``(d,) + W``, which is
neither counted for the dtype nor cast. Its rows are derived from the apply kind's by one declared table of steps:".
After:

```text
**The entries kind** is the apply kind at the unit vectors ``e_index``, with no jets (``order = ()`` only). Its sample
is the integer ``index``, numpy's multi-index: on the ragged layout ``d`` integer arrays of one shape ``W`` (a member
may be a Python integer or a list, read once, on entry), on the uniform layout one array ``(d,) + W`` (a sequence given
there is read as one array). It
is neither counted for the dtype nor cast. Its rows are derived from the apply kind's by one declared table of steps:
```

**(b) The module docstring, the stacks (`:294`), and a paragraph added after "The stacks." (after `:299`).** In
`:294`, "``W`` is read once off ``w[0]`` (after its jet axes; for entries off ``index``)" becomes "``W`` is read once
off ``w[0]`` (after its jet axes; for entries off ``index[0]``, or the axes of a packed ``index`` after its first)".
The paragraph added:

```text
**The ragged layout takes sequences only.** On a ragged frame every per-mode argument is a tuple or a list of ``d``
arrays: the sample (the input jets, or the index), a probe ``y`` and full weight, and a held per-mode variable. One
array there is refused with a ``TypeError`` naming the fix: for vectors
:py:func:`~t3toolbox.backend.packing.unpack_vectors`, since a packed array has lost the mode sizes; for an index
``tuple(index)``, since one array is not numpy's multi-index and its first axis is not read as the mode by guess. An
index's count is checked first (a ``ValueError``, the empty index included), then its members by the one reader of
an index (``packing._require_index_members``, which returns them as arrays: nothing converts a member before it or
again after it): each of an integer dtype that is not bool, all of one shape ``W`` exactly (members of two shapes
would broadcast silently in the gathers), a ``ValueError`` otherwise. The members stay a tuple through the run: the
site rows read ``index[i]``, and nothing stacks them. On the uniform layout the index is read as one array (a
sequence first by ``np.asarray``), its dtype (an integer, not bool) and its values against the real mode sizes.
```

**(c) `_read_setting`'s signature (`:1064`).** `sample: typ.Any, # the input jets; or the entries kind's index, (d,)+W`
becomes

```text
        sample:           typ.Union[typ.Sequence[NDArray], NDArray],   # the input jets; or the entries kind's index:
                                                                       #   ragged len=d, elm_shape=W; uniform (d,)+W
```

(written out in §3). The code reads `W` off `sample[0]` for a ragged index (`np.shape(sample[0])`), off
`np.shape(sample)[1:]` for a packed one; the comment at `:1077`, `# the grid points, (d,) + W: no jets`, becomes
`# the grid points, len=d (ragged) or (d,)+W (uniform): no jets` (M8).

**(c') `_uniform_index`** (`:1557-1564`, S4, ruled; the docstring made exact in revision 4, decision 106: a sequence mixing bools and integers is read as integers and passes): the dtype read first (`index.dtype` of an array, of
`np.asarray(index)` otherwise), R1u's `ValueError` for a dtype not integer or bool. The docstring after:

```text
    """The entries kind's index on a padded ``D``: one array whose dtype is integer and not bool, else a
    ``ValueError`` (a bool array would be read as 0 and 1; only the dtype is read, so this holds under ``jax.jit``).
    A sequence is read as one array first, so a sequence mixing bools with integers reads as integers and its bools
    as 0 and 1. As on the ragged layout, a numpy index outside ``[-N_i, N_i)`` raises an ``IndexError`` (on the
    padded layout it would read a masked column, a silent zero), and a negative one counts from ``N_i``, not from the
    padded ``N``. A jax index (maybe traced) cannot be checked for its range: one out of range reads a zero column."""
```

**(d) `_check_stacks` (`:1103`, `:1116-1119`).** The signature: §3 (its type was `typ.Any`). In the docstring,
"``y`` and the two weights are checked by ``_check_y``, ``_check_full_weight`` and ``_check_block_weight`` (where they
allow a size of 1, it is meant), the jet sizes by the checkers of :py:mod:`t3toolbox.backend.jets`. Its cost is ..."
becomes:

```text
    ``y`` and the two weights are checked by ``_check_y``, ``_check_full_weight`` and ``_check_block_weight`` (where
    they allow a size of 1, it is meant), the members of a ragged index on entry (``packing._require_index_members``);
    the jet sizes of a sample are not checked beyond their count (the checkers of :py:mod:`~t3toolbox.backend.packing`
    read them, on the ragged form). Its cost is about ``5d`` comparisons ...
```

(the rest of the sentence unchanged; the lines re-filled from "operand." to "Its cost").

**(e) `_data_space_arrays` (`:1181`, `:1184-1187`).** The comment `# of the type of z: probe len=d (or a mode-leading
array); else one array` becomes `# of the type of z: probe len=d (ragged) or (d,)+... (uniform); else one array`
(annotation unchanged: `typ.Any` stays, its form read by the layout; K5 rewrites it). The docstring:

```text
    '''The arrays of a data-space object (``y``, the full weight) and the shape each must have: for probe exactly
    ``d`` arrays, a tuple or a list on the ragged layout (one array there is refused before this, a ``TypeError``) and
    one array whose first axis is the mode on the uniform one, each ``F + W + C`` and the mode edge (``N_i`` ragged,
    ``N`` packed); for apply one array ``F + W + C``, for entries ``W + C``; a tuple or a list for apply or entries is
    a ``TypeError``. Structural, static.'''
```

**(f) `_check_form` (`:1344-1346`; revision 5, decision 107: the words of E5 by what the tuple runs over; the code in `k3/steps/step4.py`, with `_PER`, `_per` and `_check_held`'s docstring).** After:

```text
    '''``value`` has the form of ``expected``: one array of the shape ``expected`` (a tuple of ints), or a
    sequence of the length of ``expected`` (a tuple of such), entry by entry. A held indexed variable on a ragged
    frame (``expected`` a tuple) given as one array is a ``TypeError`` stating its count and what its tuple runs over
    (``per``: ``'mode'``, ``'site'``, ``'bond'``, or ``'blocks'`` for the pair of ``g``, ``JtJp`` and ``Kp``); only a
    per-mode variable, of the type of ``z``, is pointed to :py:func:`~t3toolbox.backend.packing.unpack_vectors`, the
    one form that function gives. A wrong length or shape is a ``ValueError``.'''
```

**(g) `_require_layout` (new, after `frame_form`; private).**

```text
def _require_layout(
        frame:     typ.Tuple,               # a frame or a point, as the function was given it
        layout:    str,                     # 'ragged' | 'uniform': the layer of the function
        function:  str,                     # the function, 't3_probe', for the message
        twin:      str,                     # its twin of the other layer, 'ut3_sampling.ut3_probe'
) -> None:
    '''The layer of a sampling function, fixed: ``frame_form(frame)[0]`` must be ``layout``, else a ``TypeError``
    naming the twin. The engine serves both layers and reads the layer off the frame; each typed function on top of it
    is one layer's, and calls this first, with its twin's name written out.'''
```

Its message (row L1): `"%s is the ragged layer's function: its point or frame is tuples of cores (a TuckerTensorTrain's
.data, a T3Frame's); got a uniform one (supercores); for a uniform object call %s" % (function, twin)`; for
`layout == 'uniform'` (K5's) the mirror words.

**(h) `sampling_variables`.** The signature line of `sample`: as §3. The paragraph `:1807-1817` after:

```text
    The engine checks what it needs in order to run, and nothing more: an unknown kind or name raises; a jet shape
    that is not a tuple of nonnegative integers raises; an entries call with jets raises; a wanted variable whose
    argument is missing raises (``r`` without ``y`` or a held ``r``), and so does a held variable of the wrong
    shape. On a ragged frame every per-mode argument is a tuple or a list (one array: a ``TypeError`` naming
    ``tuple(index)`` or :py:func:`~t3toolbox.backend.packing.unpack_vectors`), and an index has exactly ``d``
    members of an integer dtype (not bool) and one shape ``W`` (a ``ValueError``). The stacks are checked: every
    core, ``Vc`` and every input has exactly the ``C`` of ``D[0]`` and the ``W`` of ``w[0]``, and every direction the
    ``K + C`` of the first (a size-1 axis would broadcast silently); on a ragged frame every input's mode size is
    ``D[i]``'s; ``y`` has ``z``'s shape but for ``C`` axes of 1, the full weight ``z``'s shape but for ``W`` and ``C``
    axes of 1, the ``d`` arrays of a probe ``y`` or full weight agree in everything but the edge, and the block
    weight has the block shape exactly, or a ``ValueError`` (a block weight given as a tuple or a list: a
    ``TypeError``). It does not check the jet sizes of the sample beyond their count, nor the widths of a packed
    sample (the checkers of :py:mod:`~t3toolbox.backend.packing` do, on the ragged form), nor anything numerical:
    four inconsistent stores give a wrong answer, with no error.
```

The `sample` parameter (`:1837-1841`) after:

```text
    sample: sequence of NDArray, or NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, with ``len(order)`` leading jet axes. For
        ``'entries'``, the grid points ``index``, numpy's multi-index: ``d`` integer arrays of one shape ``W`` (a
        member may be a Python integer or a list), never cast and not counted for the dtype. On the ragged layout a
        tuple or a list, never one array. On the uniform layout the input jets may come packed,
        ``(d,)+F_in+W+(N,)``, or ragged (the engine packs them), and the index packed, ``(d,)+W``, or ragged (read
        as one array here).
```

The `y` parameter (`:1848-1853`): "probe ``len=d`` (a tuple, a list, or one array whose first axis is the mode),"
becomes "probe ``len=d`` (a tuple or a list on the ragged layout),"; its last sentence unchanged ("On the uniform
layout probe data may come ragged (packed here) or packed, ``(d,)+F+W+C+(N,)``."). `full_weight` (`:1862-1863`): "For
probe the forms of ``y`` (on the uniform layout ragged, packed here, or packed ``(d,)+F+W+C+(N,)``)" is kept; it is
true. The `Raises` (`:1892-1897`) after:

```text
    Raises
    ------
    ValueError
        For what the engine cannot run, as listed above.
    TypeError
        If ``order`` is not a tuple of integers, ``held`` is not a ``HeldVariables``, a block weight is a tuple or a
        list, an apply or entries ``y`` or full weight is a tuple or a list, or, on a ragged frame, a per-mode
        argument is one array.
```

The example (`:1954-1961`) after (run, passed; the setup lines are the docstring's earlier ones):

```text
    The entries kind, at integer grid points ``index`` (numpy's multi-index: ``d`` members of one shape ``W``, no
    jets): ``apply`` at the unit vectors.

    >>> from t3toolbox.backend.jets import index_to_one_hot
    >>> index = ([0, 3, 3], [1, 1, 4], [5, 0, 2])                         # d members, each of shape W = (3,)
    >>> z, xi = sv.sampling_variables('entries', frame, index, ('z', 'xi'))
    >>> print(z.shape, [x.shape for x in xi])                             # the leaves are columns of D
    (3,) [(3, 2), (3, 3), (3, 2)]
    >>> (z1,) = sv.sampling_variables('apply', frame, index_to_one_hot(index, N), ('z',))
    >>> print(bool(np.allclose(z, z1)))
    True
    >>> sv.sampling_variables('entries', frame, np.array(index), ('z',))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: sampling_variables: on a ragged frame the entries index is a tuple or a list of d integer arrays, ...
```

### 5.2 `backend/sampling_steps.py`: `w_one_hot_step` (`:847-863`)

```text
def w_one_hot_step(
        index:  typ.Union[typ.Sequence[NDArray], NDArray],   # index^d, int: ragged len=d, elm_shape=W; uniform (d,)+W

        D:      typ.Sequence[NDArray],      # the Tucker cores, read for the mode sizes N_i and the dtype
        *,
        lens:   contractions.GroupLengths,
        order:  typ.Tuple[int, ...],        # ()
        form:   str,
        kind:   str,
) -> typ.Tuple[NDArray, ...]:               # w = e_index. len=d, elm_shape=W+(Ni,), in D's dtype
    '''The entries kind's input vectors, by their definition: the one-hot vectors ``e_index[i]``
    (:py:func:`~t3toolbox.backend.jets.index_to_one_hot`, so its index semantics: a numpy index outside ``[-N_i, N_i)``
    raises an ``IndexError``, as the gather does), in the dtype of ``D`` (the result dtype, ``D`` being cast). The
    index as the engine holds it: the tuple of ``d`` members on the ragged layout, one array on the uniform one (its
    members read off it, :py:func:`~t3toolbox.backend.packing.unpack_index`). Made only when ``'w'`` is wanted:
    nothing else reads it.'''
```

(`D`'s annotation is K5's. The leaves `xi_gather_step` and `V_scatter_step` read `index_W`, one member, and are
unchanged.)

### 5.3 `backend/jets.py`

**(a) The module docstring's first lines (`:5-6`).** "Jets of the sampling outputs: the dual jet, derivative data,
the input jets, and the checkers of a sample and its data." becomes "Jets of the sampling outputs: the dual jet,
derivative data and the input jets." (one line).

**(b) "Five groups of functions:" (`:37`) becomes "Four groups of functions:", and the Checkers bullet (`:57-61`) is
replaced by a paragraph after the list:**

```text
The checkers of a sample and its data are :py:mod:`~t3toolbox.backend.packing`'s (``check_vectors``,
``check_index``, ``check_<kind>_data``, ``check_<kind>_full_weight``), which take the ragged form; a batch is checked
by its :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`.
```

**(c) `__all__` (`:207-209`).** The comment `# The checkers of a sample and its data` and `'check_sample'`,
`'check_data'` deleted. **(d)** The section header (`:1679-1681`, "The checkers of a sample, its data and its weight")
and the four functions under it deleted (to the end of the file).

**(e) `index_to_one_hot`.** Signature, `Parameters`, `Raises` and the examples: §2 (unchanged; rerun, passed). Its
third paragraph (`:1607`), "The vectors are numpy for a numpy index and jax for a jax index (a traced one
included), ..." becomes "The vectors are numpy when every member is numpy (or a Python integer or list), and jax when
a member is or holds a jax array (a traced one, or a list of traced scalars, included), ..." (the rest unchanged). A
sentence added at the end of the first paragraph: "The index is a tuple or a list of ``d`` members (a tuple of them is
numpy's multi-index): one array of shape ``(d,) + W`` is refused, ``tuple(index)`` makes it one."

### 5.4 `backend/packing.py`

**(a) D12, the checkers are called by one backend function.** `:60-61` "The checkers are checkers, not guarantees: no
backend function calls them." becomes "The checkers are checkers, not guarantees: no backend function calls them but
:py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker." The same clause in the six checkers
that carry the sentence (counted: `check_vectors` `:511-512`, `check_index` `:546-547`, `check_probe_data` `:662`,
`check_apply_data` `:698`, `check_entries_data` `:729-730`, `check_probe_full_weight` `:755`; the apply and entries
full-weight checkers say "Raises as ... does" and carry none): "A checker, not a guarantee: no backend function calls
it." becomes "A checker, not a guarantee: no backend function calls it but
:py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker." Each paragraph re-filled from the
changed line to its end, no further.

**(b) `check_vectors`' Raises sentence (S1, `:506-507`).** "Raises a ``TypeError`` for anything but a tuple or a list
(a packed array: check before packing, its widths are lost), ..." becomes "Raises a ``TypeError`` for anything but a
tuple or a list, read before ``shape`` (a packed array: check before packing, its widths are lost; the message names
:py:func:`unpack_vectors`), ...". The message: row C1.

**(c) `_index_member` (`:358-370`) and `_require_index_members` (`:373-387`): the reader runs first and returns the
members as arrays (S2).** `_index_member` returns the member as one array (itself if an array; else read by the
array module of its leaves, numpy or, for traced leaves, jax: B3), where it returned its shape and dtype;
`_require_index_members` returns the tuple of those arrays, where it returned `W` (its callers read
`np.shape(members[0])`). So every path checks the container and the count, calls the reader, and uses what it returns:
no member is converted before the reader (which made R3 unreachable on four paths: numpy's own message came first)
or a second time after it. The callers: `check_index` (ignores the return), `_check_data` (`W` off `members[0]`),
`pack_index` (stacks the returned members), the engine, `index_to_one_hot`, `dense_entries`, the ambient transpose,
the batch's `_W` and `take` (it gathers the returned members: `take` needs no array module of its own). The
signatures: §3. The docstrings after:

```text
    '''One member of a ragged index as one array: the member itself if it is an array (numpy or jax, a tracer
    included); otherwise an integer or a (nested) list read by the array module of its leaves (jax when a leaf is a
    jax array, a list of traced scalars under ``jax.jit`` included; numpy otherwise). A ``ValueError`` naming
    ``where`` if it cannot be read as one array.'''
```

```text
    '''The one reader of the members of a ragged index, for every function that takes one: at least one member,
    each of an integer dtype that is not bool (a ``True`` would be read by numpy as a mask), all of one shape ``W``
    exactly (numpy's fancy indexing would broadcast members of two shapes); a ``ValueError`` otherwise. A member's
    dtype is numpy's reading of it: a list mixing bools and integers, ``[True, 0]``, reads as integers, its bools as 1
    and 0, as numpy's own indexing reads it. Returns the members as arrays (:py:func:`_index_member`), so that a caller
    converts nothing before or after it. Reads shapes and dtypes only, so it runs under ``jax.jit``. The caller has
    checked the container and, where it knows ``d``, the count.'''
```

**(d) `_check_against_z`'s docstring (`:828-847`).** The paragraph on `expected` after:

```text
    ``expected`` says how ``value`` is read: one shape, ``value`` one array read whole (apply; entries; a probe object
    packed for a uniform frame, against ``(d,) + F + W + C + (N,)``); ``d`` shapes, a probe object read mode by mode, a
    tuple or a list of exactly ``d`` arrays, each mode against its own edge. The caller reads the shapes: off a ragged
    sample (this module's checkers) or off the frame (the oracle). A wrong container is a ``TypeError`` (one array where
    the ``d`` arrays are read mode by mode, naming :py:func:`unpack_vectors`; a tuple or a list where one array is read
    whole), anything else a ``ValueError`` naming the mode and the shapes. The engine states the same rule for itself,
    in its own words, in ``sampling_variables._check_y`` and ``_check_full_weight``.'''
```

and in its first paragraph "for the old checkers of :py:mod:`~t3toolbox.backend.jets` and the batch's ``check`` that
use it," becomes "for the batch's ``check``, which calls them,". The `value` comment `# y or the full weight: probe
len=d, or one array; else one array` becomes `# y or the full weight: probe len=d (read mode by mode) or packed (read
whole); else one array`.

**(e) `pack_index` (P3, for a ruling).** "A new array, numpy, or jax if any member is a jax array." becomes "A new
array, numpy, or jax if any member is or holds a jax array (a list of traced scalars under ``jax.jit`` included)."
The code stacks the members the reader returns, with the array module of those (`tree_contains_jax(members)`). Its
signature: §3.

### 5.5 `backend/entries.py`

**(a) The module docstring**, a paragraph added after the first:

```text
**The index** is numpy's multi-index: a tuple or a list of ``d`` integer arrays of one shape ``W`` (``index[i]`` the
coordinates in mode ``i``; a member may be a Python integer or a list); a tuple of integer arrays is the object
``np.nonzero`` returns and ``dense[index]`` reads, so ``t3_entries(x, idx)`` and ``dense_entries(T, idx)`` take one
object. One array of shape
``(d,) + W`` is refused (a ``TypeError``: ``tuple(index)`` makes it one); so are a count other than ``d``, a member that
is not of an integer dtype (a bool included) and members of two shapes (a ``ValueError``). Every function here that
takes a point or a frame is the ragged layer's: given a uniform one it raises a ``TypeError`` naming its twin in
:py:mod:`~t3toolbox.backend.ut3_sampling` or :py:mod:`~t3toolbox.backend.utv_sampling` (each names it in its
``See Also``).
```

**(b) The signature comments**: §3. **(c) The six doctests** (`:54`, `:106`, `:144`, `:183`, `:226`, `:270`): the line
`>>> index = np.array([[0, 3, 1], [4, 0, 2], [5, 1, 0]])                     # (d,) + W, W = (3,)` becomes

```text
    >>> index = ([0, 3, 1], [4, 0, 2], [5, 1, 0])                              # d = 3 members, each of shape W = (3,)
```

outputs unchanged (rerun, passed: `k3/partA_doctests_draft.txt` blocks 1 and 2). `t3_entries`' doctest gains a
gotcha block (run, passed):

```text
    One array of shape ``(d,) + W`` is not an index; ``tuple`` makes it one:

    >>> rows = np.array(index)                                                 # (d,) + W
    >>> entries.t3_entries(x, rows)                                            # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: sampling_variables: on a ragged frame the entries index is a tuple or a list of d integer arrays, ...
    >>> print(np.array_equal(entries.t3_entries(x, tuple(rows)), z))
    True
```

**(d) `t3_entries_ambient_transpose`** (`:69-77`): after "Returns CP factors (see the apply version)." the docstring
gains (run, passed):

```text
    The index is read as every function here reads it (the module docstring); its count is ``len(shape)``.

    Raises
    ------
    TypeError
        If ``index`` is not a tuple or a list (one array of shape ``(d,) + W``: pass ``tuple(index)``).
    ValueError
        If ``index`` has not ``len(shape)`` members, a member is not of an integer dtype (a bool included), or the
        members' shapes differ.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.entries as entries
    >>> index = ([3, 0], [5, 1], [7, 2])                                       # two grid points, W = (2,)
    >>> shape, c = (10, 11, 12), np.array([2.0, -1.0])                     # c: one number per sample
    >>> factors = entries.t3_entries_ambient_transpose(index, shape, c, sum_over_samples=True)
    >>> print([f.shape for f in factors])                                     # one rank-1 term per sample: R = 2
    [(2, 10), (2, 11), (2, 12)]
    >>> T = np.einsum('ri,rj,rk->ijk', *factors)
    >>> print(float(T[3, 5, 7]), float(T[0, 1, 2]), float(np.abs(T).sum()))   # c scattered at the index, zero elsewhere
    2.0 -1.0 3.0
```

**(e) `dense_entries`** (`:291-376`). The first line: "Entries of a dense tensor: ``T[index]``, numpy's multi-index,
one number per sample." The third paragraph: "The argument ``T`` is the tensor. The index is numpy's multi-index, a
tuple or a list of ``d`` integer arrays of one shape ``W``, read as every function of this module reads it (the
module docstring), so ``dense_entries(T, idx)`` is ``T[idx]`` for an unstacked ``T``; members of two shapes, which
numpy's own indexing would broadcast, and bool members, which it would read as a mask, are refused. Index semantics
are numpy's: a negative index wraps; an out-of-range index raises under numpy and **clamps silently under jax**."
`Parameters` / `Raises` after:

```text
    T: NDArray
        The tensor. shape=C+(N0,...,N(d-1)); ``d`` is the length of ``index``, and the axes before the last ``d``
        are the stack ``C``.
    index: typ.Sequence[NDArray]
        The grid points, numpy's multi-index: ``d`` integer arrays of one shape ``W``. len=d, elm_shape=W

    ...

    Raises
    ------
    TypeError
        If ``index`` is not a tuple or a list (one array of shape ``(d,) + W``: pass ``tuple(index)``).
    ValueError
        If the index has no member or more members than the tensor has axes, a member is not of an integer dtype (a
        bool included), or the members' shapes differ.
```

The examples (run, passed: block 4 of the draft):

```text
    Entries at a stack of grid points; value-match against numpy's own indexing, at the same object:

    >>> import numpy as np
    >>> import t3toolbox.backend.entries as t3e
    >>> np.random.seed(0)
    >>> T = np.random.randn(10, 11, 12)
    >>> index = ([3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5])                  # d = 3 members, W = (4,)
    >>> z = t3e.dense_entries(T, index)
    >>> print(z.shape)                           # one number per sample: W
    (4,)
    >>> print(bool(np.allclose(z, T[index])))    # numpy's own multi-index: the same object
    True

    A stacked tensor: ``W`` outer, ``C`` inner:

    >>> import numpy as np
    >>> import t3toolbox.backend.entries as t3e
    >>> np.random.seed(0)
    >>> T = np.random.randn(2, 10, 11, 12)       # C=(2,) stack on the tensor
    >>> index = ([3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5])
    >>> z = t3e.dense_entries(T, index)
    >>> print(z.shape)                           # W + C
    (4, 2)
    >>> print(bool(np.allclose(z, T[(slice(None),) + index].T)))
    True

    Members of two shapes are refused, where numpy's own indexing would broadcast them:

    >>> t3e.dense_entries(T, ([3, 0], [1], [0, 11]))      # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: dense_entries: index[1] has shape (1,), where index[0] has (2,): ...
```

and the third example (off the grid) with `index = ([3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5])` in place of the
array, every other line and output unchanged (run, passed).

### 5.6 `backend/probing.py`, `backend/apply.py`

**(a) Each module docstring** gains, after its first paragraph: "Every function here is the ragged layer's: it takes
the sample, ``c`` and the data as tuples or lists of arrays, one per mode (one array is a ``TypeError`` naming
:py:func:`~t3toolbox.backend.packing.unpack_vectors`); and every one that takes a point or a frame, given a uniform
one, raises a ``TypeError`` naming its twin in :py:mod:`~t3toolbox.backend.ut3_sampling` or
:py:mod:`~t3toolbox.backend.utv_sampling` (each names it in its ``See Also``)." (For `apply.py`: "takes the sample as
a tuple or a list of arrays, one per mode"; its `c` and data are one array.)

**(a') S6, ruled: a `See Also` naming the twin in each of the 18 faces** (the ambient transposes and the dense
functions have no twin and get none). In a face with no `See Also` the section is added before `Examples`; in one
that has it, the entry is added first. The entry is the twin's full name and one description, the same words in
all 18:

```text
    See Also
    --------
    t3toolbox.backend.ut3_sampling.ut3_probe : the uniform layer's twin (a uniform point given here is refused).
```

| face (`probing`, `apply`, `entries`) | twin named |
|---|---|
| `t3_probe`, `t3_apply`, `t3_entries` | `t3toolbox.backend.ut3_sampling.ut3_probe`, `.ut3_apply`, `.ut3_entries` |
| `t3_{probe,apply,entries}_corewise_tangent` | `t3toolbox.backend.ut3_sampling.ut3_..._corewise_tangent` |
| `t3_{probe,apply,entries}_corewise_transpose` | `t3toolbox.backend.ut3_sampling.ut3_..._corewise_transpose` |
| `t3_{probe,apply,entries}_corewise_hessian` | `t3toolbox.backend.ut3_sampling.ut3_..._corewise_hessian` |
| `tv_probe`, `tv_apply`, `tv_entries` | `t3toolbox.backend.utv_sampling.utv_probe`, `.utv_apply`, `.utv_entries` |
| `tv_{probe,apply,entries}_transpose` | `t3toolbox.backend.utv_sampling.utv_..._transpose` |

The faces test (`TestRaggedFacesRefuseAUniformObject`) derives each twin (`'u' + face`, looked up in the two modules'
`__all__`) and checks that the face's docstring names it under `See Also` (the parsed section, not a substring of the
whole text). (Sphinx `-W` does not check the names, `docs/conf.py` having no `nitpicky`: the test of the faces and a reading of the built HTML are the check; M-1 of the sign-off.)

**(b) The ambient transposes** `t3_probe_ambient_transpose`, `t3_apply_ambient_transpose` gain a `Raises` before their
`Examples` (`apply`'s has none: before the closing quotes):

```text
    Raises
    ------
    TypeError
        If ``ww`` (or, for probe, ``c``) is not a tuple or a list of arrays, one per mode (one packed array: use
        :py:func:`~t3toolbox.backend.packing.unpack_vectors`).
```

**(c) `dense_probe`, `dense_apply`**: their `Raises` (`probing.py:499-505`, `apply.py:362-368`) gain, under `TypeError`:
"If ``order`` is not a tuple of integers (an integer is not a jet shape), or ``ww`` is not a tuple or a list (one
packed array: use :py:func:`~t3toolbox.backend.packing.unpack_vectors`)."

### 5.7 `backend/fitting.py`

**(a) The class docstring**: §4's two bullets. **(b) D9, the fields** (`:121-124`): written out in §3 (the exact types: S5); the `__init__`'s `sample`, `y` and
`full_weight` take the same three types, one line each, no comment, as today; the module imports `numbers`.

**(c) `check`'s docstring**: §4. **(d) `_w_axes` and `_W`** after:

```text
    def _w_axes(self):
        '''(where W starts in the sample, the number of W axes): after the jets in each array of ragged input jets,
        after the mode axis and the jets in packed ones; at 0 in each member of a ragged index, after the mode axis in
        a packed one.'''

    def _W(self) -> typ.Tuple[int, ...]:
        '''The sample stack ``W``, read off the sample in its form (the container): off ``sample[0]`` for ragged input
        jets; for a ragged index off the first of the members the index reader returns (every member read, an int
        or a list too, and one ``W`` required); off the axes after the first for a packed one. A sample of
        neither form is a ``TypeError``.'''
```

**(e) `take`**: §4's sentence, made "A ragged entries index is read by the index reader (each member one array, of
the array module of its leaves), drawn member by member and returned as a tuple (numpy's multi-index; a ragged sample
of input jets keeps its container)." and an
example block after the full-weight block (run, passed: block 8):

```text
        An entries batch at numpy's multi-index draws each member:

        >>> index = np.nonzero(np.arange(24).reshape(2, 3, 4) % 5 == 0)      # d = 3 arrays, W = (5,)
        >>> sub = LeastSquaresBatch('entries', (), index, np.arange(5.0)).take(np.array([1, 4]))
        >>> print(type(sub.sample).__name__, [i.tolist() for i in sub.sample], sub.y.tolist())
        tuple [[0, 1], [1, 2], [1, 0]] [1.0, 4.0]
```

**(f) `_y_metric_y_terms`** (`:358-376`). "(... against shapes read off the frame: on a ragged frame every probe object
mode by mode against ``N_i``, a mode-leading array included, as the engine reads it; on a uniform frame ...)" becomes
"(... on a ragged frame every probe object a tuple or a list, mode by mode against ``N_i``, as the engine reads it
(one array: a ``TypeError``); on a uniform frame ...)"; "A ``ValueError`` (a ``TypeError`` for a block weight given as
a tuple or a list)" becomes "A ``ValueError`` (a ``TypeError`` for a wrong container: one array for a probe object on
a ragged frame, a tuple or a list for apply or entries data or a block weight)"; "On a ragged frame, mode by mode (a
tuple, a list, or one array read along its first axis):" becomes "On a ragged frame, mode by mode:". The comment
`:396` `# mode by mode, a mode-leading array included` becomes `# mode by mode: a tuple or a list (the core refuses one
array)`.

**(g) `_take_data_space`** (`:475-483`). The comment "probe a tuple or a list of d arrays, or one mode-leading array
(packed or not)" becomes "probe a tuple or a list of d arrays (ragged), or one packed array"; the docstring's "at
``1 + m`` in a mode-leading probe array" becomes "at ``1 + m`` in a packed probe array".

**(h) The oracle's own sums read the sample by the engine's rule (revision 6, decision 111).** Measured on the build
of revisions 1 to 5: on a ragged frame `query(frame, batch, ('y_block_sumsq',))` accepted what `('f',)` refuses (an
entries index as one array, input jets as one packed array, an index of `d - 1` members), since only `W` is read for
the sums. The engine's entry rule for the sample is moved, word for word, into a private helper of
`backend/sampling_variables.py`, after `_require_layout`; the engine calls it where the rule stood (the containers,
E1 and E2, then an index's count, E3; then E4 and the members, as before: E3 and E4 are of different kinds, so no
order changes), and `query` calls it on a ragged frame before it reads `W` for its own sums:

```python
def _require_ragged_sample(
        kind:    str,                                    # 'probe' | 'apply' | 'entries'
        sample:  typ.Union[                              # ww: the input jets, len=d, elm_shape=F_in_i+W+(Ni,);
                     typ.Sequence[typ.Union[             #   entries: index^d, len=d, elm_shape=W; a member an array,
                         NDArray,                        #   an integer or a (nested) list (its members are not read
                         numbers.Integral,               #   here); one array: refused
                         typ.Sequence]],
                     NDArray,
                 ],
        d:       int,                                    # the frame's number of modes
) -> None:
    '''The sample on a ragged frame, as the engine reads it on entry: a tuple or a list (one array, packed, is a
    ``TypeError`` naming the fix), and an entries index of ``d`` members (a ``ValueError``); its members are read
    after. Also called by :py:meth:`~t3toolbox.backend.fitting.LeastSquaresOracle.query` for the sums of the data it
    computes without the engine, so that a batch is refused alike whatever is asked of it.'''
    if packing._form(sample) != 'ragged':
        if kind == 'entries':
            raise TypeError('sampling_variables: on a ragged frame the entries index is a tuple or a list of %d '
                            "integer arrays, each of shape W (numpy's multi-index); for one array of shape (d,)+W, "
                            'pass tuple(index); got %s' % (d, packing._given(sample)))
        raise TypeError('sampling_variables: on a ragged frame the input jets are a tuple or a list of %d arrays, one '
                        'per mode%s; got %s' % (d, packing._UNPACK, packing._given(sample)))
    if kind == 'entries' and len(sample) != d:
        raise ValueError('sampling_variables: the entries index has one member per mode, d = %d; got %d'
                         % (d, len(sample)))
```

In `query`, the first lines under `if 'y_block_sumsq' in want or 'f_resolution' in want:`:

```python
            if sampling_variables.frame_form(frame)[0] == 'ragged':     # the sample by the engine's rule, as for f
                sampling_variables._require_ragged_sample(batch.kind, batch.sample, len(frame[0]))
```

The class docstring's paragraph "**The block sums** ..." gains, after "... the engine masks, by a product.": "On a
ragged frame these sums read the sample by the engine's rule, also when the engine is not asked (``y_block_sumsq``
alone): one array, an entries index or packed input jets, is the engine's ``TypeError``, and an index of another
count its ``ValueError``." The words are the engine's (`sampling_variables: ` included): one rule, one message.
Rows E1, E2 and E3 of §0 gain the function `LeastSquaresOracle.query` (any `want`, on a ragged frame).

Revision 7: the helper is renamed `_require_ragged_engine_sample` (K2's `packing` has a `_require_ragged_sample` of
its own, another check), and each of the two docstrings names the other; the two blocks above as they stand are §9
(d) and (e), the engine's call §9 (f), `packing`'s docstring §9 (g).

### 5.8 `backend/uniform_fitting.py`

**(a) The comment block (`:31-37`)**: "apply/entries data, the block weight + the entries integer index need no
packing." becomes "the entries index packed with packing.pack_index (no edge, so no padding); apply/entries data and
the block weight need none."

**(b) `pack_sample`** (`:44-56`): the `sample` comment `| index^d ((d,)+W, int)` becomes `| index^d (ragged len=d, or
packed (d,)+W)`, the return comment `| index^d unchanged` becomes `| index^d packed (d,)+W`; "The entries ``index`` is
never packed. A packed sample is kept as it is." becomes "The entries index is packed with
:py:func:`~t3toolbox.backend.packing.pack_index` (it has no edge: ``N`` does not apply). A packed sample is kept as it
is."

**(c) `pack_batch`** (`:66-74`): "The entries ``index``, the data and the full weight of apply and entries (one array,
no edge), ..." becomes "The entries index is packed with :py:func:`~t3toolbox.backend.packing.pack_index`, ``(d,) +
W`` (it has no edge, so nothing is padded and ``N`` does not apply). The data and the full weight of apply and entries
(one array, no edge), ..." and "(an entries batch is not padded, and a packed sample keeps its own width)" stays. The
example gains (run, passed: block 9):

```text
    An entries index is packed, ``(d,) + W``:

    >>> index = ([0, 3], [1, 4], [2, 5])                              # d = 3 members, W = (2,)
    >>> print(pack_batch(LeastSquaresBatch('entries', (), index, np.zeros(2))).sample.tolist())     # packed: (d,) + W
    [[0, 3], [1, 4], [2, 5]]
```

### 5.9 `tucker_tensor_train.py`

`entries`: §1. The comment block `:57-61`: §1. The other four entries methods' signatures: §3. **`Raises` sections**
(decision A3 of the note: the six forward methods of the two classes and the three ambient transposes carry them; the
corewise transposes, tangents and Hessians say "as" a forward method and point there):

- `apply` (`:3589-3591`) after:

```text
        Raises
        ------
        TypeError
            If ``ww`` is not a tuple or a list of ``d`` arrays (one packed array: use
            :py:func:`~t3toolbox.backend.packing.unpack_vectors` with ``self.shape``).
        ValueError
            If the vectors in ``ww`` are inconsistent with each other or with the Tucker tensor train
            (:py:func:`~t3toolbox.backend.packing.check_vectors`).
```

- `probe`: the same block, added before its `See Also` (`:3681`).
- `probe_ambient_transpose`, `apply_ambient_transpose`: before `See Also`:

```text
        Raises
        ------
        TypeError
            If ``ww`` is not a tuple or a list of ``d`` arrays (one packed array: use
            :py:func:`~t3toolbox.backend.packing.unpack_vectors`); for probe, likewise ``c``.
```

- `entries_ambient_transpose`: before `See Also`:

```text
        Raises
        ------
        TypeError
            If ``index`` is one array (of shape ``(d,) + W``: pass ``tuple(index)``) or not a tuple or a list.
        ValueError
            If ``index`` has not ``len(shape)`` members, a member is not of an integer dtype, or the members' shapes
            differ.
```

- `_sample_shape` (`:72-77`; revision 6, decision 110 (b): row C1 on the frontend ambient transposes said "a tuple or
  a list of 0 arrays" for one array, since this reader returned `()` for what is not a sequence and C1's `<d>` is
  `len(shape)`; it now returns `None`, and C1's `<d>` is then the letter `d`) after:

```python
def _sample_shape(
        ww,                                # input jets, len=d, elm_shape=F_in_i+W+(Ni,)
) -> typ.Optional[Tuple[int, ...]]:        # (N0, ..., N(d-1)) read off the vectors' last axes; None if no sequence
    '''The mode sizes a frame-free sample implies (the ambient transposes have no object to read them from); ``None``
    for what is not a tuple or a list, whose count is not known: its refusal (``packing.check_vectors``, which reads the
    form first) then states no count.'''
    return tuple(np.shape(w)[-1] for w in ww) if isinstance(ww, (tuple, list)) else None
```

### 5.10 `manifold.py` (`T3Tangent`)

**`entries`** (`:876-909`): its signature (§3), and "``index`` is ``(d,) + W``: ``index[m]`` holds the (stack ``W`` of)
indices into mode ``m``. Result stacked ``W + K + C``." becomes "``index`` is numpy's multi-index, a tuple or a list of
``d`` integer arrays of one shape ``W`` (``index[m]`` the indices into mode ``m``; a member may be an int or a list), as
for :py:meth:`.TuckerTensorTrain.entries`. Result stacked ``W + K + C``." Its `Raises` (new, before `See Also`): the
block of `TuckerTensorTrain.entries` (§1). **`probe`, `apply`**: the block of `TuckerTensorTrain.apply` (§5.9),
before `See Also`. **`entries_transpose`**: its signature (§3); the body as the frontend's (`packing.check_index(index,
frame.shape)`, no `_as_index`).

### 5.11 `uniform_tucker_tensor_train.py`: `_check_sample` (`:52-61`)

```text
def _check_sample(
        kind:    str,                       # 'probe' | 'apply' | 'entries'
        order:   Tuple[int, ...],
        sample:  typ.Union[Sequence[NDArray], NDArray],   # ragged (len=d) or packed ((d,)+F_in+W+(N,)) input jets;
                                                          #   or the index, one array (d,)+W (from _as_index)
        shape:   Tuple[int, ...],           # the mode sizes
) -> None:
    '''The checkers of :py:mod:`~t3toolbox.backend.packing` on what they can read: an index (one array here) as its
    ``d`` members, ``check_index(tuple(index), shape)``, an index of no axis as given (refused by the checker); a
    ragged sample by ``check_vectors``; a packed sample is the engine's to check (its ``d`` and ``N``), since the
    checkers take the ragged form only.'''
```

(The module has `typ` and `Sequence`; the annotation was absent.)

### 5.12 `t3toolbox/fitting.py`: `_is_packed` (`:585-589`)

```text
def _is_packed(batch) -> bool:
    '''Whether a least-squares batch is already packed for the uniform layer: its sample one array, not a tuple or a
    list (the input jets of probe and apply, or the index of entries). Asked only for a uniform point: a ragged point's
    batch is always checked.'''
```

### 5.13 `t3toolbox/optimizers.py`: `_old_fit`'s docstring (`:203-214`)

After "An old probe dataset given as one array (the uniform layer took one) is first unpacked to its modes." add: "An
old entries index, ``(d,) + W`` (an array or a nested list; its first axis the mode), is made numpy's multi-index,
``tuple(index)``, before the batch and the one-hot vectors (a tuple given is itself)."

### 5.14 `backend/sampling_definitions.py` (the dense reference)

**(a) The module docstring**, `:99-101`: "or for ``'entries'`` the grid points ``index`` (int, ``shape=(d,)+W``)."
becomes "or for ``'entries'`` the grid points ``index``, numpy's multi-index: a tuple or a list of ``d`` integer arrays
of one shape ``W``." and a sentence added at the end of that bullet: "The sample is a tuple or a list on every kind;
one array is refused (a ``TypeError``)." P1 is ruled yes: `:116-117` "for probe exactly ``d`` arrays (a tuple, a
list, or one array whose first axis is the mode)" becomes "for probe exactly ``d`` arrays, a tuple or a list (one
array is a ``TypeError``)", and "the reference has no stack ``C``" (D1) is said where the frame is: the `frame` bullet
(`:97-98`) gains "Unstacked: a stacked frame (``D[0]`` of more than two axes) is refused."

**(b) `_setting`'s docstring** (`:256-258`): "Raises only on what cannot be run: a jet shape that is not one, an
unknown kind, an entries call with jets, a frame that is not four stores, more sites than the einsum letters allow."
becomes "Raises only on what cannot be run: a jet shape that is not one, an unknown kind, an entries call with jets, a
frame that is not four stores or that is stacked, more sites than the einsum letters allow, a sample that is not a
tuple or a list, an index whose count is not ``d`` or whose members are not each one array (numpy cannot read an
uneven nested list) of an integer dtype (not bool) and of one shape, a probe ``y`` or full weight that is not a tuple
or a list, an apply or entries one that is (stated here in the reference's own lines: it uses nothing of the library
but the ``dense_*`` functions)."

**(c) The doctests** `:992` and `:2646` (run, passed: block 7):

```text
    >>> index = ([3, 0, 1], [4, 4, 2], [0, 5, 5])                          # d members, each of shape W=(3,)
```

and `:2647` becomes `>>> print(bool(np.allclose(sdef.z('entries', frame, index), T[index])))`.

### 5.15 Every sentence that names what part A deletes (a scan, not a hand list)

`grep -rnE "check_sample|check_data\b|_check_of_type_of_z|jets\._require_input_jets|checkers? of .*jets|jets\.check"`
over `t3toolbox/`, `docs/`, `examples/`, `README*`, `CHANGELOG*` (`*.py`, `*.md`, `*.rst`, `*.txt`, `*.toml`), on
`f5ba7b30`: outside the deleted functions themselves, these, each with its text above:

| site | what | where its text is |
|---|---|---|
| `backend/jets.py:5-6`, `:57-61`, `:207-209` | the module docstring, the bullet, `__all__` | §5.3 |
| `backend/packing.py:829-830`, `:845` | `_check_against_z` names `jets`' old checkers and `jets._check_of_type_of_z` | §5.4 (d) |
| `backend/sampling_variables.py:1118`, `:1816` | "the checkers of :py:mod:`t3toolbox.backend.jets`" (F4) | §5.1 (d), (h) |
| `backend/fitting.py:199-200` | `check`'s docstring | §4 |
| `tucker_tensor_train.py:60` | the comment block | §1 |
| `uniform_tucker_tensor_train.py:58-59` | `_check_sample`'s docstring | §5.11 |
| `backend/packing.py:583` etc. | `packing._check_data`: another function, kept (a false hit of `check_data\b`) | none |

`docs/`, `examples/`: none (the grep found no name there). Calls (not prose) are the note's §3.7 (60 code sites).
The build reruns the grep and `k3/k3_sites.py` (family OLD) on the built tree: no hit but `packing`'s own
`_check_data` and `_require_input_jets`.

## 6. The page and the example

`docs/getting_started.rst:57`, before:

```text
	>>> e = x.entries(np.array([3, 1, 2]))                   # one entry
```

after:

```text
	>>> e = x.entries((3, 1, 2))                             # one entry, at numpy's multi-index
```

`docs/entries_apply_probe.md:61`, before `index : int array, shape (d,) + W        # index[m] = the (stack W of)
indices into mode m`; after `index : d int arrays, each of shape W        # numpy's multi-index; index[m] = the indices
into mode m` (packed on the uniform layer). `docs/glossary.md:419`: "at multi-indices `index` of shape `(d,) + W`" →
"at multi-indices `index`, numpy's: `d` integer arrays of one shape `W`, a tuple, which for an unstacked tensor
indexes its dense array the same way (packed `(d,) + W` on the uniform layer)" (the line re-filled to the next).

`examples/fit_hilbert_from_entries_lbfgs.py` (`:108-114`, `:190-195`): `sample_indices` returns `np.unravel_index(flat, shape)` (a tuple, its
docstring "the ``index`` format ``TuckerTensorTrain.entries`` / ``fitting.LeastSquaresBatch`` expect: numpy's
multi-index, ``d`` arrays of shape ``(n,)``"); `y_clean = A[index_all]`; the split
`idx_tr = tuple(i[:N_TRAIN] for i in index_all)`, `idx_va = tuple(i[N_TRAIN:] for i in index_all)`; the comment
`# (d, N_TRAIN+N_VAL)` becomes `# d arrays of (N_TRAIN+N_VAL,)`. Its printed numbers must equal the tree before K3's.

**`README.md:74`** (revision 3, S1; the README is the PyPI page, `pyproject.toml:29`, and no CI step runs it), before:

```text
e  = x.entries(np.array([3, 1, 2]))    # one entry
```

after (the comment column of its block kept):

```text
e  = x.entries((3, 1, 2))              # one entry, at numpy's multi-index
```

The scan for the array form outside `docs/` (`grep -rn "entries(" --include=*.md --include=*.rst --include=*.toml
--include=*.cfg --include=*.txt`, the package metadata's long description being `README.md`; no `examples/README`
exists): `README.md:74` only (`CHANGELOG.md` is the record of released versions and is not changed). The build's
scan of array indices covers `README.md` (plan §4).

## 7. Corrections to §1 to §4 and §6 (revision 2)

- §1 (`TuckerTensorTrain.entries`): its `Raises` `ValueError` line gains "(a bool included)" after "a member is not of
  an integer dtype"; the same in §2's and in every `Raises` of §5 (said once here). The doctest of §1 was rerun on the
  part-A prototype: passed (`k3/partA_doctests_draft.txt`, block 10).
- §2 (`index_to_one_hot`): the doctest rerun, passed (block 5); the third paragraph and a sentence of the first change
  (§5.3 (e)); the code reads the count before the members (row A4) and converts each member with the array module of
  the index's leaves, so a list of traced scalars works under ``jax.jit``.
- §3: the engine's `sample` line is as written; `_read_setting`'s and `_check_stacks`' lines are §5.1 (c), (d).
- §4: `take`'s sentence is §5.7 (e)'s; the class docstring's `y` bullet as written.
- §6: the glossary line's stray fragment of revision 1 removed (decision 100, F6); the example's lines cited. The two
  definitional page lines stay as written: `docs/entries_apply_probe.md:61` and `docs/glossary.md:419`.
- Revision 3: `dense_entries`' `T` parameter gains "With fewer members than ``T`` has modes, the leading modes are read
  as a stack, and ``dense_entries(x.to_dense(), idx)`` differs from ``x.entries(idx)``, which requires ``d``
  members." (D21; the reviewer's reading).

## 8. The ways of asking for entries (revision 5, decision 109)

The maintainer (decision 109): "Long is fine. Let's make sure we have examples that illustrate all the main ways of
asking for entries." The annotation stays as signed off; part A adds the examples. **One place shows them all:** the
user page `docs/entries_apply_probe.md`, a passage added at the end of §1's `entries` entry (after "Dense check:
`result == X.to_dense()[index]`."), every example a doctest (CI runs every page); the others point to it.
`TuckerTensorTrain.entries`' docstring keeps the four a first reader needs (one entry; many entries written out, added
here; `np.nonzero` against `to_dense()[idx]`; the refused array with `tuple`) besides its stack and `jit` examples, and
points to the page; the quickstart's one-entry example gains one sentence pointing to the page. The uniform class's
form is not shown (it changes in K4: K4 owes the uniform examples). Outputs pasted from a run on the scratch copy
(steps 2 to 5), numpy 2.4.

Revision 7: the passage's sentence on lists and its doctest block as they stand are §9 (a) and (b) (no line depends on
how numpy reads a list; two comments corrected); the docstring's parameter, §9 (c).

**(a) `docs/entries_apply_probe.md`, the passage added** (its text, then its block, then its closing text):

```text
#### The ways of asking for entries

The index is numpy's multi-index: a tuple (or a list) of `d` integer arrays of one shape `W`, `index[m]` the
coordinates in mode `m`, and the result has shape `W` (`W + C` for a stack `C` of tensors). One entry is `d`
integers; many are `d` arrays written out, entry `w` at `(idx[0][w], …, idx[d-1][w])`; a sample stack of several
axes, such as a grid from `np.meshgrid(..., indexing='ij')`, gives a result of its shape. The members are **not
broadcast** against each other (numpy's own indexing would broadcast them; here members of two shapes are an error,
so that a slip in the shapes cannot silently become a grid): the open grid `np.ix_` makes is broadcast first, by
`np.broadcast_arrays`. numpy's own makers give the form directly: `np.unravel_index` for flat positions, `np.nonzero`
for the entries a mask selects, a tuple of random integer arrays for `n` random entries (the samples of a fit). A
member may be a list, and so may the container; but a list is not what `X[...]` reads as a multi-index (to numpy a
list is a fancy index along axis 0), so compare against the tuple. One array of shape `(d,) + W`, the form 2026.5.0
took, is refused: `tuple(index)` gives its rows. On a stack `C` of tensors the result is `W + C` (the stack inner),
while `x.to_dense()` puts `C` first.
```

```python
>>> import numpy as np
>>> import t3toolbox as t3t
>>> np.random.seed(0)
>>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
>>> X = x.to_dense()                                        # dense ground truth, for checking only
>>> print(bool(np.isclose(x.entries((3, 1, 2)), X[3, 1, 2])))      # one entry: d integers
True
>>> idx = (np.array([3, 0, 2, 3]), np.array([1, 4, 4, 0]), np.array([2, 5, 0, 1]))   # 4 entries: W = (4,)
>>> print(x.entries(idx).shape, bool(np.allclose(x.entries(idx), X[idx])))
(4,) True
>>> loop = [X[idx[0][w], idx[1][w], idx[2][w]] for w in range(4)]     # entry w at (idx[0][w], idx[1][w], idx[2][w])
>>> print(bool(np.allclose(x.entries(idx), loop)))
True
>>> rows, cols = np.meshgrid([0, 2], [1, 3, 4], indexing='ij')         # a 2 x 3 grid in modes 0 and 1, W = (2, 3)
>>> grid = (rows, cols, np.full((2, 3), 5))
>>> print(x.entries(grid).shape, bool(np.allclose(x.entries(grid), X[grid])))
(2, 3) True
>>> open_grid = np.ix_([0, 2], [1, 3, 4], [5])                         # the same grid, as numpy's np.ix_ makes it
>>> x.entries(open_grid)                                               # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
ValueError: index[1] has shape (1, 3, 1), where index[0] has (2, 1, 1): the d arrays of an index have one shape W, ...
>>> full = np.broadcast_arrays(*open_grid)              # a list (numpy 1.x) or a tuple (numpy 2): either is taken
>>> print(x.entries(full).shape, bool(np.allclose(x.entries(full), X[open_grid])))
(2, 3, 1) True
>>> flat = np.array([7, 30, 119])                                      # positions in X.ravel()
>>> idx = np.unravel_index(flat, x.shape)
>>> print(bool(np.allclose(x.entries(idx), X.ravel()[flat])))
True
>>> rng = np.random.default_rng(0)
>>> idx = tuple(rng.integers(0, N, size=100) for N in x.shape)          # 100 random entries, for a fit
>>> print(x.entries(idx).shape)
(100,)
>>> idx = np.nonzero(X > 1.0)                                           # every entry above 1
>>> print(bool(np.allclose(x.entries(idx), X[idx])))
True
>>> e = x.entries([[3, 0], [1, 2], [2, 1]])                             # a list of lists: d members, W = (2,)
>>> print(bool(np.allclose(e, [X[3, 1, 2], X[0, 2, 1]])))
True
>>> print(X[[[3, 0], [1, 2], [2, 1]]].shape)                            # to numpy a list is an index on axis 0
(3, 2, 5, 6)
>>> old = np.array([[3, 0], [1, 4], [2, 5]])                            # one array (d,) + W, the form of 2026.5.0
>>> x.entries(old)                                                      # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: index must be a tuple or a list of 3 integer arrays, one per mode, ... pass tuple(index) ...
>>> print(bool(np.allclose(x.entries(tuple(old)), X[tuple(old)])))
True
>>> xs = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))   # a stack C = (2,)
>>> idx = (np.array([3, 0, 2]), np.array([1, 4, 4]), np.array([2, 5, 0]))                 # W = (3,)
>>> print(xs.entries(idx).shape)                                                          # W + C
(3, 2)
>>> Xs = xs.to_dense()                                                  # C + shape: its leading axis is the stack
>>> print(bool(np.allclose(xs.entries(idx), np.moveaxis(Xs[(slice(None),) + idx], 0, -1))))
True

```

```text
The same index goes to `T3Tangent.entries` and to the transposes (`entries_corewise_transpose`,
`entries_ambient_transpose`, `T3Tangent.entries_transpose`), and it is the `sample` of an entries fit
(`examples/fit_hilbert_from_entries_lbfgs.py` draws its training and validation samples as tuples).
`UniformTuckerTensorTrain.entries` describes the form the uniform class takes on its own method.
```

**(b) `TuckerTensorTrain.entries`' docstring.** In the parameter `index`, after "A member may be a Python integer or a
(nested) list of integers.", the sentence added: "Every way of writing one (a grid, flat positions, random samples,
lists, a stack) is shown on the user guide's page on entries, applies and probes." After the one-entry example
(`print(np.allclose(result, result2))` / `True`), the example added:

```text

        Many entries at once: ``d`` integer arrays of one shape ``W``, entry ``w`` at ``(idx[0][w], idx[1][w],
        idx[2][w])``; the result has shape ``W``:

        >>> idx = (np.array([9, 0, 13]), np.array([4, 14, 2]), np.array([7, 15, 0]))     # W = (3,)
        >>> print(x.entries(idx).shape)
        (3,)
        >>> print(np.allclose(x.entries(idx), [x.to_dense()[idx[0][w], idx[1][w], idx[2][w]] for w in range(3)]))
        True
```

**(c) `docs/getting_started.rst`**, after the code block that ends with the one-entry example (before "Tangents and
retraction"), the paragraph added:

```text
Many entries at once take ``d`` integer arrays of one shape (numpy's multi-index, as ``np.nonzero`` returns);
:doc:`entries_apply_probe` shows every way of asking for entries.
```

## 9. After the build review (revision 7)

The build review of part A (`K3_partA_REVIEW_r1.md`, signed off) left two points for the orchestrator and five minors;
the orchestrator's rulings are made by one more step script, `k3/steps/step8.py`, which reads its texts from this
section. Each block below is the text as it stands in the tree after step 8; the blocks of §1, §5.7 (h) and §8 that it
replaces are kept as they were, since steps 3, 4 and 5x read them (the remake from part T's commit runs them first).

(a) `docs/entries_apply_probe.md`, the passage's text (replaces the first block of §8 (a)). The sentence on lists is
true on numpy 1.22 to 2.x: from numpy 1.23 a list is a fancy index along axis 0; earlier versions read a list of lists
as a multi-index, with a `FutureWarning`.

```text
#### The ways of asking for entries

The index is numpy's multi-index: a tuple (or a list) of `d` integer arrays of one shape `W`, `index[m]` the
coordinates in mode `m`, and the result has shape `W` (`W + C` for a stack `C` of tensors). One entry is `d`
integers; many are `d` arrays written out, entry `w` at `(idx[0][w], …, idx[d-1][w])`; a sample stack of several
axes, such as a grid from `np.meshgrid(..., indexing='ij')`, gives a result of its shape. The members are **not
broadcast** against each other (numpy's own indexing would broadcast them; here members of two shapes are an error,
so that a slip in the shapes cannot silently become a grid): the open grid `np.ix_` makes is broadcast first, by
`np.broadcast_arrays`. numpy's own makers give the form directly: `np.unravel_index` for flat positions, `np.nonzero`
for the entries a mask selects, a tuple of random integer arrays for `n` random entries (the samples of a fit). A
member may be a list, and so may the container; but compare against the tuple, not the list: from numpy 1.23
`X[list]` is a fancy index along axis 0, and earlier versions read a list of lists as a multi-index, with a
`FutureWarning`. One array of shape `(d,) + W`, the form 2026.5.0 took, is refused: `tuple(index)` gives its rows. On
a stack `C` of tensors the result is `W + C` (the stack inner), while `x.to_dense()` puts `C` first.
```

(b) The passage's doctest block (replaces the second block of §8 (a)): the line that printed `X[list].shape` is dropped
(it printed `(2,)` on numpy before 1.23); the comment over `np.ix_` says what is true (the same points as an open grid,
`W = (2, 3, 1)`); the comment of `np.broadcast_arrays` is in its neighbours' column. Outputs from a run (numpy 2.4 and
1.22).

```python
>>> import numpy as np
>>> import t3toolbox as t3t
>>> np.random.seed(0)
>>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
>>> X = x.to_dense()                                        # dense ground truth, for checking only
>>> print(bool(np.isclose(x.entries((3, 1, 2)), X[3, 1, 2])))      # one entry: d integers
True
>>> idx = (np.array([3, 0, 2, 3]), np.array([1, 4, 4, 0]), np.array([2, 5, 0, 1]))   # 4 entries: W = (4,)
>>> print(x.entries(idx).shape, bool(np.allclose(x.entries(idx), X[idx])))
(4,) True
>>> loop = [X[idx[0][w], idx[1][w], idx[2][w]] for w in range(4)]     # entry w at (idx[0][w], idx[1][w], idx[2][w])
>>> print(bool(np.allclose(x.entries(idx), loop)))
True
>>> rows, cols = np.meshgrid([0, 2], [1, 3, 4], indexing='ij')         # a 2 x 3 grid in modes 0 and 1, W = (2, 3)
>>> grid = (rows, cols, np.full((2, 3), 5))
>>> print(x.entries(grid).shape, bool(np.allclose(x.entries(grid), X[grid])))
(2, 3) True
>>> open_grid = np.ix_([0, 2], [1, 3, 4], [5])                         # the same points as an open grid, W = (2, 3, 1)
>>> x.entries(open_grid)                                               # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
ValueError: index[1] has shape (1, 3, 1), where index[0] has (2, 1, 1): the d arrays of an index have one shape W, ...
>>> full = np.broadcast_arrays(*open_grid)                             # a list (numpy 1), a tuple (numpy 2): both taken
>>> print(x.entries(full).shape, bool(np.allclose(x.entries(full), X[open_grid])))
(2, 3, 1) True
>>> flat = np.array([7, 30, 119])                                      # positions in X.ravel()
>>> idx = np.unravel_index(flat, x.shape)
>>> print(bool(np.allclose(x.entries(idx), X.ravel()[flat])))
True
>>> rng = np.random.default_rng(0)
>>> idx = tuple(rng.integers(0, N, size=100) for N in x.shape)          # 100 random entries, for a fit
>>> print(x.entries(idx).shape)
(100,)
>>> idx = np.nonzero(X > 1.0)                                           # every entry above 1
>>> print(bool(np.allclose(x.entries(idx), X[idx])))
True
>>> e = x.entries([[3, 0], [1, 2], [2, 1]])                             # a list of lists: d members, W = (2,)
>>> print(bool(np.allclose(e, [X[3, 1, 2], X[0, 2, 1]])))
True
>>> old = np.array([[3, 0], [1, 4], [2, 5]])                            # one array (d,) + W, the form of 2026.5.0
>>> x.entries(old)                                                      # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
    ...
TypeError: index must be a tuple or a list of 3 integer arrays, one per mode, ... pass tuple(index) ...
>>> print(bool(np.allclose(x.entries(tuple(old)), X[tuple(old)])))
True
>>> xs = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))   # a stack C = (2,)
>>> idx = (np.array([3, 0, 2]), np.array([1, 4, 4]), np.array([2, 5, 0]))                 # W = (3,)
>>> print(xs.entries(idx).shape)                                                          # W + C
(3, 2)
>>> Xs = xs.to_dense()                                                  # C + shape: its leading axis is the stack
>>> print(bool(np.allclose(xs.entries(idx), np.moveaxis(Xs[(slice(None),) + idx], 0, -1))))
True

```

(c) `TuckerTensorTrain.entries`' docstring, the parameter `index` (§1's block, with the sentence §8 (b) adds), before:

```text
        index: Sequence[NDArray]
            The grid points as numpy's multi-index: a tuple or a list of ``d`` integer arrays, all of one shape
            ``W`` (``idx_stack_shape``; not broadcast), ``index[i]`` the coordinates in mode ``i``. A member may be a
            Python integer or a (nested) list of integers. Every way of writing one (a grid, flat positions, random
            samples, lists, a stack) is shown on the user guide's page on entries, applies and probes. For a tuple and
            an unstacked ``x`` the same object indexes the dense tensor: ``x.entries(idx)`` is ``x.to_dense()[idx]`` (a
            list is not: to numpy it is a fancy index along axis 0). numpy index semantics throughout (``entries`` and
            all three transposes agree): a negative index wraps. An out-of-range index raises under numpy but **clamps
            silently under jax** (gather semantics) -- validate indices yourself on the jax path.
```

after (the same version note as the page; the rest of the paragraph re-filled):

```text
        index: Sequence[NDArray]
            The grid points as numpy's multi-index: a tuple or a list of ``d`` integer arrays, all of one shape
            ``W`` (``idx_stack_shape``; not broadcast), ``index[i]`` the coordinates in mode ``i``. A member may be a
            Python integer or a (nested) list of integers. Every way of writing one (a grid, flat positions, random
            samples, lists, a stack) is shown on the user guide's page on entries, applies and probes. For a tuple and
            an unstacked ``x`` the same object indexes the dense tensor: ``x.entries(idx)`` is ``x.to_dense()[idx]``
            (not for a list: from numpy 1.23 a list is a fancy index along axis 0, and earlier versions read a list of
            lists as a multi-index, with a ``FutureWarning``). numpy index semantics throughout (``entries`` and all
            three transposes agree): a negative index wraps. An out-of-range index raises under numpy but **clamps
            silently under jax** (gather semantics) -- validate indices yourself on the jax path.
```

(d) The engine's check of the sample on a ragged frame is renamed `_require_ragged_engine_sample` (it was
`_require_ragged_sample`, the name of K2's private helper in `packing`, a different check: the data checkers' container,
with their words and no count); its docstring names the other (replaces the first block of §5.7 (h)):

```python
def _require_ragged_engine_sample(
        kind:    str,                                    # 'probe' | 'apply' | 'entries'
        sample:  typ.Union[                              # ww: the input jets, len=d, elm_shape=F_in_i+W+(Ni,);
                     typ.Sequence[typ.Union[             #   entries: index^d, len=d, elm_shape=W; a member an array,
                         NDArray,                        #   an integer or a (nested) list (its members are not read
                         numbers.Integral,               #   here); one array: refused
                         typ.Sequence]],
                     NDArray,
                 ],
        d:       int,                                    # the frame's number of modes
) -> None:
    '''The sample on a ragged frame, as the engine reads it on entry: a tuple or a list (one array, packed, is a
    ``TypeError`` naming the fix), and an entries index of ``d`` members (a ``ValueError``); its members are read
    after. Also called by :py:meth:`~t3toolbox.backend.fitting.LeastSquaresOracle.query` for the sums of the data it
    computes without the engine, so that a batch is refused alike whatever is asked of it. Not to be confused with
    ``packing._require_ragged_sample``, the data checkers' check of the container, in their words and with no count.'''
    if packing._form(sample) != 'ragged':
        if kind == 'entries':
            raise TypeError('sampling_variables: on a ragged frame the entries index is a tuple or a list of %d '
                            "integer arrays, each of shape W (numpy's multi-index); for one array of shape (d,)+W, "
                            'pass tuple(index); got %s' % (d, packing._given(sample)))
        raise TypeError('sampling_variables: on a ragged frame the input jets are a tuple or a list of %d arrays, one '
                        'per mode%s; got %s' % (d, packing._UNPACK, packing._given(sample)))
    if kind == 'entries' and len(sample) != d:
        raise ValueError('sampling_variables: the entries index has one member per mode, d = %d; got %d'
                         % (d, len(sample)))
```

(e) `LeastSquaresOracle.query`'s call (replaces the second block of §5.7 (h)):

```python
            if sampling_variables.frame_form(frame)[0] == 'ragged':     # the sample by the engine's rule, as for f
                sampling_variables._require_ragged_engine_sample(batch.kind, batch.sample, len(frame[0]))
```

(f) The engine's call, its comment kept in its column:

```text
        _require_ragged_engine_sample(kind, sample, d)  # the container, then an index's count
```

(g) `packing._require_ragged_sample` (K2's; it had no docstring) gains one, naming the engine's:

```python
def _require_ragged_sample(
        kind:    str,                       # 'probe' | 'apply' | 'entries'
        sample:  typ.Any,                   # as given
) -> None:
    '''The data checkers' check of the sample's container (``_check_data``): the ragged form, a tuple or a list, else a
    ``TypeError`` in the checkers' words. Not to be confused with ``sampling_variables._require_ragged_engine_sample``,
    the engine's check on entry, in its words and with an index's count.'''
```
