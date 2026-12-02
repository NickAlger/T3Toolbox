# K3: the texts (revision 0)

Implementer, 2026-12-01, against `569baaa6`. The design is `K3_DESIGN_NOTE.md`. Every public text K3 changes, before
and after; doctest outputs pasted from runs on the measuring prototype (`k3/proto_edit.py` applied to a
`git archive 569baaa6` copy; `python -B -m doctest` on the drafted blocks). A docstring describes the tree it is in
and names no slice or part.

**Status (revision 1).** In full: §0 (every refusal, its exception and its words: the design), §1
(`TuckerTensorTrain.entries`, S3's wording), §2 (`index_to_one_hot`), §3 (the signature comments of every index
argument), §4 (the batch), §6 (the page and the example). **Not yet in full, the builder's at the start of the build,
reviewed before any library line changes (the orchestrator's ruling):** §5's list, which now includes the builder's
B7 list (the uniform `_check_sample`'s docstring, `w_one_hot_step`'s signature comment, `_require_layout`'s docstring,
`_w_axes` / `_W`, `prepare_batch`'s "(its sample a supercore)", `entries.py`'s module docstring, the engine's module
docstring at `:294` and `:314-321`) and the `Raises` of the 21 frontend methods (they cite rows C1, C3 and L1).

## 0. Every refusal K3 adds or changes (revision 1; the design, which tests match)

`<given>` is `packing._given(value)`: `one array (packed)`, `a tuple (ragged)`, `a dict`, ... `<d>` is the count the
function knows (`d` where it does not). A regex in a test matches the words before the first `;`.

| row | function | condition | exception | message |
|---|---|---|---|---|
| C1 | `packing.check_vectors` (and so every frontend probe / apply method, the batch's `check`) | `vectors` not a tuple or a list (read before `shape`, S1) | `TypeError` | `vectors must be a tuple or a list of <d> arrays, one per mode, the i-th of shape <form> (the ragged form: check before packing, since a packed array has lost the widths N_i); for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` (K2's message with the clause added, M2) |
| C2 | `packing.check_probe_data`, `check_probe_full_weight` (and the batch's `check`) | `y` / the full weight not a tuple or a list | `TypeError` | K2's message, the clause `; for one packed array use packing.unpack_vectors(packed, mode_sizes)` inserted before `; got <given>` |
| C3 | `packing.check_index` (every frontend entries method, the batch's `check`) | `index` not a tuple or a list | `TypeError` | K2's, unchanged: `index must be a tuple or a list of <d> integer arrays, one per mode, each of shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got <given>` |
| E1 | `sampling_variables` on a ragged frame (so every ragged entries face) | the index not a tuple or a list | `TypeError` | `sampling_variables: on a ragged frame the entries index is a tuple or a list of d integer arrays, each of shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got <given>` |
| E2 | `sampling_variables` on a ragged frame (every ragged probe / apply face) | the input jets not a tuple or a list | `TypeError` | `sampling_variables: on a ragged frame the input jets are a tuple or a list of d arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` |
| E3 | `sampling_variables` on a ragged frame | an index of `len != d` | `ValueError` | `sampling_variables: the entries index has one member per mode, d = <d>; got <n>` |
| E4 | `sampling_variables._data_space_arrays` | ragged frame, a probe `y` / full weight as one array | `TypeError` | `sampling_variables: on a ragged frame <what> of the probe kind is a tuple or a list of d arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` |
| E4b | the same | an apply / entries `y` or full weight given as a tuple or a list (both layouts) | `TypeError` (was `ValueError`) | unchanged words: `sampling_variables: <what> of the <kind> kind is one array, of the type of z; got a <type>` |
| E5 | `sampling_variables._check_form` (held variables) | ragged frame, a held indexed variable (`Jp`, `c` of probe, `r`) given as one array | `TypeError` | `sampling_variables: on a ragged frame the held <name> is a tuple or a list of <d> arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got one array (packed)` |
| R1 | `packing._require_index_members`, called with the prefixes `sampling_variables: `, `index_to_one_hot: `, `dense_entries: `, `t3_entries_ambient_transpose: `, `LeastSquaresBatch: ` | a member of a dtype that is not integer (bool, float, a string) | `ValueError` | K2's: `<prefix>index[<i>] must be an integer array; got dtype <dtype>` |
| R2 | the same | members of different shapes (`(7,)` and `(1,)`, either order) | `ValueError` | K2's: `<prefix>index[<i>] has shape <s>, where index[0] has <s0>: the d arrays of an index have one shape W, exactly (they are not broadcast)` |
| R3 | the same (`_index_member`) | a member numpy (or jax, for traced leaves, B3) cannot read as one array | `ValueError` | K2's: `<prefix>index[<i>] is neither an integer array nor an integer or a (nested) list of integers of one shape: numpy cannot read it as one array` |
| L1 | `sampling_variables._require_layout` (the 18 ragged faces) | a uniform point or frame | `TypeError` | `<face> is the ragged layer's function: its point or frame is tuples of cores (a TuckerTensorTrain's .data, a T3Frame's); got a uniform one (supercores); for a uniform object call <module>.<twin>` (e.g. `ut3_sampling.ut3_probe`, `utv_sampling.utv_entries`) |
| A1 | `index_to_one_hot`, `dense_entries`, `t3_entries_ambient_transpose`, the dense reference's `_setting` | the index not a tuple or a list | `TypeError` | `<function>: the index is a tuple or a list of d integer arrays, each of shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got <given>` |
| A2 | `t3_probe_ambient_transpose`, `t3_apply_ambient_transpose`, `dense_probe`, `dense_apply`, the reference's `_setting` | `ww` not a tuple or a list | `TypeError` | `<function>: the input jets ww are a tuple or a list of d arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` |
| A3 | `t3_probe_ambient_transpose` | the probe `c` not a tuple or a list | `TypeError` | `t3_probe_ambient_transpose: c is a tuple or a list of d arrays, one per mode; for one packed array use packing.unpack_vectors(packed, mode_sizes); got <given>` |
| A4 | `index_to_one_hot` | `len(index) != len(shape)` | `ValueError` | `index_to_one_hot: the index has one member per mode, <d>; got <n>` |
| D2 | the dense reference's `_setting` (its own statement: it imports nothing of the library) | a member of a dtype not integer, or bool; members of two shapes | `ValueError` | `the dense reference: index[<i>] is an integer array (not bool); got dtype <dtype>`; `the dense reference: index[<i>] has shape <s>, where index[0] has <s0>: one shape W, not broadcast` |
| D1 | the dense reference's `_setting` | a stacked frame (`np.ndim(D[0]) != 2`) | `ValueError` | `the dense reference has no stack C (D[0] has shape <s>): apply it to each element of the stack` |
| K1 | `packing._check_against_z`, a probe object read mode by mode (the oracle's own sums on a ragged frame) | one array | `TypeError` | `<what> of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form); for one packed array use packing.unpack_vectors(packed, mode_sizes); got one array (packed)` |
| K2 | `packing._check_against_z`, one array read whole | a tuple or a list | `TypeError` (was `ValueError`) | unchanged words: `<what> of the <kind> kind is one array, of the type of z; got a <type> of length <n>` |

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
            index:  Sequence[NDArray],          # index^d: len=d, elm_shape=W, int; a member may be an int or a list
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
        index:  typ.Sequence[NDArray],  # index^d: len=d, elm_shape=W, int; a member may be an int or a list
        shape:  typ.Sequence[int],      # the mode sizes N_i, len=d
) -> typ.Tuple[NDArray, ...]:           # e_index: V_i, len=d, elm_shape=W+(Ni,), in the default float dtype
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

## 3. The signature comment of every ragged index argument

Before, in each of `entries.py:38`, `:91`, `:117`, `:159`, `:198`, `:240` (`index: NDArray, # index^d, shape=(d,)+W,
int: the grid points`), `entries.py:64`, `:289` (`# index^d, shape=(d,)+W, int`), `tucker_tensor_train.py:3934`,
`:4043`, `:4124`, `:4199` and `manifold.py:878`, `:959` (`# index^d, shape=(d,)+W, int (a nested list is converted)`).
After, the annotation `typ.Sequence[NDArray]` (`Sequence[NDArray]` in the frontend modules, as their other arguments)
and the comment `# index^d: len=d, elm_shape=W, int; a member may be an int or a list` (with `: the grid points` kept
where it was). Each line checked within 120 columns in the build; the six of `entries.py` keep their column.

The engine's `sample` (`sampling_variables.py:1782-1784`), before:

```text
        sample:            typ.Any,                          # ww: P_in_i⊗V_i, the input jets, len=d,
                                                             #   elm_shape=F_in_i+W+(Ni,);
                                                             #   entries: index^d, shape=(d,)+W, int
```

after (the engine holds both layers until K5; the exact type written out, decision 92):

```text
        sample:            typ.Union[typ.Sequence[NDArray], NDArray],   # ww: P_in_i⊗V_i, the input jets, len=d,
                                                             #   elm_shape=F_in_i+W+(Ni,); entries: index^d, len=d,
                                                             #   elm_shape=W, int; uniform: packed, (d,)+...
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

## 5. To be written in full before the build (what changes)

- `sampling_variables` module docstring `:195` ("is the integer ``index``, ``(d,) + W``") and the parameter text
  `:1839-1840`; the example at `:1954-1961` (`index = (np.array([0, 3, 3]), np.array([1, 1, 4]), np.array([5, 0, 2]))`,
  outputs unchanged); a sentence on the ragged layout: "On a ragged frame every per-mode argument is a tuple or a list
  (one array: a ``TypeError`` naming ``tuple(index)`` or ``packing.unpack_vectors``)".
- `jets` module docstring `:57-61`, the "Checkers" bullet: "The checkers of a sample and its data are
  :py:mod:`~t3toolbox.backend.packing`'s (``check_vectors``, ``check_index``, ``check_<kind>_data``,
  ``check_<kind>_full_weight``)."
- `entries.py`: the six doctests' `index = np.array([[...], [...], [...]])` lines become tuples of three lists
  (outputs unchanged, rerun); `dense_entries`' `Parameters` and its three examples (`:334-369`); the ambient
  transpose's text.
- `manifold.py:880-890` (`T3Tangent.entries`: "``index`` is ``(d,) + W``: ``index[m]`` holds ...") and
  `entries_transpose`.
- `uniform_fitting.pack_batch` (`:66-74`): "The entries ``index`` ... are not packed" → "The entries index is packed with
  :py:func:`~t3toolbox.backend.packing.pack_index` (it has no edge, so ``N`` does not apply)"; `pack_sample` likewise.
- `packing._check_against_z`'s docstring: "(a tuple or a list of exactly ``d`` arrays, or one array along its first
  axis, of length exactly ``d``)" → "(a tuple or a list of exactly ``d`` arrays: one array is a ``TypeError``)"; it no
  longer names ``jets._check_of_type_of_z``.
- `packing`: the module docstring's "The checkers are checkers, not guarantees: no backend function calls them." and
  the eight checkers' "A checker, not a guarantee: no backend function calls it." gain "but
  :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker" (D12); line by line, no re-flow
  beyond the line that holds the change.
- `t3toolbox/fitting.py` `_is_packed`'s docstring ("its sample a supercore, not a list": entries included).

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
"at multi-indices `index`, `d` integer arrays of shape `W` (numpy's; packed `(d,) + W` on the uniform layer)"; a tuple, which for an unstacked tensor indexes its dense array the same way".

`examples/fit_hilbert_from_entries_lbfgs.py`: `sample_indices` returns `np.unravel_index(flat, shape)` (a tuple, its
docstring "the ``index`` format ``TuckerTensorTrain.entries`` / ``fitting.LeastSquaresBatch`` expect: numpy's
multi-index, ``d`` arrays of shape ``(n,)``"); `y_clean = A[index_all]`; the split
`idx_tr = tuple(i[:N_TRAIN] for i in index_all)`, `idx_va = tuple(i[N_TRAIN:] for i in index_all)`; the comment
`# (d, N_TRAIN+N_VAL)` becomes `# d arrays of (N_TRAIN+N_VAL,)`. Its printed numbers must equal the tree before K3's.
