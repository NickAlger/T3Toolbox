"""K5 part S, step 2: the data-space steps as single array operations and the shape reads off whole supercores
(K5_DESIGN_NOTE.md §3.3; build notes S-2, S-3).

- ``sampling_steps``: ``_modes`` gives a packed probe object as one entry, the whole block table with it, and a fifth
  element ``lead`` (the mode axes leading); ``_weighted_sum``, ``w_tilde_step``, ``r_block_sumsq_step`` one operation
  on it; ``w_one_hot_step`` on the uniform layout one comparison of the index against ``arange(N)``; the import of
  ``packing`` (its one use gone); the block comment and the docstrings (prose §3), the return comments (prose §1).
- ``sampling_variables``: ``_read_setting`` reads the uniform layout's sizes off the supercores' and the packed
  sample's own shapes, ``C`` passed in by ``frame_stack_shape(frame)``; ``_read_K`` and ``_check_stacks`` read each
  supercore whole, their messages naming slice 0 as today (S-2: R gives them E11's words); ``_data_space_arrays``
  gives each mode's shape (a packed array read once) and ``_check_y`` / ``_check_full_weight`` read shapes (S-3: R
  deletes the three); texts: "The stacks." (prose §3), the steps' sentence of "Junk in the padding ...", the readers'
  docstrings.

    python3 -B stepS2.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ------------------------------------------------------------------------------------------------ the steps
ST = 't3toolbox/backend/sampling_steps.py'
t = F[ST]
t = sub(t, 'import t3toolbox.backend.packing as packing\n', '', 'steps: the import of packing')
t = sub(t, '''        D:      typ.Sequence[NDArray],      # the Tucker cores, read for the mode sizes N_i and the dtype
        *,
        lens:   contractions.GroupLengths,
        order:  typ.Tuple[int, ...],        # ()
        form:   str,
        kind:   str,
) -> typ.Tuple[NDArray, ...]:               # w = e_index. len=d, elm_shape=W+(Ni,), in D's dtype
''', '''        D:      typ.Sequence[NDArray],      # the Tucker cores, read for the mode sizes N_i and the dtype
        *,
        lens:   contractions.GroupLengths,
        order:  typ.Tuple[int, ...],        # ()
        form:   str,
        kind:   str,
) -> typ.Union[typ.Tuple[NDArray, ...], NDArray]:   # w = e_index: ragged len=d, elm_shape=W+(Ni,); uniform
                                                    #   (d,)+W+(N,), in D's dtype
''', 'w_one_hot_step: its return')
t = sub(t, '''    raises an ``IndexError``, as the gather does), in the dtype of ``D`` (the result dtype, ``D`` being cast). The
    index as the engine holds it: the tuple of ``d`` members on the ragged layout, one array on the uniform one (its
    members read off it, :py:func:`~t3toolbox.backend.packing.unpack_index`). Made only when ``'w'`` is wanted:
    nothing else reads it.\'\'\'
    xnp, _, _ = get_backend(False, tree_contains_jax((index, D)))
    members = index if isinstance(index, (tuple, list)) else packing.unpack_index(index)     # uniform: (d,)+W
    vectors = jets.index_to_one_hot(members, [np.shape(B)[-1] for B in D])
    if is_ndarray(D):                                   # the uniform layout: the padded N, packed (the index is real)
        return xnp.stack([xnp.asarray(e, dtype=D.dtype) for e in vectors])
    return tuple(xnp.asarray(e, dtype=D[0].dtype) for e in vectors)
''', '''    raises an ``IndexError``, as the gather does), in the dtype of ``D`` (the result dtype, ``D`` being cast). The
    index as the engine holds it: the tuple of ``d`` members on the ragged layout
    (:py:func:`~t3toolbox.backend.jets.index_to_one_hot`), one array on the uniform one, where the vectors are one
    comparison of the index against ``arange(N)`` (the engine has checked it against the real ``N_i`` and wrapped a
    negative one), zero beyond each mode's size. Made only when ``'w'`` is wanted: nothing else reads it.\'\'\'
    xnp, _, _ = get_backend(False, tree_contains_jax((index, D)))
    if is_ndarray(D):                                   # the uniform layout: one comparison against arange(N), the
        N = np.shape(D)[-1]                             #   index real (the engine wrapped a negative one by its N_i)
        return xnp.asarray(xnp.asarray(index)[..., None] == xnp.arange(N), dtype=D.dtype)
    vectors = jets.index_to_one_hot(index, [np.shape(B)[-1] for B in D])
    return tuple(xnp.asarray(e, dtype=D[0].dtype) for e in vectors)
''', 'w_one_hot_step: the body')
t = sub(t, '''# the block weight is one number per block, on the leading axes (the mode and the jet axes). _modes gives the arrays
# of a value of the type of z, each with its block row, its full weight's array and the number of mode-edge axes
# after its stacks; _with_K places the stack of directions K in the full weight, which never carries it (the block
# weight needs no placement: K comes after W, behind its axes). Every product of a weight is jets._metric's.
''', '''# the block weight is one number per block, on the leading axes (the mode and the jet axes). _modes gives the arrays
# of a value of the type of z (one per mode of a tuple, or the one packed array whole, its mode axis leading), each
# with its block row (the whole table for a packed array), its full weight's array, the number of mode-edge axes
# after its stacks and the number of mode axes before its jets; _with_K places the stack of directions K in the full
# weight, which never carries it (the block weight needs no placement: K comes after W, behind its axes). Every
# product of a weight is jets._metric's.
''', 'the steps block comment')
t = sub(t, '''        int,                                    #   its edge axes
]]:
    \'\'\'The arrays of a value of the type of ``z`` (one per mode for probe, packed or not), each with its row of the
    block weight (``block_weight[i]`` for probe, the table for apply, the number for entries; ``None`` for ones),
    its full weight's array (``None`` for ones) and the number of mode-edge axes after its stacks.\'\'\'
    if kind == 'probe':
        return [(xnp.asarray(value[i]), None if block_weight is None else block_weight[i],
                 None if full_weight is None else full_weight[i], 1) for i in range(len(value))]
    return [(xnp.asarray(value), block_weight, full_weight, 0)]
''', '''        int,                                    #   its edge axes
        int,                                    #   the mode axes leading: 1 for a packed probe object, else 0
]]:
    \'\'\'The arrays of a value of the type of ``z`` (one per mode for probe, packed or not), each with its row of the
    block weight (``block_weight[i]`` for probe, the table for apply, the number for entries; ``None`` for ones),
    its full weight's array (``None`` for ones) and the number of mode-edge axes after its stacks. A packed probe
    object is one entry, the whole block table with it, the mode axis summed or kept by the caller: the map over the
    modes is one array operation.\'\'\'
    if kind == 'probe' and isinstance(value, (tuple, list)):     # ragged: one per mode
        return [(xnp.asarray(value[i]), None if block_weight is None else block_weight[i],
                 None if full_weight is None else full_weight[i], 1, 0) for i in range(len(value))]
    if kind == 'probe':                                 # packed: one array, its mode axis leading, the whole table
        return [(xnp.asarray(value), block_weight, full_weight, 1, 1)]
    return [(xnp.asarray(value), block_weight, full_weight, 0, 0)]
''', '_modes')
t = sub(t, '''    for array, block, full, edge in _modes(kind, value, block_weight, full_weight, xnp):
        weighted = jets._metric(array, block, full, None, xnp)
        summed = xnp.sum(array * weighted, axis=tuple(range(n_sum)) + tuple(range(array.ndim - edge, array.ndim)))
''', '''    for array, block, full, edge, lead in _modes(kind, value, block_weight, full_weight, xnp):
        weighted = jets._metric(array, block, full, None, xnp)
        summed = xnp.sum(array * weighted,
                         axis=tuple(range(lead + n_sum)) + tuple(range(array.ndim - edge, array.ndim)))
''', '_weighted_sum')
t = sub(t, '''    seed = [jets._flipped(jets._metric(array, block, full, None, xnp), lens.P)
            for array, block, full, _ in _modes(kind, r, block_weight, _with_K(full_weight, kind, lens), xnp)]
    if kind != 'probe':
        return seed[0]
    if is_ndarray(r):                                   # the uniform layout: packed in, packed out
        return xnp.stack(seed)
    return tuple(seed)
''', '''    seed = [jets._metric(array, block, full, None, xnp)[(slice(None),) * lead + (slice(None, None, -1),) * lens.P]
            for array, block, full, _, lead in _modes(kind, r, block_weight, _with_K(full_weight, kind, lens), xnp)]
    if kind != 'probe' or not isinstance(r, (tuple, list)):     # one array: apply, entries, a packed probe r
        return seed[0]
    return tuple(seed)
''', 'w_tilde_step')
t = sub(t, '''    sums = [xnp.sum(r_FWCo * jets._metric(r_FWCo, block, full, None, xnp), axis=tuple(range(m, r_FWCo.ndim)))
            for r_FWCo, block, full, _ in _modes(kind, r, block_weight, full_weight, xnp)]
    return xnp.stack(sums) if kind == 'probe' else sums[0]
''', '''    sums = [xnp.sum(r_FWCo * jets._metric(r_FWCo, block, full, None, xnp), axis=tuple(range(lead + m, r_FWCo.ndim)))
            for r_FWCo, block, full, _, lead in _modes(kind, r, block_weight, full_weight, xnp)]
    return xnp.stack(sums) if (kind == 'probe' and isinstance(r, (tuple, list))) else sums[0]
''', 'r_block_sumsq_step')
F[ST] = t

# ------------------------------------------------------------------------------------------------ the shape reads
SV = 't3toolbox/backend/sampling_variables.py'
t = F[SV]
t = sub(t, '''**The stacks.** ``W`` is read once off ``w[0]`` (after its jet axes; for entries off ``index[0]``, or the axes of a
packed ``index`` after its first), ``C`` off ``D[0]`` and ``K`` off ``V[0]`` or ``D_dot[0]``; the steps see only their
''', '''**The stacks.** ``W`` is read once off the sample (``w[0]`` after its jet axes, or the axes of a packed sample between
its jet axes and its edge; for entries off ``index[0]``, or the axes of a packed index after its first), ``C`` by
:py:func:`frame_stack_shape` and ``K`` off ``V[0]`` or ``D_dot[0]`` (off the supercore ``V`` or ``D_dot`` on the
uniform layout); the steps see only their
''', 'module docstring: the stacks')
t = sub(t, '''leading ``d``, the terms with ``over_orders='scan'``; the whole steps act on the representation they are given. On
''', '''leading ``d``, the terms with ``over_orders='scan'``; a whole step acts on one packed array at once (a map over the
modes is one array operation, the mode axis leading), and the sizes are read off the supercores' own shapes and the
packed sample's, not slice by slice. On
''', 'module docstring: the steps')

# _read_K
t = sub(t, '''        C:                typ.Tuple[int, ...],      # the stack of base points, read off the frame
) -> typ.Tuple[int, ...]:                           # K, the stack of directions; () with no direction
    \'\'\'The one stack of directions of the call, read off ``V[0]`` (or ``D_dot[0]`` with no variations); every
    ``V[i]``, ``H[i]``, ``D_dot[i]`` and ``L_dot[i]`` must have the prefix ``K + C`` and the rank of its core
''', '''        C:                typ.Tuple[int, ...],      # the stack of base points, read off the frame
        uniform:          bool = False,             # the uniform layout: each operand one supercore, read whole
) -> typ.Tuple[int, ...]:                           # K, the stack of directions; () with no direction
    \'\'\'The one stack of directions of the call, read off ``V[0]`` (or ``D_dot[0]`` with no variations; on the uniform
    layout off the supercore, read whole, its slices sharing one shape); every
    ``V[i]``, ``H[i]``, ``D_dot[i]`` and ``L_dot[i]`` must have the prefix ``K + C`` and the rank of its core
''', '_read_K: signature and docstring')
t = sub(t, '''    name0, cores0, core_ndim0 = operands[0]
    K = tuple(np.shape(cores0[0])[:max(np.ndim(cores0[0]) - core_ndim0 - len(C), 0)])
    for name, cores, core_ndim in operands:
        for i, core in enumerate(cores):
            shape = tuple(np.shape(core))
            if len(shape) != len(K) + len(C) + core_ndim or shape[:len(K) + len(C)] != K + C:
''', '''    name0, cores0, core_ndim0 = operands[0]
    shape0 = _core_shapes(cores0, uniform)[0][1]
    K = tuple(shape0[:max(len(shape0) - core_ndim0 - len(C), 0)])
    for name, cores, core_ndim in operands:
        for i, shape in _core_shapes(cores, uniform):
            if len(shape) != len(K) + len(C) + core_ndim or shape[:len(K) + len(C)] != K + C:
''', '_read_K: the body')
t = sub(t, '''def _read_K(
''', '''def _core_shapes(
        cores:    typ.Union[typ.Sequence[NDArray], NDArray],     # d cores; or a supercore, (d,)+...
        uniform:  bool,
) -> typ.List[typ.Tuple[int, typ.Tuple[int, ...]]]:             # (i, the shape of core i)
    \'\'\'The shapes of the cores of a store, a direction or the sample, for the readers and the checks: each core's on
    the ragged layout; on the uniform one the supercore read whole, once (its slices share one shape, named as slice
    0), so that no read is a slice per mode. A tuple or a list of cores is read core by core on either layout (its
    cores may differ in shape: the check then names the first bad one).\'\'\'
    if uniform and not isinstance(cores, (tuple, list)):
        return [(0, tuple(np.shape(cores))[1:])]
    return [(i, tuple(np.shape(core))) for i, core in enumerate(cores)]


def _read_K(
''', '_core_shapes')

# _read_setting
t = sub(t, '''        kind:             str,
        stores:           typ.Dict[str, typ.Sequence[NDArray]],   # D, U, L, R; or on a corewise point D, L only

        sample:           typ.Union[typ.Sequence[NDArray], NDArray],   # the input jets; or the entries kind's index,
''', '''        kind:             str,
        stores:           typ.Dict[str, typ.Sequence[NDArray]],   # D, U, L, R; or on a corewise point D, L only
        C:                typ.Tuple[int, ...],                    # the stack of base points (frame_stack_shape)

        sample:           typ.Union[typ.Sequence[NDArray], NDArray],   # the input jets; or the entries kind's index,
''', '_read_setting: C')
t = sub(t, '''    D, L = stores['D'], stores['L']
    U, R = stores.get('U', L), stores.get('R', L)       # a corewise point: one basis on each edge
    m = len(order)
    C = tuple(np.shape(D[0])[:-2])
    if kind == 'entries':                               # the grid points, len=d (ragged) or (d,)+W (uniform): no jets
        F_in = ((),) * len(D)
        W = tuple(np.shape(sample[0]) if isinstance(sample, (tuple, list)) else np.shape(sample)[1:])
    else:
        F_in, W = tuple(tuple(np.shape(w)[:m]) for w in sample), tuple(np.shape(sample[0])[m:-1])
    K = _read_K(variations, core_directions, C)
    if held_Jp is not None:                             # K + C after the jets and W, before the mode edge (probe)
        first = held_Jp[0] if kind == 'probe' else held_Jp
        shape = tuple(np.shape(first))
        held_K = shape[m + len(W):len(shape) - len(C) - (1 if kind == 'probe' else 0)]
''', '''    D, L = stores['D'], stores['L']
    U, R = stores.get('U', L), stores.get('R', L)       # a corewise point: one basis on each edge
    m = len(order)
    uniform = masks is not None
    if uniform:                                         # the supercores' and the packed sample's own shapes, d leading
        d = int(np.shape(D)[0])
        if kind == 'entries':
            F_in, W = ((),) * d, tuple(np.shape(sample)[1:])
        else:
            F_in, W = (tuple(np.shape(sample)[1:1 + m]),) * d, tuple(np.shape(sample)[1 + m:-1])
        sizes = dict(rL=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),
                     rR=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),
                     nD=(np.shape(D)[-2],) * d, nU=(np.shape(U)[-2],) * d, N=(np.shape(D)[-1],) * d)
    else:
        d = len(D)
        if kind == 'entries':                           # the grid points: no jets
            F_in, W = ((),) * d, tuple(np.shape(sample[0]))
        else:
            F_in, W = tuple(tuple(np.shape(w)[:m]) for w in sample), tuple(np.shape(sample[0])[m:-1])
        sizes = dict(rL=_bonds(L), rR=_bonds(R), nD=tuple(np.shape(B)[-2] for B in D),
                     nU=tuple(np.shape(G)[-2] for G in U), N=tuple(np.shape(B)[-1] for B in D))
    K = _read_K(variations, core_directions, C, uniform)
    if held_Jp is not None:                             # K + C after the jets and W, before the mode edge (probe)
        ragged = isinstance(held_Jp, (tuple, list))
        shape = tuple(np.shape(held_Jp[0] if kind == 'probe' and ragged else held_Jp))
        lead = 1 if kind == 'probe' and not ragged else 0           # packed: its mode axis first, read whole
        held_K = shape[lead + m + len(W):len(shape) - len(C) - (1 if kind == 'probe' else 0)]
''', '_read_setting: the body')
t = sub(t, '''    return _Setting(
        d=len(D), order=order, box=tuple(n + 1 for n in order),
        F_in=F_in, W=W, C=C,
        sizes=dict(rL=_bonds(L), rR=_bonds(R), nD=tuple(np.shape(B)[-2] for B in D),
                   nU=tuple(np.shape(G)[-2] for G in U), N=tuple(np.shape(B)[-1] for B in D)),
        K=() if K is None else K,''', '''    return _Setting(
        d=d, order=order, box=tuple(n + 1 for n in order),
        F_in=F_in, W=W, C=C,
        sizes=sizes,
        K=() if K is None else K,''', '_read_setting: the setting')

# _check_stacks
t = sub(t, '''    \'\'\'The stacks ``W`` and ``C`` are read once, ``W`` from ``w[0]`` and ``C`` from ``D[0]``; every other operand that
    carries one must have exactly it''', '''    \'\'\'The stacks ``W`` and ``C`` are read once, ``W`` off the sample and ``C`` by :py:func:`frame_stack_shape` (on
    the uniform layout each supercore and the packed sample read whole, once); every other operand that
    carries one must have exactly it''', '_check_stacks: docstring')
t = sub(t, '''    C, W, m = setting.C, setting.W, len(setting.order)
    core_ndim = {'D': 2, 'U': 3, 'L': 3, 'R': 3}
''', '''    C, W, m = setting.C, setting.W, len(setting.order)
    uniform = setting.masks is not None
    core_ndim = {'D': 2, 'U': 3, 'L': 3, 'R': 3}
''', '_check_stacks: uniform')
t = sub(t, '''    for name, cores, ndim in operands:
        for i, core in enumerate(cores):
            shape = tuple(np.shape(core))
            if len(shape) != len(C) + ndim or shape[:len(C)] != C:''', '''    for name, cores, ndim in operands:
        for i, shape in _core_shapes(cores, uniform):
            if len(shape) != len(C) + ndim or shape[:len(C)] != C:''', '_check_stacks: the stores')
t = sub(t, '''        for i, core in enumerate(cores):
            expected = trailing[name](i)
            shape = tuple(np.shape(core))
            if shape[len(shape) - len(expected):] != expected:''', '''        for i, shape in _core_shapes(cores, uniform):
            expected = trailing[name](i)
            if shape[len(shape) - len(expected):] != expected:''', '_check_stacks: the directions')
t = sub(t, '''        for i, w in enumerate(sample):
            shape = tuple(np.shape(w))
            if len(shape) != m + len(W) + 1 or shape[m:-1] != W:''', '''        for i, shape in _core_shapes(sample, uniform):
            if len(shape) != m + len(W) + 1 or shape[m:-1] != W:''', '_check_stacks: the sample')

# _data_space_arrays: shapes, a packed array read once
t = sub(t, '''        edges:    typ.Tuple[int, ...],      # probe: the mode edge of each array, N_i (ragged) or the padded N (packed)
) -> typ.List[typ.Tuple[typ.Optional[int], NDArray, typ.Tuple[int, ...]]]:  # (mode or None, array, z's shape there)
    \'\'\'The arrays of a data-space object (``y``, the full weight) and the shape each must have: for probe exactly
''', '''        edges:    typ.Tuple[int, ...],      # probe: the mode edge of each array, N_i (ragged) or the padded N (packed)
) -> typ.List[typ.Tuple[                    # one per array:
        typ.Optional[int],                  #   its mode, or None
        typ.Tuple[int, ...],                #   its shape (of a packed array, its mode's: read whole, once)
        typ.Tuple[int, ...],                #   z's shape there
]]:
    \'\'\'The shapes of the arrays of a data-space object (``y``, the full weight) and the shape each must have: for
    probe exactly
''', '_data_space_arrays: signature')
t = sub(t, '''        return [(None, value, body)]
    count = len(value) if isinstance(value, (tuple, list)) else (np.shape(value)[0] if np.ndim(value) else 0)
''', '''        return [(None, tuple(np.shape(value)), body)]
    ragged = isinstance(value, (tuple, list))
    count = len(value) if ragged else (np.shape(value)[0] if np.ndim(value) else 0)
''', '_data_space_arrays: apply, entries')
t = sub(t, '''    return [(i, value[i], body + (int(edges[i]),)) for i in range(setting.d)]
''', '''    return [(i, tuple(np.shape(value[i])) if ragged else tuple(np.shape(value))[1:], body + (int(edges[i]),))
            for i in range(setting.d)]
''', '_data_space_arrays: probe')
t = sub(t, '''    for i, array, shape in arrays:
        got = tuple(np.shape(array))
        if len(got) != len(shape) or''', '''    for i, got, shape in arrays:
        if len(got) != len(shape) or''', '_check_y, _check_full_weight: the shapes', count=2)
t = sub(t, '''    patterns = [tuple(np.shape(array)[k] for k in loose) for _, array, _ in arrays]
''', '''    patterns = [tuple(got[k] for k in loose) for _, got, _ in arrays]
''', '_check_*: the patterns', count=2)

# the engine: C by frame_stack_shape
t = sub(t, '''    setting = _read_setting(kind, stores, sample, order, variations, graph, core_directions,
                            keep_W=not sum_over_samples, masks=masks, held_Jp=held_Jp)
''', '''    setting = _read_setting(kind, stores, frame_stack_shape(frame), sample, order, variations, graph,
                            core_directions, keep_W=not sum_over_samples, masks=masks, held_Jp=held_Jp)
''', 'the engine: _read_setting')
F[SV] = t

F.write()
