#!/usr/bin/env python3
"""K5's measuring prototype (plan phase): the central changes of K5 on a scratch copy, so that what breaks is recorded
by a run. Not the build: messages are close to the design's, texts (docstrings) are not touched.

    python3 proto_edit.py TREE      (TREE: `git archive HEAD t3toolbox tests examples docs pyproject.toml README.md`)

Each replacement is asserted to apply exactly once.
"""
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1])


def edit(rel, old, new, count=1):
    path = ROOT / rel
    text = path.read_text()
    n = text.count(old)
    if n != count:
        raise SystemExit('%s: expected %d occurrence(s), found %d of:\n%s' % (rel, count, n, old))
    path.write_text(text.replace(old, new))


SV = 't3toolbox/backend/sampling_variables.py'

# --- the engine: no import of ut3_operations
edit(SV, 'import t3toolbox.backend.ut3_operations as ut3_operations\n', '')

# --- _masked: by selection (one helper, one behaviour), the zero of x's dtype, on x's own backend
edit(SV, '''        total = mask if total is None else total * mask
    return x * total
''', '''        mask = np.asarray(mask, dtype=bool)
        total = mask if total is None else (total & mask)
    xnp, _, _ = get_backend(False, is_jax_ndarray(x))
    x = xnp.asarray(x)
    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))
''')

# --- _read_K: on the uniform layout from the supercores' own shapes
edit(SV, '''    name0, cores0, core_ndim0 = operands[0]
    K = tuple(np.shape(cores0[0])[:max(np.ndim(cores0[0]) - core_ndim0 - len(C), 0)])
    for name, cores, core_ndim in operands:''', '''    name0, cores0, core_ndim0 = operands[0]
    if uniform:                                         # supercores: (d,) + K + C + core, read whole
        K = tuple(np.shape(cores0)[1:max(np.ndim(cores0) - core_ndim0 - len(C), 1)])
        for name, cores, core_ndim in operands:
            if not is_ndarray(cores):
                raise TypeError('sampling_variables: on a uniform frame %s is one supercore, (d,) + K + C + its core '
                                'axes; got %s' % (name, packing._given(cores)))
            shape = tuple(np.shape(cores))
            if len(shape) != 1 + len(K) + len(C) + core_ndim or shape[1:1 + len(K) + len(C)] != K + C:
                raise ValueError('sampling_variables: the directions must share one stack of directions K and the '
                                 "frame's stack C: %s has shape %s, where %s gives K = %s and the frame C = %s, so "
                                 '(d,) + K + C + (the %d axes of the core) is expected'
                                 % (name, shape, name0, K, C, core_ndim))
        return K
    K = tuple(np.shape(cores0[0])[:max(np.ndim(cores0[0]) - core_ndim0 - len(C), 0)])
    for name, cores, core_ndim in operands:''')
edit(SV, '''        C:                typ.Tuple[int, ...],      # the stack of base points, read off the frame
) -> typ.Tuple[int, ...]:                           # K, the stack of directions; () with no direction''',
     '''        C:                typ.Tuple[int, ...],      # the stack of base points, read off the frame
        uniform:          bool = False,
) -> typ.Tuple[int, ...]:                           # K, the stack of directions; () with no direction''')

# --- _read_setting: the uniform layout's shapes from the supercores' own shapes
edit(SV, '''    D, L = stores['D'], stores['L']
    U, R = stores.get('U', L), stores.get('R', L)       # a corewise point: one basis on each edge
    m = len(order)
    C = tuple(np.shape(D[0])[:-2])''', '''    D, L = stores['D'], stores['L']
    U, R = stores.get('U', L), stores.get('R', L)       # a corewise point: one basis on each edge
    m = len(order)
    if masks is not None:                               # uniform: the supercores' own shapes, d leading
        d = int(np.shape(D)[0])
        C = tuple(np.shape(D)[1:-2])
        if kind == 'entries':
            F_in, W = ((),) * d, tuple(np.shape(sample)[1:])
        else:
            F_in, W = (tuple(np.shape(sample)[1:1 + m]),) * d, tuple(np.shape(sample)[1 + m:-1])
        K = _read_K(variations, core_directions, C, uniform=True)
        if held_Jp is not None:
            shape = tuple(np.shape(held_Jp))[1 if kind == 'probe' else 0:]
            held_K = shape[m + len(W):len(shape) - len(C) - (1 if kind == 'probe' else 0)]
            if K is None:
                K = held_K
            elif held_K != K:
                raise ValueError('sampling_variables: the held Jp has the stack of directions K = %s, where the '
                                 'directions give K = %s' % (held_K, K))
        sizes = dict(rL=(np.shape(L)[-3],) * d + (np.shape(L)[-1],), rR=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),
                     nD=(np.shape(D)[-2],) * d, nU=(np.shape(U)[-2],) * d, N=(np.shape(D)[-1],) * d)
        return _Setting(
            d=d, order=order, box=tuple(n + 1 for n in order), F_in=F_in, W=W, C=C, sizes=sizes,
            K=() if K is None else K, with_K=frozenset(rule.name for rule in graph if rule.carries_K),
            kind=kind, keep_W=keep_W, masks=masks)
    C = tuple(np.shape(D[0])[:-2])''')

# --- _check_stacks: the uniform layout's checks on whole supercores
edit(SV, '''    C, W, m = setting.C, setting.W, len(setting.order)
    core_ndim = {'D': 2, 'U': 3, 'L': 3, 'R': 3}
    operands = [(name, cores, core_ndim[name]) for name, cores in stores.items()]
    if Vc is not None:
        operands.append(('Vc', Vc, 2))
''', '''    C, W, m = setting.C, setting.W, len(setting.order)
    core_ndim = {'D': 2, 'U': 3, 'L': 3, 'R': 3}
    operands = [(name, cores, core_ndim[name]) for name, cores in stores.items()]
    if Vc is not None:
        operands.append(('Vc', Vc, 2))
    if setting.masks is not None:                       # uniform: whole supercores, d leading
        d, sizes = setting.d, setting.sizes
        for name, sc, ndim in operands:
            shape = tuple(np.shape(sc))
            if len(shape) != 1 + len(C) + ndim or shape[0] != d or shape[1:1 + len(C)] != C:
                raise ValueError("sampling_variables: every supercore must have the frame's d and its stack C, read "
                                 'off D: %s has shape %s, where d = %d and C = %s, so (d,) + C + (the %d axes of the '
                                 'core) is expected' % (name, shape, d, C, ndim))
        trailing = {'V': (sizes['nU'][0], sizes['N'][0]), 'Vc': (sizes['nU'][0], sizes['N'][0]),
                    'H': (sizes['rL'][0], sizes['nD'][0], sizes['rR'][0]),
                    'D_dot': (sizes['nD'][0], sizes['N'][0]), 'L_dot': (sizes['rL'][0], sizes['nD'][0], sizes['rL'][0])}
        directions = [('Vc', Vc)] if Vc is not None else []
        if variations is not None:
            directions += [('V', variations[0]), ('H', variations[1])]
        if core_directions is not None:
            directions += [('D_dot', core_directions[0]), ('L_dot', core_directions[1])]
        for name, sc in directions:
            shape, expected = tuple(np.shape(sc)), trailing[name]
            if shape[0] != d or shape[len(shape) - len(expected):] != expected:
                raise ValueError('sampling_variables: every direction must have the frame\\'s d and core sizes: %s has '
                                 'shape %s, where d = %d and the stores give the core axes %s'
                                 % (name, shape, d, expected))
        for family, mask in setting.masks.items():
            if family != 'N' and tuple(np.shape(mask)[1:-1]) != C:
                raise ValueError('sampling_variables: every mask must have the stack C of the frame: the %s mask has '
                                 'shape %s, where C = %s' % (family, np.shape(mask), C))
        if setting.kind != 'entries':
            N = sizes['N'][0]
            if np.shape(sample)[0] != d or np.shape(sample)[-1] != N:
                raise ValueError("sampling_variables: the packed sample must have the frame's d and N: it has shape "
                                 '%s, where d = %d and N = %d' % (np.shape(sample), d, N))
        return
''')

# --- _check_form: a sequence where one array is due is the container's TypeError
edit(SV, '''    if all(isinstance(n, int) for n in expected):
        if isinstance(value, (tuple, list)) or tuple(np.shape(value)) != expected:''', '''    if all(isinstance(n, int) for n in expected):
        if isinstance(value, (tuple, list)):
            raise TypeError('sampling_variables: the held %s is one array of shape %s; got a %s%s'
                            % (where, expected, type(value).__name__,
                               ' (ragged): pack it with packing.pack_vectors(%s, N=%d)' % (where, expected[-1])
                               if per == 'mode' else ''))
        if tuple(np.shape(value)) != expected:''')

# --- the uniform entry: packed only, refused on entry
edit(SV, '''    elif kind == 'entries':                             # the index's length d: what the engine reads the sample by
        if np.ndim(sample) < 1 or np.shape(sample)[0] != d:''', '''    else:                                               # the uniform layout takes packed only, refused on entry
        _require_uniform_engine_arguments(kind, frame, sample, order, y, full_weight, Vc, held)
    if uniform and kind == 'entries':                   # the index's length d: what the engine reads the sample by
        if np.ndim(sample) < 1 or np.shape(sample)[0] != d:''')
edit(SV, '''        if kind == 'entries':
            sample = _uniform_index(sample, shape)
        else:
            sample = ut3_operations.pack_if_ragged(sample, N, len_P=len(order))
''', '''        if kind == 'entries':
            sample = _uniform_index(sample, shape)
''')
edit(SV, '''            if not uniform:
                edges = setting.sizes['N']
            elif isinstance(given, (tuple, list)):
                edges = tuple(frame[-2])                # the real mode sizes
            else:
                edges = (np.shape(frame[0])[-1],) * setting.d''', '''            edges = setting.sizes['N']                  # ragged N_i; uniform the padded N''')
edit(SV, '''    if uniform and kind == 'probe':                     # y and the full weight packed, once checked (their modes agree)
        y = None if y is None else ut3_operations.pack_if_ragged(y, N)
        full_weight = None if full_weight is None else ut3_operations.pack_if_ragged(full_weight, N)
''', '')

# --- select once, before the cast
edit(SV, '''    values = {name: _cast(inputs[name], dtype, xnp) for name in floating}''', '''    if uniform:                                         # select once, before the cast: every input by the object it
        for name in floating:                           # is defined at, a held variable by its table
            if name in ('y', 'full_weight') and kind != 'probe':     # apply's and entries' have no N edge
                continue
            if inputs[name] is None:
                continue                                # None is ones (a weight)
            if name in _UNIFORM_MASKS:
                inputs[name] = _masked(inputs[name], _UNIFORM_MASKS[name], masks)
        for name in held_counted:
            held_values[name] = _mask_variable(name, held_values[name], setting)
    values = {name: _cast(inputs[name], dtype, xnp) for name in floating}''')
edit(SV, '''    if uniform:                                         # mask once: every input by the object it is defined at,
        for name in floating:                           # a held variable by its table (padding is not a value)
            if name in ('y', 'full_weight') and kind != 'probe':     # apply's and entries' have no N edge
                continue
            if name == 'full_weight' and values[name] is None:
                continue                                # None is ones; the full weight always (its edge is N), the
                                                        # block weight never (no edge: no entry in _UNIFORM_MASKS)
            if name in _UNIFORM_MASKS:
                values[name] = _masked(values[name], _UNIFORM_MASKS[name], masks)
        for name in held_counted:
            values[name] = _mask_variable(name, values[name], setting)
''', '')

# --- the exit: every output, the 'w' echo included
edit(SV, '''        out = tuple(value if (name == 'w' and w_given) else _mask_variable(name, value, setting)
                    for name, value in zip(want, out))''', '''        out = tuple(_masked(value, _UNIFORM_MASKS['w'], masks) if (name == 'w' and w_given)
                    else _mask_variable(name, value, setting) for name, value in zip(want, out))''')

# --- the refusals of the uniform entry (one private reader)
edit(SV, '''def sampling_variables(
        kind:              str,''', '''def _require_uniform_engine_arguments(kind, frame, sample, order, y, full_weight, Vc, held):
    \'\'\'The uniform layout takes the packed form only (prototype).\'\'\'
    d, N = int(np.shape(frame[0])[0]), int(np.shape(frame[0])[-1])
    if packing._form(sample) != 'packed':
        if kind == 'entries':
            raise TypeError("sampling_variables: on a uniform frame the entries index is one integer array of shape "
                            "(d,)+W; got %s; pack numpy's multi-index with packing.pack_index(index)"
                            % packing._given(sample))
        raise TypeError('sampling_variables: on a uniform frame the input jets are one packed array (d,)+F_in+W+(N,); '
                        'got %s; pack them with packing.pack_vectors(ww, N=%d%s)'
                        % (packing._given(sample), N, ', len_P=%d' % len(order) if order else ''))
    if kind == 'probe':
        for what, given in (('y', y), ('the full weight', full_weight)):
            if given is not None and packing._form(given) != 'packed':
                raise TypeError('sampling_variables: on a uniform frame %s of the probe kind is one packed array '
                                '(d,)+F+W+C+(N,); got %s; pack it with packing.pack_vectors(%s, N=%d)'
                                % (what, packing._given(given), 'y' if what == 'y' else 'full_weight', N))
        for name in (() if held is None else held.keys()):
            if _per(name, kind) == 'mode' and packing._form(held[name]) != 'packed':
                raise TypeError('sampling_variables: on a uniform frame the held %s (the c of a transpose, the r of a '
                                'Hessian) is one packed array (d,)+...+(N,); got %s; pack it with '
                                'packing.pack_vectors(%s, N=%d)' % (name, packing._given(held[name]), name, N))
    if Vc is not None and not is_ndarray(Vc):
        raise TypeError('sampling_variables: on a uniform frame Vc is one supercore (d,)+C+(nU,N); got %s'
                        % packing._given(Vc))


def sampling_variables(
        kind:              str,''')

# --- the data-space steps: one operation on a packed array
ST = 't3toolbox/backend/sampling_steps.py'
edit(ST, '''    if kind == 'probe':
        return [(xnp.asarray(value[i]), None if block_weight is None else block_weight[i],
                 None if full_weight is None else full_weight[i], 1) for i in range(len(value))]
    return [(xnp.asarray(value), block_weight, full_weight, 0)]''', '''    if kind == 'probe' and not is_ndarray(value):      # ragged: one per mode
        return [(xnp.asarray(value[i]), None if block_weight is None else block_weight[i],
                 None if full_weight is None else full_weight[i], 1, 0) for i in range(len(value))]
    if kind == 'probe':                                 # packed: one array, the mode axis leading, the whole table
        return [(xnp.asarray(value), block_weight, full_weight, 1, 1)]
    return [(xnp.asarray(value), block_weight, full_weight, 0, 0)]''')
edit(ST, '''    for array, block, full, edge in _modes(kind, value, block_weight, full_weight, xnp):
        weighted = jets._metric(array, block, full, None, xnp)
        summed = xnp.sum(array * weighted, axis=tuple(range(n_sum)) + tuple(range(array.ndim - edge, array.ndim)))''',
     '''    for array, block, full, edge, lead in _modes(kind, value, block_weight, full_weight, xnp):
        weighted = jets._metric(array, block, full, None, xnp)
        summed = xnp.sum(array * weighted, axis=tuple(range(lead + n_sum)) + tuple(range(array.ndim - edge, array.ndim)))''')
edit(ST, '''    seed = [jets._flipped(jets._metric(array, block, full, None, xnp), lens.P)
            for array, block, full, _ in _modes(kind, r, block_weight, _with_K(full_weight, kind, lens), xnp)]
    if kind != 'probe':
        return seed[0]
    if is_ndarray(r):                                   # the uniform layout: packed in, packed out
        return xnp.stack(seed)
    return tuple(seed)''', '''    seed = [jets._metric(array, block, full, None, xnp)[(slice(None),) * lead + (slice(None, None, -1),) * lens.P]
            for array, block, full, _, lead in _modes(kind, r, block_weight, _with_K(full_weight, kind, lens), xnp)]
    if kind != 'probe' or is_ndarray(r):                # one array: apply, entries, a packed probe r
        return seed[0]
    return tuple(seed)''')
edit(ST, '''    sums = [xnp.sum(r_FWCo * jets._metric(r_FWCo, block, full, None, xnp), axis=tuple(range(m, r_FWCo.ndim)))
            for r_FWCo, block, full, _ in _modes(kind, r, block_weight, full_weight, xnp)]
    return xnp.stack(sums) if kind == 'probe' else sums[0]''', '''    sums = [xnp.sum(r_FWCo * jets._metric(r_FWCo, block, full, None, xnp), axis=tuple(range(lead + m, r_FWCo.ndim)))
            for r_FWCo, block, full, _, lead in _modes(kind, r, block_weight, full_weight, xnp)]
    return xnp.stack(sums) if (kind == 'probe' and not is_ndarray(r)) else sums[0]''')
edit(ST, '''    xnp, _, _ = get_backend(False, tree_contains_jax((index, D)))
    members = index if isinstance(index, (tuple, list)) else packing.unpack_index(index)     # uniform: (d,)+W
    vectors = jets.index_to_one_hot(members, [np.shape(B)[-1] for B in D])
    if is_ndarray(D):                                   # the uniform layout: the padded N, packed (the index is real)
        return xnp.stack([xnp.asarray(e, dtype=D.dtype) for e in vectors])
    return tuple(xnp.asarray(e, dtype=D[0].dtype) for e in vectors)''', '''    xnp, _, _ = get_backend(False, tree_contains_jax((index, D)))
    if is_ndarray(D):                                   # the uniform layout: one comparison against arange(N)
        N = np.shape(D)[-1]                             #   (the engine wrapped a negative index by its real N_i)
        return xnp.asarray(xnp.asarray(index)[..., None] == xnp.arange(N), dtype=D.dtype)
    vectors = jets.index_to_one_hot(index, [np.shape(B)[-1] for B in D])
    return tuple(xnp.asarray(e, dtype=D[0].dtype) for e in vectors)''')

# --- the twins: packed only, the layer fixed, no mirror
U3 = 't3toolbox/backend/ut3_sampling.py'
edit(U3, 'import t3toolbox.backend.ut3_operations as ut3_operations\n', '')
edit(U3, '''Vectors = typ.Union[typ.Sequence[NDArray], NDArray]   # one vector per mode: ragged, len=d; or packed, (d,)+...+(N,)
''', '')
edit(U3, 'Vectors', 'NDArray', count=12)
for fn, twin in (('ut3_entries', 'entries.t3_entries'), ('ut3_apply', 'apply.t3_apply'),
                 ('ut3_apply_corewise_tangent', 'apply.t3_apply_corewise_tangent'),
                 ('ut3_apply_corewise_transpose', 'apply.t3_apply_corewise_transpose'),
                 ('ut3_entries_corewise_tangent', 'entries.t3_entries_corewise_tangent'),
                 ('ut3_entries_corewise_transpose', 'entries.t3_entries_corewise_transpose'),
                 ('ut3_probe_corewise_hessian', 'probing.t3_probe_corewise_hessian'),
                 ('ut3_apply_corewise_hessian', 'apply.t3_apply_corewise_hessian'),
                 ('ut3_entries_corewise_hessian', 'entries.t3_entries_corewise_hessian'),
                 ('ut3_probe_corewise_transpose', 'probing.t3_probe_corewise_transpose')):
    text = (ROOT / U3).read_text()
    start = text.index('def %s(' % fn)
    body = text.index('    """', start)
    end = text.index('"""', text.index('"""', body) + 3) + 3
    text = text[:end] + "\n    sampling_variables._require_layout(x, 'uniform', '%s', '%s')" % (fn, twin) + text[end:]
    (ROOT / U3).write_text(text)
edit(U3, '''    ragged_in = not ut3_operations.is_packed(ww)
    (z,) = sampling_variables.sampling_variables('probe', x, ww, ('z',), order=order)
    return ut3_operations.unpack_vectors(z, x[2]) if ragged_in else z''', '''    sampling_variables._require_layout(x, 'uniform', 'ut3_probe', 'probing.t3_probe')
    (z,) = sampling_variables.sampling_variables('probe', x, ww, ('z',), order=order)
    return z''')
edit(U3, '''    ragged_in = not ut3_operations.is_packed(ww)
    (Jp,) = sampling_variables.sampling_variables('probe', x, ww, ('Jp',), order=order,
                                                   core_directions=core_directions)
    return ut3_operations.unpack_vectors(Jp, x[2]) if ragged_in else Jp''', '''    sampling_variables._require_layout(x, 'uniform', 'ut3_probe_corewise_tangent',
                                       'probing.t3_probe_corewise_tangent')
    (Jp,) = sampling_variables.sampling_variables('probe', x, ww, ('Jp',), order=order,
                                                   core_directions=core_directions)
    return Jp''')
edit(U3, 'HeldVariables(Jp=ut3_operations.pack_if_ragged(c, x[0].shape[-1]))', 'HeldVariables(Jp=c)')
edit(U3, 'HeldVariables(r=ut3_operations.pack_if_ragged(c, x[0].shape[-1]))', 'HeldVariables(r=c)')

UV = 't3toolbox/backend/utv_sampling.py'
edit(UV, 'import t3toolbox.backend.ut3_operations as ut3_operations\n', '')
edit(UV, '''Vectors = typ.Union[typ.Sequence[NDArray], NDArray]   # one vector per mode: ragged, len=d; or packed, (d,)+...+(N,)
''', '')
edit(UV, 'Vectors', 'NDArray', count=6)
edit(UV, '''    ragged_in = not ut3_operations.is_packed(ww)
    (Jp,) = sampling_variables.sampling_variables('probe', frame, ww, ('Jp',), order=order,
                                                   variations=tuple(variations[:2]))
    return ut3_operations.unpack_vectors(Jp, frame[4]) if ragged_in else Jp''', '''    sampling_variables._require_layout(frame, 'uniform', 'utv_probe', 'probing.tv_probe')
    (Jp,) = sampling_variables.sampling_variables('probe', frame, ww, ('Jp',), order=order,
                                                   variations=tuple(variations[:2]))
    return Jp''')
edit(UV, 'HeldVariables(Jp=ut3_operations.pack_if_ragged(c, frame[0].shape[-1]))', 'HeldVariables(Jp=c)')
for fn, twin in (('utv_apply', 'apply.tv_apply'), ('utv_entries', 'entries.tv_entries'),
                 ('utv_probe_transpose', 'probing.tv_probe_transpose'),
                 ('utv_apply_transpose', 'apply.tv_apply_transpose'),
                 ('utv_entries_transpose', 'entries.tv_entries_transpose')):
    text = (ROOT / UV).read_text()
    start = text.index('def %s(' % fn)
    body = text.index('    """', start)
    end = text.index('"""', text.index('"""', body) + 3) + 3
    text = text[:end] + "\n    sampling_variables._require_layout(frame, 'uniform', '%s', '%s')" % (fn, twin) + text[end:]
    (ROOT / UV).write_text(text)

# --- ut3_operations: is_packed, pack_if_ragged and the re-export go
UO = 't3toolbox/backend/ut3_operations.py'
edit(UO, 'from t3toolbox.backend.packing import pack_vectors, unpack_vectors        # re-exported (__all__)\n', '')
edit(UO, '''    'pack_vectors',
    'unpack_vectors',
    'is_packed',
    'pack_if_ragged',
''', '')
text = (ROOT / UO).read_text()
start, end = text.index('def is_packed('), text.index('def ut3_unstack(')
(ROOT / UO).write_text(text[:start] + text[end:])

# --- the translation (P17's): repointed to packing
OP = 't3toolbox/optimizers.py'
edit(OP, 'ut3_operations.unpack_vectors(', 'packing.unpack_vectors(', count=3)
text = (ROOT / OP).read_text()
if 'import t3toolbox.backend.packing as packing' not in text and 'from t3toolbox.backend import packing' not in text:
    text = text.replace('import t3toolbox.backend.ut3_operations as ut3_operations\n',
                        'import t3toolbox.backend.ut3_operations as ut3_operations\nimport t3toolbox.backend.packing as packing\n', 1)
    (ROOT / OP).write_text(text)

# --- uniform_fitting: pack_sample goes; pack_batch packs ragged members (the packers, no pack_if_ragged)
UF = 't3toolbox/backend/uniform_fitting.py'
edit(UF, '''    'pack_sample',
''', '')
text = (ROOT / UF).read_text()
start, end = text.index('def pack_sample('), text.index('def pack_batch(')
(ROOT / UF).write_text(text[:start] + text[end:])
edit(UF, '''        return dc.replace(batch, sample=pack_sample(kind, order, batch.sample, N))''',
     '''        return dc.replace(batch, sample=packing.pack_index(batch.sample))''')
edit(UF, '''    sample = pack_sample(kind, order, batch.sample, N)''', '''    sample = packing.pack_vectors(batch.sample, N, len_P=len(order))''')
edit(UF, '''    y = None if batch.y is None else ut3_operations.pack_if_ragged(batch.y, N)
    full = None if batch.full_weight is None else ut3_operations.pack_if_ragged(batch.full_weight, N)''',
     '''    y = None if batch.y is None else packing.pack_vectors(batch.y, N)
    full = None if batch.full_weight is None else packing.pack_vectors(batch.full_weight, N)''')

# --- the oracle's sums: packed only on a uniform frame
FI = 't3toolbox/backend/fitting.py'
edit(FI, '''    for value, size_one, what in ((y, ('C',), 'the data y'), (full, ('W', 'C'), 'the full weight')):
        ragged = isinstance(value, (tuple, list))           # check, then pack: a ragged object against its N_i
        _check_data_space(kind, value, per_mode if ragged else packed, m if ragged else 1 + m, size_one, what,
                            len(W), len(C), describe)
    y = _selected(ut3_operations.pack_if_ragged(y, N), mode_sizes, xnp)              # then mask, by selection
    full = None if full is None else _selected(ut3_operations.pack_if_ragged(full, N), mode_sizes, xnp)''',
     '''    for value, size_one, what in ((y, ('C',), 'the data y'), (full, ('W', 'C'), 'the full weight')):
        if value is not None and packing._form(value) != 'packed':
            raise TypeError('LeastSquaresOracle.query: on a uniform frame %s of the probe kind is one packed array '
                            '(d,)+F+W+C+(N,); got %s; pack it with packing.pack_vectors(..., N=%d)'
                            % (what, packing._given(value), N))
        _check_data_space(kind, value, packed, 1 + m, size_one, what, len(W), len(C), describe)
    y = _selected(y, mode_sizes, xnp)                                               # then mask, by selection
    full = None if full is None else _selected(full, mode_sizes, xnp)''')
edit(FI, 'import t3toolbox.backend.ut3_operations as ut3_operations\n', '')

# --- ut3_unscale_coordinates: packed scales, selected; the output selected with the masks it holds
DP = 't3toolbox/backend/data_preparation.py'
edit(DP, '''    scales_dN = ut3_operations.pack_if_ragged(scales, N)
    dtype = _lowest_precision_dtype(xnp, tucker_supercore, scales_dN)
    mode_mask_dN = np.arange(N)[None, :] < np.asarray(shape)[:, None]                   # host: the real coordinates
    scales_dN = xnp.asarray(scales_dN, dtype=dtype) * mode_mask_dN                      # zero beyond each Ni
    scales_dCnN = scales_dN.reshape((d,) + (1,) * (tucker_supercore.ndim - 2) + (N,))
    return xnp.asarray(tucker_supercore, dtype=dtype) * scales_dCnN, tt_supercore, shape, masks''', '''    if not is_ndarray(scales):
        raise TypeError('ut3_unscale_coordinates: scales is one packed array of shape (d, N); got %s; pack it with '
                        'packing.pack_vectors(scales, N=%d)' % (packing._given(scales), N))
    if tuple(np.shape(scales)) != (d, N):
        raise ValueError('ut3_unscale_coordinates: scales has shape %s; one scale per coordinate, packed (d, N) = %s'
                         % (tuple(np.shape(scales)), (d, N)))
    mode_mask_dN = np.arange(N)[None, :] < np.asarray(shape)[:, None]                   # host: the real coordinates
    snp, _, _ = get_backend(False, is_jax_ndarray(scales))
    scales_dN = snp.where(mode_mask_dN, scales, snp.zeros((), dtype=scales.dtype))      # selected, before the cast
    dtype = _lowest_precision_dtype(xnp, tucker_supercore, scales_dN)
    tucker_mask = np.asarray(masks[0], dtype=bool)[..., :, None] & mode_mask_dN.reshape(
        (d,) + (1,) * (tucker_supercore.ndim - 2) + (N,))                               # rank and mode: (d,)+C+(n,N)
    bnp, _, _ = get_backend(False, is_jax_ndarray(tucker_supercore))
    B = bnp.where(tucker_mask, tucker_supercore, bnp.zeros((), dtype=tucker_supercore.dtype))
    scales_dCnN = xnp.asarray(scales_dN, dtype=dtype).reshape((d,) + (1,) * (tucker_supercore.ndim - 2) + (N,))
    return xnp.asarray(B, dtype=dtype) * scales_dCnN, tt_supercore, shape, masks''')
edit(DP, 'import t3toolbox.backend.ut3_operations as ut3_operations\n',
     'import t3toolbox.backend.packing as packing\n' if 'import t3toolbox.backend.packing as packing' not in
     (ROOT / DP).read_text() else '')
print('proto_edit: done')
