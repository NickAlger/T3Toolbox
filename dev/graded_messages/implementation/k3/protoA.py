#!/usr/bin/env python3
"""Part A's text prototype: run AFTER k3/proto_edit.py and k3/proto_edit_r1.py on the same TREE. Brings the measuring
prototype to the design of part A where a text or an attack reads it: the real messages of prose §0 (C1, C2, E1 to E5,
L1, A1 to A6, R0, D1 to D3), the index kept a tuple in the engine (D2), the count checked before the members on every
path (decision 100, F1), the entries ambient transpose's count against len(shape) (F2), the batch's take reading xnp
off the members' leaves (round 2, minor 1), w_one_hot_step taking both forms. NOT the build.

    python3 protoA.py TREE
"""
import os
import re
import sys

T = os.path.abspath(sys.argv[1])


def sub(rel, old, new, count=1):
    path = os.path.join(T, rel)
    s = open(path).read()
    n = s.count(old)
    if n != count:
        raise SystemExit('%s: %r found %d times, expected %d' % (rel, old[:80], n, count))
    open(path, 'w').write(s.replace(old, new))


PK, SV, SS = 't3toolbox/backend/packing.py', 't3toolbox/backend/sampling_variables.py', 't3toolbox/backend/sampling_steps.py'
JE, EN, FI = 't3toolbox/backend/jets.py', 't3toolbox/backend/entries.py', 't3toolbox/backend/fitting.py'
SD = 't3toolbox/backend/sampling_definitions.py'

UNPACK = '; for one packed array use packing.unpack_vectors(packed, mode_sizes)'

# ---- packing: the reader guards an empty index (R0); C1 and C2's clause ----
sub(PK, """) -> typ.Tuple[int, ...]:                   # W
    shapes = []""", """) -> typ.Tuple[int, ...]:                   # W
    if len(index) == 0:
        raise ValueError('%sthe index has no member: one integer array per mode, d >= 1' % name)
    shapes = []""")
sub(PK, """    if _form(vectors) != 'ragged':
        raise TypeError('PROTO check_vectors: vectors is the ragged form; for one packed array use '
                        'packing.unpack_vectors(packed, mode_sizes); got %s' % _given(vectors))
""", """    if _form(vectors) != 'ragged':
        _require_input_jets(vectors, None, len(order))
""")
sub(PK, """                        'form: check before packing, since a packed array has lost the widths N_i); got %s'
                        % (name, 'd' if shape is None else len(shape), form, _given(vectors)))""",
    """                        'form: check before packing, since a packed array has lost the widths N_i)%s; got %s'
                        % (name, 'd' if shape is None else len(shape), form, '%s', _given(vectors)))"""
    .replace("'%s', _given", "'" + UNPACK + "', _given"))
sub(PK, """                            'check before packing, since a packed array has lost the widths N_i); got %s'
                            % (what, _given(value)))""",
    """                            'check before packing, since a packed array has lost the widths N_i)%s; got %s'
                            % (what, '""" + UNPACK + """', _given(value)))""")
sub(PK, """            raise TypeError('PROTO _check_against_z: %s of the probe kind read mode by mode is a tuple or a list of d '
                            'arrays; got one array (packing.unpack_vectors)' % what)""",
    """            raise TypeError('%s of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form)%s; '
                            'got %s' % (what, '""" + UNPACK + """', _given(value)))""")

# ---- the engine: E1 to E5, the count before the members, the index kept a tuple (D2) ----
sub(SV, """    if not uniform:                                     # K3 PROTO: the ragged layer takes sequences only
        if packing._form(sample) != 'ragged':
            raise TypeError('PROTO sampling_variables: on a ragged frame the %s is a tuple or a list of d arrays; '
                            'got one array (pass tuple(index) / unpack_vectors)' % ('index' if kind == 'entries'
                                                                                 else 'sample'))
        for given in (y, full_weight):
            if kind == 'probe' and given is not None and packing._form(given) != 'ragged':
                raise TypeError('PROTO sampling_variables: on a ragged frame a probe y or full weight is a tuple '
                                'or a list of d arrays; got one array (unpack_vectors)')
    if not uniform and kind == 'entries':
        _xnp = get_backend(False, tree_contains_jax(sample))[0]
        sample = tuple(_xnp.asarray(member) for member in sample)
        packing._require_index_members(sample, 'sampling_variables: ')
""", """    if not uniform:                                     # the ragged layer takes sequences only
        if packing._form(sample) != 'ragged':
            if kind == 'entries':
                raise TypeError('sampling_variables: on a ragged frame the entries index is a tuple or a list of d '
                                "integer arrays, each of shape W (numpy's multi-index); for one array of shape "
                                '(d,)+W, pass tuple(index); got %s' % packing._given(sample))
            raise TypeError('sampling_variables: on a ragged frame the input jets are a tuple or a list of d arrays, '
                            'one per mode""" + UNPACK + """; got %s' % packing._given(sample))
        for what, given in (('y', y), ('the full weight', full_weight)):
            if kind == 'probe' and given is not None and packing._form(given) != 'ragged':
                raise TypeError('sampling_variables: on a ragged frame %s of the probe kind is a tuple or a list of d '
                                'arrays, one per mode""" + UNPACK + """; got %s' % (what, packing._given(given)))
    if not uniform and kind == 'entries':               # the count first, then the members, converted once
        if len(sample) != len(frame[0]):
            raise ValueError('sampling_variables: the entries index has one member per mode, d = %d; got %d'
                             % (len(frame[0]), len(sample)))
        _xnp = get_backend(False, tree_contains_jax(sample))[0]
        sample = tuple(_xnp.asarray(member) for member in sample)
        packing._require_index_members(sample, 'sampling_variables: ')
""")
sub(SV, """    values.update({name: (xnp.stack([xnp.asarray(a) for a in inputs[name]]) if isinstance(inputs[name], (tuple, list)) else xnp.asarray(inputs[name])) for name in (read & set(inputs)) & _INTEGER_ARGUMENTS})""",
    """    values.update({name: (tuple(inputs[name]) if isinstance(inputs[name], (tuple, list)) else xnp.asarray(inputs[name])) for name in (read & set(inputs)) & _INTEGER_ARGUMENTS})""")
sub(SV, """        raise TypeError('PROTO sampling_variables: the held %s is a tuple or a list of %d arrays on a ragged frame; '
                        'got one array (packing.unpack_vectors)' % (where, len(expected)))""",
    """        raise TypeError('sampling_variables: on a ragged frame the held %s is a tuple or a list of %d arrays, one '
                        'per mode""" + UNPACK + """; got one array (packed)' % (where, len(expected)))""")

# ---- w_one_hot_step: the index as the engine holds it ----
sub(SS, """    vectors = jets.index_to_one_hot(tuple(index[i] for i in range(np.shape(index)[0])),
                                    [np.shape(B)[-1] for B in D])""",
    """    members = tuple(index) if isinstance(index, (tuple, list)) else packing.unpack_index(index)
    vectors = jets.index_to_one_hot(members, [np.shape(B)[-1] for B in D])""")
sub(SS, "import t3toolbox.backend.jets as jets\n", "import t3toolbox.backend.jets as jets\nimport t3toolbox.backend.packing as packing\n")

# ---- index_to_one_hot: A1, A4 (the count first), the reader, member by member ----
sub(JE, """    if not isinstance(index, (tuple, list)):
        raise TypeError('PROTO index_to_one_hot: the index is a tuple or a list of d integer arrays; pass tuple(index)')
    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)
    import t3toolbox.backend.packing as packing
    index = [m if is_ndarray(m) else np.asarray(m) for m in index]
    packing._require_index_members(index, 'index_to_one_hot: ')
    index = xnp.stack(index) if index else np.zeros((0,), int)
    if not np.issubdtype(index.dtype, np.integer):
        raise ValueError('index_to_one_hot: the index is of an integer dtype; got %s' % (index.dtype,))
    if index.ndim < 1 or index.shape[0] != len(shape):
        raise ValueError('index_to_one_hot: the index has one row per mode, %d; got the shape %s'
                         % (len(shape), tuple(index.shape)))
""", """    import t3toolbox.backend.packing as packing
    if packing._form(index) != 'ragged':
        raise TypeError("index_to_one_hot: the index is a tuple or a list of d integer arrays, each of shape W (numpy's "
                        'multi-index); for one array of shape (d,)+W, pass tuple(index); got %s' % packing._given(index))
    if len(index) != len(shape):
        raise ValueError('index_to_one_hot: the index has one member per mode, %d; got %d' % (len(shape), len(index)))
    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)
    index = tuple(xnp.asarray(member) for member in index)
    packing._require_index_members(index, 'index_to_one_hot: ')
""")

# ---- entries.py: the ambient transpose (A1, A6 = F2, the reader), dense_entries (A1, A5, the reader) ----
sub(EN, """    if not isinstance(index, (tuple, list)):
        raise TypeError('PROTO t3_entries_ambient_transpose: the index is a tuple; pass tuple(index)')
    use_jax = tree_contains_jax((c, index))
    xnp, _, _ = get_backend(False, use_jax)
    index = [xnp.asarray(m) for m in index]
    import t3toolbox.backend.packing as packing
    packing._require_index_members(index, 't3_entries_ambient_transpose: ')""",
    """    import t3toolbox.backend.packing as packing
    if packing._form(index) != 'ragged':
        raise TypeError("t3_entries_ambient_transpose: the index is a tuple or a list of d integer arrays, each of "
                        "shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got %s"
                        % packing._given(index))
    if len(index) != len(shape):
        raise ValueError('t3_entries_ambient_transpose: the index has one member per mode, len(shape) = %d; got %d'
                         % (len(shape), len(index)))
    use_jax = tree_contains_jax((c, index))
    xnp, _, _ = get_backend(False, use_jax)
    index = tuple(xnp.asarray(m) for m in index)
    packing._require_index_members(index, 't3_entries_ambient_transpose: ')""")
sub(EN, """    xnp, _, _ = get_backend(True, tree_contains_jax((T, index)))
    if not isinstance(index, (tuple, list)):
        raise TypeError('PROTO dense_entries: the index is a tuple; pass tuple(index)')
    T = xnp.asarray(T)
    import t3toolbox.backend.packing as packing
    packing._require_index_members([xnp.asarray(m) for m in index], 'dense_entries: ')
    index = xnp.stack([xnp.asarray(m) for m in index])
    d = index.shape[0]
    if T.ndim < d:
        raise ValueError('dense_entries: an index with %d rows for a tensor with %d axes' % (d, T.ndim))
    n_C, n_W = T.ndim - d, index.ndim - 1
    z_CW = T[(Ellipsis,) + tuple(index[ii] for ii in range(d))]                 # indexing: no arithmetic""",
    """    import t3toolbox.backend.packing as packing
    if packing._form(index) != 'ragged':
        raise TypeError("dense_entries: the index is a tuple or a list of d integer arrays, each of shape W (numpy's "
                        'multi-index); for one array of shape (d,)+W, pass tuple(index); got %s' % packing._given(index))
    xnp, _, _ = get_backend(True, tree_contains_jax((T, index)))
    T = xnp.asarray(T)
    d = len(index)
    if d == 0 or T.ndim < d:
        raise ValueError('dense_entries: the index has one member per mode, 1 <= d <= T.ndim = %d; got %d'
                         % (T.ndim, d))
    index = tuple(xnp.asarray(member) for member in index)
    packing._require_index_members(index, 'dense_entries: ')
    n_C, n_W = T.ndim - d, index[0].ndim
    z_CW = T[(Ellipsis,) + index]                                               # numpy's multi-index: no arithmetic""")

# ---- the 18 faces: L1's words ----
for rel in ('t3toolbox/backend/probing.py', 't3toolbox/backend/apply.py', EN):
    sub(rel, """                    raise TypeError('PROTO %s: a ragged function; got a uniform object (call u%s)' % (name, name))""",
        """                    raise TypeError("%s is the ragged layer's function: its point or frame is tuples of cores (a "
                                    "TuckerTensorTrain's .data, a T3Frame's); got a uniform one (supercores); for a uniform "
                                    'object call %s.u%s' % (name, 'ut3_sampling' if name.startswith('t3_') else
                                                            'utv_sampling', name))""")

# ---- the batch: take reads xnp off the members' leaves (minor 1) ----
sub(FI, """            sample = tuple(_flat_gather(np.asarray(a) if not is_ndarray(a) else a, 0, n_w, indices)
                           for a in self.sample)""",
    """            xnp, _, _ = get_backend(False, tree_contains_jax(self.sample))
            sample = tuple(_flat_gather(xnp.asarray(member), 0, n_w, indices) for member in self.sample)""")

# ---- the reference: its own words (D1, D2, D3; A1, A2), the count first ----
sub(SD, """        if not isinstance(sample, (tuple, list)):
            raise TypeError('PROTO the dense reference: the index is a tuple; pass tuple(index)')
        index = [xnp.asarray(m) for m in sample]
        import t3toolbox.backend.packing as packing
        packing._require_index_members(index, 'the dense reference: ')
        if np.ndim(D[0]) != 2:
            raise ValueError('PROTO the dense reference has no stack C: apply it element by element')""",
    """        if not isinstance(sample, (tuple, list)):
            raise TypeError("the dense reference: the index is a tuple or a list of d integer arrays, each of shape W "
                            "(numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got %s"
                            % type(sample).__name__)
        if len(sample) != d:
            raise ValueError('the dense reference: the index has one member per mode, d = %d; got %d' % (d, len(sample)))
        index = [xnp.asarray(m) for m in sample]
        for i, member in enumerate(index):
            if not np.issubdtype(member.dtype, np.integer):
                raise ValueError('the dense reference: index[%d] is an integer array (not bool); got dtype %s'
                                 % (i, member.dtype))
            if member.shape != index[0].shape:
                raise ValueError('the dense reference: index[%d] has shape %s, where index[0] has %s: one shape W, '
                                 'not broadcast' % (i, member.shape, index[0].shape))
        if np.ndim(D[0]) != 2:
            raise ValueError('the dense reference has no stack C (D[0] has shape %s): apply it to each element of the '
                             'stack' % (np.shape(D[0]),))""")

# =================== revision 2 (the texts review, round 1) ===================
# S2: the reader returns the members as arrays; it runs first, nothing converts before it or twice
sub(PK, """def _index_member(
        member:  typ.Union[NDArray, int, typ.Sequence],     # one mode's row of an index: an array, an int, or a
                                                            #   nested list of ints
        where:   str,                                       # 'pack_index: index[1]', for the message
) -> typ.Tuple[typ.Tuple[int, ...], np.dtype]:             # its shape W and its dtype
    if is_ndarray(member):
        return tuple(int(n) for n in member.shape), np.dtype(member.dtype)
    try:""", """def _index_member(
        member:  typ.Union[NDArray, numbers.Integral, typ.Sequence],
        where:   str,
) -> NDArray:
    if is_ndarray(member):
        return member
    try:""")
sub(PK, """                 else np.asarray(member))
    except (TypeError, ValueError):                         # numpy 2: a nested list of uneven lengths
        raise ValueError('%s is neither an integer array nor an integer or a (nested) list of integers of one shape: '
                         'numpy cannot read it as one array' % where) from None
    return tuple(array.shape), array.dtype""", """                 else np.asarray(member))
    except (TypeError, ValueError):                         # numpy 2: a nested list of uneven lengths
        raise ValueError('%s is neither an integer array nor an integer or a (nested) list of integers of one shape: '
                         'numpy cannot read it as one array' % where) from None
    return array""")
sub(PK, """    shapes = []
    for i, member in enumerate(index):
        shape, dtype = _index_member(member, '%sindex[%d]' % (name, i))
        if not np.issubdtype(dtype, np.integer):
            raise ValueError('%sindex[%d] must be an integer array; got dtype %s' % (name, i, dtype))
        shapes.append(shape)
    for i, shape in enumerate(shapes):
        if shape != shapes[0]:
            raise ValueError('%sindex[%d] has shape %s, where index[0] has %s: the d arrays of an index have one shape '
                             'W, exactly (they are not broadcast)' % (name, i, shape, shapes[0]))
    return shapes[0]""", """    members = tuple(_index_member(member, '%sindex[%d]' % (name, i)) for i, member in enumerate(index))
    for i, member in enumerate(members):
        dtype = np.dtype(member.dtype)
        if not np.issubdtype(dtype, np.integer):
            raise ValueError('%sindex[%d] must be an integer array; got dtype %s' % (name, i, dtype))
    shapes = [tuple(int(n) for n in member.shape) for member in members]
    for i, shape in enumerate(shapes):
        if shape != shapes[0]:
            raise ValueError('%sindex[%d] has shape %s, where index[0] has %s: the d arrays of an index have one shape '
                             'W, exactly (they are not broadcast)' % (name, i, shape, shapes[0]))
    return members""")
sub(PK, """            W = _require_index_members(sample, '')""", """            W = tuple(np.shape(_require_index_members(sample, '')[0]))""")
sub(PK, """    _require_index_members(index, name)
    xnp, _, _ = get_backend(False, tree_contains_jax(tuple(m for m in index if is_ndarray(m))))
    return xnp.stack([xnp.asarray(m) for m in index])""", """    members = _require_index_members(index, name)
    xnp, _, _ = get_backend(False, tree_contains_jax(members))
    return xnp.stack([xnp.asarray(m) for m in members])""")
# the engine: E1, E2 with d (M2); the reader first, then nothing converted again (S2); E5's words (M10)
sub(SV, """                raise TypeError('sampling_variables: on a ragged frame the entries index is a tuple or a list of d '
                                "integer arrays, each of shape W (numpy's multi-index); for one array of shape "
                                '(d,)+W, pass tuple(index); got %s' % packing._given(sample))
            raise TypeError('sampling_variables: on a ragged frame the input jets are a tuple or a list of d arrays, '""",
    """                raise TypeError('sampling_variables: on a ragged frame the entries index is a tuple or a list of %d '
                                "integer arrays, each of shape W (numpy's multi-index); for one array of shape "
                                '(d,)+W, pass tuple(index); got %s' % (len(frame[0]), packing._given(sample)))
            raise TypeError('sampling_variables: on a ragged frame the input jets are a tuple or a list of %d arrays, '""")
sub(SV, """'one per mode""" + UNPACK + """; got %s' % packing._given(sample))""",
    """'one per mode""" + UNPACK + """; got %s' % (len(frame[0]), packing._given(sample)))""")
sub(SV, """        _xnp = get_backend(False, tree_contains_jax(sample))[0]
        sample = tuple(_xnp.asarray(member) for member in sample)
        packing._require_index_members(sample, 'sampling_variables: ')""",
    """        sample = packing._require_index_members(sample, 'sampling_variables: ')""")
sub(SV, """        raise TypeError('sampling_variables: on a ragged frame the held %s is a tuple or a list of %d arrays, one '
                        'per mode""" + UNPACK + """; got one array (packed)' % (where, len(expected)))""",
    """        raise TypeError('sampling_variables: on a ragged frame the held %s (the c of a transpose, the r of a Hessian) '
                        'is a tuple or a list of %d arrays, one per mode""" + UNPACK + """; got one array (packed)'
                        % (where, len(expected)))""")
# S4: the uniform index's dtype
sub(SV, """    sizes = np.asarray(shape).reshape((len(shape),) + (1,) * (np.ndim(index) - 1))
    if not is_jax_ndarray(index):""", """    dtype = np.dtype(index.dtype) if is_ndarray(index) else np.asarray(index).dtype
    if not np.issubdtype(dtype, np.integer):
        raise ValueError('sampling_variables: the entries index must be an integer array; got dtype %s' % dtype)
    sizes = np.asarray(shape).reshape((len(shape),) + (1,) * (np.ndim(index) - 1))
    if not is_jax_ndarray(index):""")
# index_to_one_hot: A4's words (M1); the reader converts (S2)
sub(JE, """        raise ValueError('index_to_one_hot: the index has one member per mode, %d; got %d' % (len(shape), len(index)))
    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)
    index = tuple(xnp.asarray(member) for member in index)
    packing._require_index_members(index, 'index_to_one_hot: ')""",
    """        raise ValueError('index_to_one_hot: the index has one member per mode, len(shape) = %d; got %d'
                         % (len(shape), len(index)))
    index = packing._require_index_members(index, 'index_to_one_hot: ')
    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)""")
# entries.py: the reader first (S2)
sub(EN, """    use_jax = tree_contains_jax((c, index))
    xnp, _, _ = get_backend(False, use_jax)
    index = tuple(xnp.asarray(m) for m in index)
    packing._require_index_members(index, 't3_entries_ambient_transpose: ')""",
    """    index = packing._require_index_members(index, 't3_entries_ambient_transpose: ')
    use_jax = tree_contains_jax((c, index))
    xnp, _, _ = get_backend(False, use_jax)""")
sub(EN, """    index = tuple(xnp.asarray(member) for member in index)
    packing._require_index_members(index, 'dense_entries: ')""", """    index = packing._require_index_members(index, 'dense_entries: ')""")
# the batch: _W and take through the reader (S2, minor 1); B0 (P2)
sub(FI, """        if self.kind == 'entries' and isinstance(self.sample, (tuple, list)):
            return packing._require_index_members(self.sample, 'LeastSquaresBatch: ')""",
    """        if packing._form(self.sample) is None:
            raise TypeError('LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array whose '
                            'first axis is the mode (packed); got %s' % packing._given(self.sample))
        if self.kind == 'entries' and isinstance(self.sample, (tuple, list)):
            return tuple(np.shape(packing._require_index_members(self.sample, 'LeastSquaresBatch: ')[0]))""")
sub(FI, """            xnp, _, _ = get_backend(False, tree_contains_jax(self.sample))
            sample = tuple(_flat_gather(xnp.asarray(member), 0, n_w, indices) for member in self.sample)""",
    """            members = packing._require_index_members(self.sample, 'LeastSquaresBatch: ')
            sample = tuple(_flat_gather(member, 0, n_w, indices) for member in members)""")
# the reference: its own reading of a member numpy cannot read (D2b); P1 (A7, A8)
sub(SD, """        index = [xnp.asarray(m) for m in sample]
        for i, member in enumerate(index):""", """        index = []
        for i, given in enumerate(sample):
            try:
                index.append(xnp.asarray(given))
            except (TypeError, ValueError):
                raise ValueError('the dense reference: index[%d] is not one array of integers (numpy cannot read it)'
                                 % i) from None
        for i, member in enumerate(index):""")
sub(SD, """        if isinstance(value, (tuple, list)):
            raise ValueError('%s of the %s kind is one array, got a %s' % (what, S.kind, type(value).__name__))
        return value
    count = len(value)""", """        if isinstance(value, (tuple, list)):
            raise TypeError('the dense reference: %s of the %s kind is one array, got a %s'
                            % (what, S.kind, type(value).__name__))
        return value
    if not isinstance(value, (tuple, list)):
        raise TypeError('the dense reference: %s of the probe kind is a tuple or a list of d arrays, one per mode%s; '
                        'got one array' % (what, '""" + UNPACK + """'))
    count = len(value)""")
print('protoA: all edits applied to %s' % T)
