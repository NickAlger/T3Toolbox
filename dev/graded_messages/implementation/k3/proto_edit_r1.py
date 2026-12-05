#!/usr/bin/env python3
"""K3's measuring prototype, revision 1: run AFTER proto_edit.py on the same TREE. Adds what round 1 of the design
review found missing (B1, B3, B4 = D7 and D8, S1, S4, M3, M4), so that the suite run on it records K3's red list and
not only the index change's. Still not the build (crude messages; the engine still stacks the index after reading it).

    python3 proto_edit.py TREE && python3 proto_edit_r1.py TREE
"""
import os
import sys

T = os.path.abspath(sys.argv[1])


def sub(rel, old, new, count=1):
    path = os.path.join(T, rel)
    s = open(path).read()
    n = s.count(old)
    if n != count:
        raise SystemExit('%s: %r found %d times, expected %d' % (rel, old[:70], n, count))
    open(path, 'w').write(s.replace(old, new))


PK = 't3toolbox/backend/packing.py'
SV = 't3toolbox/backend/sampling_variables.py'
# B3: a member read with the array module of its leaves (a list of tracers under jit)
sub(PK, """    try:
        array = np.asarray(member)""",
    """    try:
        array = (get_backend(False, True)[0].asarray(member) if tree_contains_jax(member)
                 else np.asarray(member))""")
# S1 (+ M2): check_vectors reads the form before the shape, the refusal naming unpack_vectors
sub(PK, """    order = contractions._read_order(order, 'check_vectors')
    _require_input_jets(vectors, _read_shape(shape), len(order))""",
    """    if _form(vectors) != 'ragged':
        raise TypeError('PROTO check_vectors: vectors is the ragged form; for one packed array use '
                        'packing.unpack_vectors(packed, mode_sizes); got %s' % _given(vectors))
    order = contractions._read_order(order, 'check_vectors')
    _require_input_jets(vectors, _read_shape(shape), len(order))""")
# D8: _check_against_z's containers by the rule
sub(PK, """        if isinstance(value, (tuple, list)):
            count = len(value)
        else:
            count = int(np.shape(value)[0]) if np.ndim(value) >= 1 else None""",
    """        if isinstance(value, (tuple, list)):
            count = len(value)
        else:
            raise TypeError('PROTO _check_against_z: %s of the probe kind read mode by mode is a tuple or a list of d '
                            'arrays; got one array (packing.unpack_vectors)' % what)""")
sub(PK, """            raise ValueError('%s of the %s kind is one array, of the type of z; got a %s of length %d'""",
    """            raise TypeError('%s of the %s kind is one array, of the type of z; got a %s of length %d'""")
# D8: the engine's data-space reader
sub(SV, """        if isinstance(value, (tuple, list)):
            raise ValueError('sampling_variables: %s of the %s kind is one array, of the type of z; got a %s'""",
    """        if isinstance(value, (tuple, list)):
            raise TypeError('sampling_variables: %s of the %s kind is one array, of the type of z; got a %s'""")
# S4: a held per-mode variable given as one array on the ragged layout
sub(SV, """    if not isinstance(value, (tuple, list)) or len(value) != len(expected):
        raise ValueError('sampling_variables: the held %s must be a tuple of %d; got %s'""",
    """    if not isinstance(value, (tuple, list)):
        raise TypeError('PROTO sampling_variables: the held %s is a tuple or a list of %d arrays on a ragged frame; '
                        'got one array (packing.unpack_vectors)' % (where, len(expected)))
    if not isinstance(value, (tuple, list)) or len(value) != len(expected):
        raise ValueError('sampling_variables: the held %s must be a tuple of %d; got %s'""")
# B1 (+ B3): the engine's ragged entry converts each member once, then reads them with packing's reader
sub(SV, """    if kind == 'entries':                               # the index's length d: what the engine reads the sample by
        d = len(frame[0])""",
    """    if not uniform and kind == 'entries':
        _xnp = get_backend(False, tree_contains_jax(sample))[0]
        sample = tuple(_xnp.asarray(member) for member in sample)
        packing._require_index_members(sample, 'sampling_variables: ')
    if kind == 'entries':                               # the index's length d: what the engine reads the sample by
        d = len(frame[0])""")
# B3: the batch reads W of a ragged index through the member reader
F = 't3toolbox/backend/fitting.py'
sub(F, """        start, n_w = self._w_axes()
        lead = self.sample if not isinstance(self.sample, (tuple, list)) else self.sample[0]""",
    """        if self.kind == 'entries' and isinstance(self.sample, (tuple, list)):
            return packing._require_index_members(self.sample, 'LeastSquaresBatch: ')
        start, n_w = self._w_axes()
        lead = self.sample if not isinstance(self.sample, (tuple, list)) else self.sample[0]""")
sub(F, """            if isinstance(self.sample, (tuple, list)):
                return 0, np.ndim(self.sample[0])""",
    """            if isinstance(self.sample, (tuple, list)):
                return 0, len(self._W())""")
# B1: the member reader in index_to_one_hot, dense_entries, the entries ambient transpose, the reference
J = 't3toolbox/backend/jets.py'
sub(J, """    index = [m if is_ndarray(m) else np.asarray(m) for m in index]
    if len(set(tuple(m.shape) for m in index)) > 1:
        raise ValueError('PROTO index_to_one_hot: one W')""",
    """    import t3toolbox.backend.packing as packing
    index = [m if is_ndarray(m) else np.asarray(m) for m in index]
    packing._require_index_members(index, 'index_to_one_hot: ')""")
E = 't3toolbox/backend/entries.py'
sub(E, """    index = [xnp.asarray(m) for m in index]""",
    """    index = [xnp.asarray(m) for m in index]
    import t3toolbox.backend.packing as packing
    packing._require_index_members(index, 't3_entries_ambient_transpose: ')""")
sub(E, """    index = xnp.stack([xnp.asarray(m) for m in index])
    d = index.shape[0]""",
    """    import t3toolbox.backend.packing as packing
    packing._require_index_members([xnp.asarray(m) for m in index], 'dense_entries: ')
    index = xnp.stack([xnp.asarray(m) for m in index])
    d = index.shape[0]""")
SD = 't3toolbox/backend/sampling_definitions.py'
sub(SD, """        index = [xnp.asarray(m) for m in sample]
        ww = [xnp.eye""",
    """        index = [xnp.asarray(m) for m in sample]
        import t3toolbox.backend.packing as packing
        packing._require_index_members(index, 'the dense reference: ')
        if np.ndim(D[0]) != 2:
            raise ValueError('PROTO the dense reference has no stack C: apply it element by element')
        ww = [xnp.eye""")
# M4: the reference's probe and apply sample refuse one array
sub(SD, """    else:
        ww = list(sample)""",
    """    else:
        if not isinstance(sample, (tuple, list)):
            raise TypeError('PROTO the dense reference: the input jets are a tuple or a list (packing.unpack_vectors)')
        ww = list(sample)""")
# D7: the ambient transposes of probe and apply and dense_probe / dense_apply refuse one array (a wrapper, as for 8.)
GUARD = '''

def _k3_proto_guard_d7(module, names):
    import functools
    for _name in names:
        _f = getattr(module, _name)
        def _wrap(f=_f, name=_name):
            @functools.wraps(f)
            def g(*args, **kwargs):
                ww = args[1] if name.startswith('dense_') else args[0]
                if not isinstance(ww, (tuple, list)):
                    raise TypeError('PROTO %s: the input jets are a tuple or a list (packing.unpack_vectors)' % name)
                if name == 't3_probe_ambient_transpose' and len(args) > 1 and not isinstance(args[1], (tuple, list)):
                    raise TypeError('PROTO %s: c is a tuple or a list (packing.unpack_vectors)' % name)
                return f(*args, **kwargs)
            return g
        setattr(module, _name, _wrap())
'''
with open(os.path.join(T, 't3toolbox/backend/probing.py'), 'a') as fh:
    fh.write(GUARD + "\n\n_k3_proto_guard_d7(__import__(__name__, fromlist=['_']), "
             "('t3_probe_ambient_transpose', 'dense_probe'))\n")
with open(os.path.join(T, 't3toolbox/backend/apply.py'), 'a') as fh:
    fh.write(GUARD + "\n\n_k3_proto_guard_d7(__import__(__name__, fromlist=['_']), "
             "('t3_apply_ambient_transpose', 'dense_apply'))\n")
print('proto r1: all edits applied to', T)
