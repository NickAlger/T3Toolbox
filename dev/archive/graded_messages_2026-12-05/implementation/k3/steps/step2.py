"""K3 part A, step 2: ``backend/packing.py``, refusing nothing new (plan §1 step 2; prose §3, §5.4 (a), (b), (c), (e),
§0 rows C1, C2, R0; note D23). ``_check_against_z`` (§5.4 (d), rows K1, K2) is step 4's.

    python3 step2.py TREE
"""
import sys

from _edit import Files, fence, header, refill, sub

F = Files(sys.argv[1])
PK = 't3toolbox/backend/packing.py'
t = F[PK]
assert 'the index has no member' not in t, 'built already'
UNPACK = '; for one packed array use packing.unpack_vectors(packed, mode_sizes)'

# ---- the reader: its signatures (§3), docstrings (§5.4 (c)), R0, the members returned as arrays (D23, B3)
sig_member, sig_members = fence('#### `backend/packing.py:358` `_index_member`').split('\n\n\n')
doc_member = fence('**(c) `_index_member` (`:358-370`)', 0)
doc_members = fence('**(c) `_index_member` (`:358-370`)', 1)
t = sub(t, header(t, '_index_member') + """    if is_ndarray(member):
        return tuple(int(n) for n in member.shape), np.dtype(member.dtype)
    try:
        array = np.asarray(member)
    except (TypeError, ValueError):                         # numpy 2: a nested list of uneven lengths
        raise ValueError('%s is neither an integer array nor an integer or a (nested) list of integers of one shape: '
                         'numpy cannot read it as one array' % where) from None
    return tuple(array.shape), array.dtype
""", sig_member.rstrip('\n') + '\n' + doc_member + """    if is_ndarray(member):
        return member
    xnp, _, _ = get_backend(False, tree_contains_jax(member))        # jax when a leaf is: a list of traced scalars
    try:
        return xnp.asarray(member)
    except (TypeError, ValueError):                         # numpy 2: a nested list of uneven lengths
        raise ValueError('%s is neither an integer array nor an integer or a (nested) list of integers of one shape: '
                         'numpy cannot read it as one array' % where) from None
""")
t = sub(t, header(t, '_require_index_members') + """    shapes = []
    for i, member in enumerate(index):
        shape, dtype = _index_member(member, '%sindex[%d]' % (name, i))
        if not np.issubdtype(dtype, np.integer):
            raise ValueError('%sindex[%d] must be an integer array; got dtype %s' % (name, i, dtype))
        shapes.append(shape)
    for i, shape in enumerate(shapes):
        if shape != shapes[0]:
            raise ValueError('%sindex[%d] has shape %s, where index[0] has %s: the d arrays of an index have one shape '
                             'W, exactly (they are not broadcast)' % (name, i, shape, shapes[0]))
    return shapes[0]
""", sig_members.rstrip('\n') + '\n' + doc_members + """    if len(index) == 0:
        raise ValueError('%sthe index has no member: one integer array per mode, d >= 1' % name)
    members = tuple(_index_member(member, '%sindex[%d]' % (name, i)) for i, member in enumerate(index))
    for i, member in enumerate(members):
        dtype = np.dtype(member.dtype)
        if not np.issubdtype(dtype, np.integer):
            raise ValueError('%sindex[%d] must be an integer array; got dtype %s' % (name, i, dtype))
    shapes = [tuple(int(n) for n in np.shape(member)) for member in members]
    for i, shape in enumerate(shapes):
        if shape != shapes[0]:
            raise ValueError('%sindex[%d] has shape %s, where index[0] has %s: the d arrays of an index have one shape '
                             'W, exactly (they are not broadcast)' % (name, i, shape, shapes[0]))
    return members
""")

# ---- pack_index: its signature (§3), (e), stacking the returned members (P3)
t = sub(t, header(t, 'pack_index').split('    """')[0], fence('#### `backend/packing.py:390` `pack_index`') + '')
t = refill(t, 'A new array, numpy, or jax if any member is a jax array.',
           'A new array, numpy, or jax if any member is or holds a jax array (a list of traced scalars under '
           '``jax.jit`` included).')
t = sub(t, """    _require_index_members(index, name)
    xnp, _, _ = get_backend(False, tree_contains_jax(tuple(m for m in index if is_ndarray(m))))
    return xnp.stack([xnp.asarray(m) for m in index])""", """    members = _require_index_members(index, name)
    xnp, _, _ = get_backend(False, tree_contains_jax(members))
    return xnp.stack(members)""")

# ---- check_vectors: the form before shape (S1), C1's clause; (b)
t = sub(t, """    order = contractions._read_order(order, 'check_vectors')
    _require_input_jets(vectors, _read_shape(shape), len(order))""", """    order = contractions._read_order(order, 'check_vectors')
    if _form(vectors) != 'ragged':                      # the form before shape: a packed sample is told its fix
        _require_input_jets(vectors, tuple(shape) if isinstance(shape, (tuple, list)) else None, len(order))
    _require_input_jets(vectors, _read_shape(shape), len(order))""")
t = sub(t, """                        'form: check before packing, since a packed array has lost the widths N_i); got %s'
                        % (name, 'd' if shape is None else len(shape), form, _given(vectors)))""",
        """                        'form: check before packing, since a packed array has lost the widths N_i)%s; got %s'
                        % (name, 'd' if shape is None else len(shape), form, _UNPACK, _given(vectors)))""")
t = refill(t, 'Raises a ``TypeError`` for anything but a tuple or a list (a packed array: check before packing, its '
              'widths are lost), a member',
           'Raises a ``TypeError`` for anything but a tuple or a list, read before ``shape`` (a packed array: check '
           'before packing, its widths are lost; the message names :py:func:`unpack_vectors`), a member')
# C2's clause
t = sub(t, """                            'check before packing, since a packed array has lost the widths N_i); got %s'
                            % (what, _given(value)))""",
        """                            'check before packing, since a packed array has lost the widths N_i)%s; got %s'
                            % (what, _UNPACK, _given(value)))""")
t = sub(t, """def _read_int(""", """_UNPACK = '%s'      # the fix a packed array is told


def _read_int(""" % UNPACK)

# ---- check_index, _check_data: the reader's return
t = sub(t, header(t, 'check_index').split('    """')[0], fence('#### `backend/packing.py:535` `check_index`'))
t = sub(t, "            W = _require_index_members(sample, '')",
        "            W = tuple(np.shape(_require_index_members(sample, '')[0]))")
for name in ('check_entries_data', 'check_entries_full_weight'):
    t = sub(t, header(t, name).split('    """')[0], fence('#### `backend/packing.py:%d` `%s`'
                                                         % (713 if name == 'check_entries_data' else 792, name)))

# ---- (a) D12: the checkers are called by one backend function
t = refill(t, 'The checkers are checkers, not guarantees: no backend function calls them.',
           'The checkers are checkers, not guarantees: no backend function calls them but '
           ':py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker.')
OLD, NEW = ('A checker, not a guarantee: no backend function calls it.',
            'A checker, not a guarantee: no backend function calls it but '
            ':py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker.')
assert ' '.join(t.split()).count(OLD) == 6
for _ in range(6):                      # each sentence's own paragraph, re-filled from its line
    t = refill(t, OLD, NEW, first=True)
assert OLD not in ' '.join(t.split())
F[PK] = t
F.write()
