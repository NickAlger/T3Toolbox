import pathlib
p = pathlib.Path('packing_draft.py'); t = p.read_text()
def sub(o, n, count=1):
    global t
    assert t.count(o) == count, (t.count(o), o[:80]); t = t.replace(o, n)

# --- module docstring: the two names of the mode sizes; the errors rule for the layer; D9
sub("""the width of the supercores.
""", """the width of the supercores.

The tuple of the mode sizes ``(N_0, ..., N_(d-1))`` has two names here, for the two sides it is seen from: ``shape``
in the checkers (the shape of the tensor the object is for, as ``x.shape``) and ``mode_sizes`` in
:py:func:`unpack_vectors` (the widths a packed object was packed from). They are the same tuple.
""")
sub("""**Errors.** A wrong container (a packed array where the ragged form is due, or the reverse; a tuple or a list where
one array is due) is a ``TypeError``; a wrong count, shape, size or dtype a ``ValueError``. The checkers are checkers,
not guarantees: no backend function calls them. Shapes are static, so they also run under ``jax.jit``.""",
"""**Errors**, the rule of the sampling layer: a wrong container is a ``TypeError`` (a packed array where the ragged
form is due, or the reverse; a tuple or a list, or any other object, where one array is due; an integer argument that
is not an integer); a wrong count, shape, size or dtype is a ``ValueError``. The checkers are checkers, not
guarantees: no backend function calls them. Shapes are static, so they also run under ``jax.jit``.""")

# --- pack_vectors: members are arrays
sub("""    for i, v in enumerate(vectors):
        if isinstance(v, (tuple, list)):
            raise TypeError('pack_vectors: vectors[%d] is one array; got a %s' % (i, type(v).__name__))
""", """    for i, v in enumerate(vectors):
        if not is_ndarray(v):
            raise TypeError('pack_vectors: vectors[%d] is one array (numpy or jax); got a %s' % (i, type(v).__name__))
""")
sub("""    Raises a ``TypeError`` for an array (already packed), a member that is a tuple or a list, or an ``N`` or a""",
    """    Raises a ``TypeError`` for an array (already packed), a member that is not an array, or an ``N`` or a""")

# --- _read_sizes: the caller's parameter name, no prefix for the checkers; arrays refused, said why
sub("""def _read_sizes(
        mode_sizes:  typ.Sequence[int],
        name:        str,                   # the public function, for the messages
) -> typ.Tuple[int, ...]:
    if isinstance(mode_sizes, (str, bytes)) or not isinstance(mode_sizes, typ.Sequence):
        raise TypeError('%s: mode_sizes is a sequence of integers, (N_0, ..., N_(d-1)); got a %s'
                        % (name, type(mode_sizes).__name__))
    return tuple(_read_int(n, '%s: each mode size' % name) for n in mode_sizes)""",
"""def _read_sizes(
        sizes:  typ.Sequence[int],
        what:   str,                        # the parameter, with its prefix if any: 'shape', 'unpack_vectors: mode_sizes'
) -> typ.Tuple[int, ...]:
    '''The mode sizes: a tuple or a list of integers, read as Python ints. An array is refused: the sizes are static
    structure, and a jax array of them may be traced.'''
    if not isinstance(sizes, (tuple, list)):
        raise TypeError('%s is a tuple or a list of integers, the mode sizes (N_0, ..., N_(d-1)); got a %s'
                        % (what, type(sizes).__name__))
    return tuple(_read_int(n, 'each entry of %s' % what) for n in sizes)


def _read_stack(
        stack_shape:  typ.Sequence[int],
) -> typ.Tuple[int, ...]:
    if not isinstance(stack_shape, (tuple, list)):
        raise TypeError('stack_shape is a tuple of integers, the stack of base points C; got a %s'
                        % type(stack_shape).__name__)
    return tuple(_read_int(n, 'each entry of stack_shape') for n in stack_shape)""")
sub("    sizes = _read_sizes(mode_sizes, 'unpack_vectors')\n", "    sizes = _read_sizes(mode_sizes, 'unpack_vectors: mode_sizes')\n")
sub("""    Raises a ``TypeError`` for a tuple or a list (it is ragged already), a ``ValueError`` for an array with fewer than
    two axes""", """    Raises a ``TypeError`` for a tuple or a list (it is ragged already) or ``mode_sizes`` that are not a tuple or a list
    of integers, a ``ValueError`` for an array with fewer than two axes""")

# --- _index_member: unused parameters
sub("""def _index_member(
        member:  typ.Any,                   # one mode's row of an index: an array, an int, or a nested list of ints
        i:       int,
        name:    str,
) -> typ.Tuple[typ.Tuple[int, ...], np.dtype]:     # its shape W and its dtype""",
"""def _index_member(
        member:  typ.Any,                   # one mode's row of an index: an array, an int, or a nested list of ints
) -> typ.Tuple[typ.Tuple[int, ...], np.dtype]:     # its shape W and its dtype""")
sub("        shape, dtype = _index_member(member, i, name)\n", "        shape, dtype = _index_member(member)\n")

# --- check_vectors: parameter `vectors`; members arrays; messages name `vectors`
sub("""def _require_input_jets(
        ww:     typ.Any,                     # expected: len=d, elm_shape=F_in_i+W+(Ni,)""",
"""def _require_input_jets(
        vectors:  typ.Any,                   # expected: len=d, elm_shape=F_in_i+W+(Ni,)""")
body_old = t[t.index("    d = len(shape)\n    form = 'F_in_i+W+(Ni,)"):t.index("    return W\n\n\ndef check_vectors(")]
body_new = """    d = len(shape)
    form = 'F_in_i+W+(Ni,), with %d leading jet axes' % m if m else 'W+(Ni,)'
    if form_of(vectors) != 'ragged':
        raise TypeError('vectors must be a tuple or a list of %d arrays, one per mode, the i-th of shape %s (the ragged '
                        'form: check before packing, since a packed array has lost the widths N_i); got a %s'
                        % (d, form, type(vectors).__name__))
    if len(vectors) != d:
        raise ValueError('vectors must have one array per mode: expected %d, got %d' % (d, len(vectors)))
    for i, v in enumerate(vectors):
        if not is_ndarray(v):
            raise TypeError('vectors[%d] must be one array (numpy or jax) of shape %s; got a %s'
                            % (i, form, type(v).__name__))
        if len(np.shape(v)) < m + 1:
            raise ValueError('vectors[%d] has shape %s: too few axes for the jet shape, which has %d jet axes, before '
                             'the sample axes W and the mode axis' % (i, tuple(np.shape(v)), m))
        if m and min(np.shape(v)[:m]) < 1:
            raise ValueError('vectors[%d] has the jet sizes %s: every jet axis has at least one slot'
                             % (i, tuple(np.shape(v)[:m])))
    W = tuple(np.shape(vectors[0])[m:-1])
    for i, v in enumerate(vectors):
        if tuple(np.shape(v)[m:-1]) != W:
            raise ValueError('vectors[%d] has the sample stack W = %s once its %d jet axes are read; vectors[0] has W = '
                             '%s. All modes share one W (is the jet shape right?)'
                             % (i, tuple(np.shape(v)[m:-1]), m, W))
        if np.shape(v)[-1] != shape[i]:
            raise ValueError('vectors[%d] has the mode size %d; expected N_%d = %d'
                             % (i, np.shape(v)[-1], i, shape[i]))
"""
t = t.replace(body_old, body_new)
sub("""        shape:  typ.Tuple[int, ...],         # the mode sizes N_i, len=d
        m:      int,                         # the number of jet variables""",
"""        shape:    typ.Tuple[int, ...],       # the mode sizes N_i, len=d
        m:        int,                       # the number of jet variables""")
sub("""def check_vectors(
        ww:     typ.Sequence[NDArray],        # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        order:  typ.Tuple[int, ...],          # the jet shape (n_1, ..., n_m): m = len(order) leading jet axes
        shape:  typ.Sequence[int],            # the mode sizes (N_0, ..., N_(d-1))
) -> None:
    \"\"\"Check the sample of probe or apply, the input jets ``ww``, in its ragged form,""",
"""def check_vectors(
        vectors:  typ.Sequence[NDArray],      # input jets: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        order:    typ.Tuple[int, ...],        # the jet shape (n_1, ..., n_m): m = len(order) leading jet axes
        shape:    typ.Sequence[int],          # the mode sizes (N_0, ..., N_(d-1))
) -> None:
    \"\"\"Check the sample of probe or apply, the input jets, in its ragged form,""")
sub("""    **What a shape cannot say.** How many leading axes of ``ww[i]`` are jet axes""",
    """    **What a shape cannot say.** How many leading axes of ``vectors[i]`` are jet axes""")
sub("""    Raises a ``TypeError`` for a packed array (check before packing: its widths are lost) or a member that is a tuple
    or a list; a ``ValueError`` for the wrong number of arrays, too few axes, a jet axis of no slot, modes whose ``W``
    disagree, or a mode size that is not ``N_i``; and as :py:func:`~t3toolbox.backend.contractions._read_order` reads
    ``order`` (a ``TypeError`` for a jet shape that is not a tuple of integers). The values are not read. A checker,
    not a guarantee: no backend function calls it.""",
"""    Raises a ``TypeError`` for a packed array (check before packing: its widths are lost), a member that is not an
    array, or a ``shape`` that is not a tuple or a list of integers; a ``ValueError`` for the wrong number of arrays,
    too few axes, a jet axis of no slot, modes whose ``W`` disagree, or a mode size that is not ``N_i``; and, for the
    jet shape, what the library's one reader of it raises everywhere (a ``TypeError`` for anything but a tuple of
    integers, a ``ValueError`` for a negative entry; its message names this function). The values are not read. A
    checker, not a guarantee: no backend function calls it.""")
sub("    ValueError: ww[2] has the mode size 9; expected N_2 = 6\n", "    ValueError: vectors[2] has the mode size 9; expected N_2 = 6\n")
sub("    _require_input_jets(ww, _read_sizes(shape, 'check_vectors'), len(order))\n",
    "    _require_input_jets(vectors, _read_sizes(shape, 'shape'), len(order))\n")
sub("    d = len(_read_sizes(shape, 'check_index'))\n", "    d = len(_read_sizes(shape, 'shape'))\n")
sub("""    number of arrays, a member not of an integer dtype, or members of different shapes.""",
    """    number of arrays, a member not of an integer dtype, or members of different shapes; a ``TypeError`` for a
    ``shape`` that is not a tuple or a list of integers.""")

# --- _check_data: members arrays; stack read
sub("""    C = tuple(int(n) for n in stack_shape)
    _require_ragged_sample""", """    C = _read_stack(stack_shape)
    _require_ragged_sample""")
sub("""        for i, array in enumerate(value):
            if isinstance(array, (tuple, list)):
                raise TypeError('%s of the probe kind (mode %d) is one array; got a %s'
                                % (what, i, type(array).__name__))""",
"""        for i, array in enumerate(value):
            if not is_ndarray(array):
                raise TypeError('%s of the probe kind (mode %d) is one array (numpy or jax); got a %s'
                                % (what, i, type(array).__name__))""")
sub("""        if isinstance(value, (tuple, list)):
            raise TypeError('%s of the %s kind is one array, of the type of z; got a %s'
                            % (what, kind, type(value).__name__))
        expected = (F + W + C)""", """        if not is_ndarray(value):
            raise TypeError('%s of the %s kind is one array (numpy or jax), of the type of z; got a %s'
                            % (what, kind, type(value).__name__))
        expected = (F + W + C)""")

# --- check_probe_data: what it is and is not (finding 3); D9
sub("""    By the same rule it checks any other probe object of the type of ``z`` with no stack of directions (``z``, a
    residual ``r``, a ``c``), whose ``C`` axes are never 1. A full weight has its own rule
    (:py:func:`check_probe_full_weight`).""",
"""    It is ``y``'s checker. A full weight has its own (:py:func:`check_probe_full_weight`); ``z``, a residual ``r`` and
    a ``c`` have no public checker: they are exact on ``C``, which this one lets be 1, and the sampling engine checks
    them exactly where it takes them (a held ``c`` on every call).""")
sub("""    Raises a ``TypeError`` for a packed array (``y`` or the sample: check before packing) or a mode that is a tuple or
    a list; a ``ValueError`` for another number of arrays than the sample's, or a shape against the rule. A checker,
    not a guarantee: no backend function calls it.""",
"""    Raises a ``TypeError`` for a packed array (``y`` or the sample: check before packing; the widths are read off the
    sample), a mode that is not an array, or a ``stack_shape`` that is not a tuple of integers; a ``ValueError`` for an
    empty sample, another number of arrays than the sample's, or a shape against the rule. A checker, not a guarantee:
    no backend function calls it.""")
sub("""    Raises a ``TypeError`` for a tuple or a list ``y``, or a packed sample; a ``ValueError`` for a shape against the
    rule. A checker, not a guarantee: no backend function calls it.""",
"""    The sample is taken in its ragged form, as by every checker of this module: only ``W`` is read off it, which would
    survive packing, but the checkers take one form. Raises a ``TypeError`` for a ``y`` that is not one array, or a
    packed sample; a ``ValueError`` for a shape against the rule. A checker, not a guarantee: no backend function
    calls it.""")
sub("""    Raises a ``TypeError`` for a tuple or a list ``y``, or a packed index (pass ``tuple(index)``); a ``ValueError`` for
    a shape against the rule. A checker, not a guarantee: no backend function calls it.""",
"""    The index is taken in its ragged form, as by every checker of this module (only ``W`` is read off it). Raises a
    ``TypeError`` for a ``y`` that is not one array, or a packed index (pass ``tuple(index)``); a ``ValueError`` for a
    shape against the rule. A checker, not a guarantee: no backend function calls it.""")
p.write_text(t)
print('revised')
