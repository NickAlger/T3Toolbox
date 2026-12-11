"""K6 part R, step 1: t3toolbox/backend/jets.py (K6_DESIGN_NOTE.md §1, §3, §7.1 part R; prose_edits.md §3).

The replacements of the designer's prototype ``k6/proto_edit_R.py``, its function ``jets``, verbatim (each
old text asserted exactly once, in memory; nothing written if one fails).

    python3 -B stepR1_jets.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])


def edit(root, path, pairs):
    """The prototype's edit, in memory: each old text exactly once."""
    t = F[path]
    for old, new in pairs:
        t = sub(t, old, new, path)
    F[path] = t


def cut_def(root, path, start, end):
    """Delete from the line ``start`` (exactly once) up to, not including, the next occurrence of ``end`` after it."""
    t = F[path]
    assert t.count(start) == 1, (path, start)
    i = t.index(start)
    j = t.index(end, i + len(start))
    F[path] = t[:i] + t[j:]


def jets(root):
    p = 't3toolbox/backend/jets.py'
    cut_def(root, p, 'def derivatives_to_taylor(\n', 'def taylor_to_derivatives(\n')
    cut_def(root, p, 'def taylor_to_derivatives(\n', 'def probe_derivatives_to_taylor(\n')
    cut_def(root, p, 'def _require_kind(kind: str) -> None:\n', 'def _lowest_precision_dtype(\n')
    cut_def(root, p, 'def _arrays(kind: str, value: typ.Any) -> typ.List[typ.Any]:\n', 'def _factorials(\n')
    cut_def(root, p, 'def _scale_slots(\n', 'def _taylor_block_weight(\n')
    edit(root, p, [
        ("_KINDS = ('probe', 'apply', 'entries')\n\n\n", ''),
        ("    'derivatives_to_taylor',\n    'taylor_to_derivatives',\n", ''),
        # the module docstring: the kind is in the name of every function that depends on it
        ("""**The kind is in the name** of each function of the two weights whose computation, or the check of its arguments,
depends on it: the data metrics, the dual-jet converters and the preparation of derivative data are ``probe_*`` and
``apply_*`` functions (and :py:func:`entries_data_metric`); the other functions that depend on it take ``kind``
(below). A ``probe_*`` function takes one array per mode, a tuple or a list, and returns a tuple; a single array (probe
values packed for the uniform layout) raises a ``TypeError`` naming
:py:func:`~t3toolbox.backend.packing.unpack_vectors`, except in :py:func:`probe_data_metric`, which also takes
one packed array, ``(d,) + F + ... + (N,)``, and returns that form. An ``apply_*`` function takes one array whose
leading axes are the jet axes. The entries kind has data and no jets: it has a metric and no converter.

**``kind`` says which type an object is of**, in every function that takes it; the object itself is never
looked at to decide it. For ``'probe'`` the functions that compute (:py:func:`derivatives_to_taylor`,
:py:func:`taylor_to_derivatives`) go over the modes along the first axis of the object and return a tuple, one
array per mode. So a tuple, a list, and an array packed for the uniform layout, ``(d,) + F + W + ... + (N,)``,
are all taken mode by mode, and the packed array gives what ``tuple(packed)`` gives (``xnp.stack`` packs the
result again). For ``'apply'`` and ``'entries'`` the object is one array whose leading axes are the jet axes. An
object of the other type than ``kind`` says is not guarded against: a tuple given with ``kind='apply'`` is made
into one array, which fails where the modes differ in size and otherwise reads the mode axis as a jet axis. The
entries kind takes ``order = ()`` only (its sample, an integer index, cannot carry jets): any other jet shape
raises, and with ``()`` these functions return its data as they are.
""", """**The kind is in the name** of every function whose computation, or the check of its arguments, depends on it: the
data metrics, the dual-jet converters, the derivative converters and the preparation of derivative data are
``probe_*`` and ``apply_*`` functions (and :py:func:`entries_data_metric`); no function takes a ``kind``. A
``probe_*`` function takes one array per mode, a tuple or a list, and returns a tuple; a single array (probe values
packed for the uniform layout) raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`,
and the frontend's ``PackedVectors`` is told its ``.unpack()``, except in :py:func:`probe_data_metric`, which also
takes one packed array, ``(d,) + F + ... + (N,)``, and returns that form. An ``apply_*`` function takes one array
whose leading axes are the jet axes; a tuple, a list or a ``PackedVectors`` (one array per mode: probe data) raises a
``TypeError`` naming its ``probe_*`` twin. The entries kind has data and no jets: it has a metric and no converter,
and its data are given to a fit as they are.
"""),
        ("""  converts them before fitting: :py:func:`derivatives_to_taylor`, :py:func:`taylor_to_derivatives`,
  :py:func:`derivative_block_weight_to_taylor`, and""",
         """  converts them before fitting: :py:func:`probe_derivatives_to_taylor`, :py:func:`apply_derivatives_to_taylor`,
  their reverses :py:func:`probe_taylor_to_derivatives`, :py:func:`apply_taylor_to_derivatives`,
  :py:func:`derivative_block_weight_to_taylor`, and"""),
        (""">>> print(jets.derivatives_to_taylor('apply', order, y_derivatives)[:, 0].tolist())""",
         """>>> print(jets.apply_derivatives_to_taylor(order, y_derivatives)[:, 0].tolist())"""),
        (""">>> y_back = jets.taylor_to_derivatives('apply', order, jets.derivatives_to_taylor('apply', order, y_derivatives))""",
         """>>> y_back = jets.apply_taylor_to_derivatives(order, jets.apply_derivatives_to_taylor(order, y_derivatives))"""),
        (""">>> in_derivatives = objective(block_derivatives, jets.taylor_to_derivatives('apply', order, z), y_derivatives)""",
         """>>> in_derivatives = objective(block_derivatives, jets.apply_taylor_to_derivatives(order, z), y_derivatives)"""),
        # _read_block_weight: a PackedVectors is a container of the wrong kind too
        ("""    if isinstance(block_weight, (tuple, list)):
        raise TypeError('%s: the block weight is one array of the block shape %s (a number for entries), the same on '""",
         """    if isinstance(block_weight, (tuple, list)) or _is_packed_vectors(block_weight):
        raise TypeError('%s: the block weight is one array of the block shape %s (a number for entries), the same on '"""),
        # _probe_pairs: the words of packing._ragged_refusal_end; a PackedVectors named in the metric's two forms
        ("""    order = contractions._read_order(order, name)
    F, m = tuple(n + 1 for n in order), len(order)
    unpack = ('a single array (packed for the uniform layout) is refused: unpack it with '
              'packing.unpack_vectors(packed, mode_sizes)')
    if isinstance(r, (tuple, list)):
        d = len(r)
        if d == 0:
            raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(r).__name__))
        for i, r_X in enumerate(r):
            _read_jet_axes(r_X, F, 0, 1, name, '%s (mode %d)' % (what, i))
        _read_block_weight(block_weight, (d,) + F, 'probe', order, name)
        if full_weight is not None:
            if not isinstance(full_weight, (tuple, list)):
                raise TypeError('%s: the full weight is in the form of %s, a tuple or a list of d = %d arrays; %s'
                                % (name, what, d, unpack if ragged_only else 'pack both, or neither'))""",
         """    order = contractions._read_order(order, name)
    F, m = tuple(n + 1 for n in order), len(order)
    if ragged_only:                                         # the converters: the ragged form only
        _require_ragged(r, name, what)
    elif _is_packed_vectors(r):                             # the metric takes both forms: either way out
        raise TypeError('%s: %s is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors '
                        '(its .unpack() is the ragged form, its .array the packed one)' % (name, what))
    if isinstance(r, (tuple, list)):
        d = len(r)
        if d == 0:
            raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(r).__name__))
        for i, r_X in enumerate(r):
            _read_jet_axes(r_X, F, 0, 1, name, '%s (mode %d)' % (what, i))
        _read_block_weight(block_weight, (d,) + F, 'probe', order, name)
        if full_weight is not None:
            if not isinstance(full_weight, (tuple, list)):
                raise TypeError('%s: the full weight is in the form of %s, a tuple or a list of d = %d arrays%s'
                                % (name, what, d, packing._ragged_refusal_end(full_weight)
                                   if ragged_only or _is_packed_vectors(full_weight) else '; pack both, or neither'))"""),
        ("""    if ragged_only:
        raise TypeError('%s: %s is one array per mode, a tuple or a list of d; %s' % (name, what, unpack))
    _read_jet_axes(r, F, 1, 1, name, what)
    _read_block_weight(block_weight, (int(np.shape(r)[0]),) + F, 'probe', order, name)
    if full_weight is not None:
        if isinstance(full_weight, (tuple, list)):
            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a %s (pack both, or '
                            'neither)' % (name, what, type(full_weight).__name__))""",
         """    _read_jet_axes(r, F, 1, 1, name, what)
    _read_block_weight(block_weight, (int(np.shape(r)[0]),) + F, 'probe', order, name)
    if full_weight is not None:
        if isinstance(full_weight, (tuple, list)):
            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a %s (pack both, or '
                            'neither)' % (name, what, type(full_weight).__name__))
        if _is_packed_vectors(full_weight):
            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a PackedVectors (its '
                            '.array is the packed array)' % (name, what))"""),
        # _apply_pair: the one reader of an object with no mode axis
        ("""    for role, value in ((what, r), ('the full weight', full_weight)):
        if isinstance(value, (tuple, list)):
            raise TypeError('%s: %s of the %s kind is one array, never a tuple or a list; got a %s'
                            % (name, role, kind, type(value).__name__))
""", """    for role, value in ((what, r), ('the full weight', full_weight)):
        _require_one_array(value, kind, name, role)
"""),
        # _prepare_derivative_data: the readers and the array-level core
        ("""        if kind == 'probe':
            if not isinstance(value, (tuple, list)):
                raise TypeError('%s: %s is one array per mode, a tuple or a list of d; a single array (packed for the '
                                'uniform layout) is refused: unpack it with packing.unpack_vectors(packed, '
                                'mode_sizes)' % (name, what))
            if len(value) == 0:
                raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(value).__name__))
            for i, value_X in enumerate(value):
                _read_jet_axes(value_X, F, 0, 1, name, '%s (mode %d)' % (what, i))
        else:
            if isinstance(value, (tuple, list)):
                raise TypeError('%s: %s of the apply kind is one array, never a tuple or a list; got a %s'
                                % (name, what, type(value).__name__))
            _read_jet_axes(value, F, 0, 0, name, what)""",
         """        if kind == 'probe':
            _require_probe_data(value, F, name, what)
        else:
            _require_one_array(value, 'apply', name, what)
            _read_jet_axes(value, F, 0, 0, name, what)"""),
        ("""    y_taylor = _scale_slots(kind, y, order, True, xnp)
    if block_weight is None:
        dtype = _lowest_precision_dtype(xnp, *_arrays(kind, y_taylor))""",
         """    taylor = lambda value: (tuple(_factorial_scaled(value_X, order, True, xnp) for value_X in value)
                            if kind == 'probe' else _factorial_scaled(value, order, True, xnp))
    y_taylor = taylor(y)
    if block_weight is None:
        dtype = _lowest_precision_dtype(xnp, *(y_taylor if kind == 'probe' else [y_taylor]))"""),
        ("""    validation_taylor = None if validation is None else _scale_slots(kind, validation, order, True, xnp)""",
         """    validation_taylor = None if validation is None else taylor(validation)"""),
        # the docstrings that name a deleted function, or K1's old refusal words
        ("""    tensor are Taylor coefficients too; :py:func:`taylor_to_derivatives` converts them back.""",
         """    tensor are Taylor coefficients too; :py:func:`probe_taylor_to_derivatives` converts them back."""),
        ("""        block_weight = equalizing_weight(data_block_norms('probe', order, y_taylor))""",
         """        block_weight = equalizing_weight(probe_data_block_norms(order, y_taylor))"""),
        ("""    validation data; the data come back as tuples. A single array (data packed for the uniform layout) raises a
    ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`: prepare the data ragged, then
    pack. Each array leads with ``F`` exactly; nothing else of its shape is read. The block weight returned is a new
""", """    validation data; the data come back as tuples. A single array (data packed for the uniform layout) raises a
    ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`, and the frontend's ``PackedVectors``
    is told its ``.unpack()``: prepare the data ragged, then pack. Each array leads with ``F`` exactly; nothing else
    of its shape is read. The block weight returned is a new
"""),
        ("""    prepare_apply_derivative_data
    derivative_block_weight_to_taylor
    derivatives_to_taylor
""", """    prepare_apply_derivative_data
    derivative_block_weight_to_taylor
    probe_derivatives_to_taylor
"""),
        ("""    conversion, on the Taylor data, for instance ``equalizing_weight(data_block_norms('probe', order, y))``, a block""",
         """    conversion, on the Taylor data, for instance ``equalizing_weight(probe_data_block_norms(order, y))``, a block"""),
        ("""    packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.unpack_vectors`: the converters work on the ragged form, and packing
    comes last. **The weights** are :py:func:`probe_data_metric`'s and are checked as it checks them: the block
""", """    packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.packing.unpack_vectors`, and the frontend's ``PackedVectors`` is told its
    ``.unpack()``: the converters work on the ragged form, and packing comes last. **The weights** are
    :py:func:`probe_data_metric`'s and are checked as it checks them: the block
"""),
        # affine_jet: a PackedVectors, in either place, named
        ("""    m = len(directions)
    if m == 0:
        return ww if is_ndarray(ww) else tuple(ww)""",
         """    for j, value in enumerate((ww,) + directions):
        if _is_packed_vectors(value):
            raise TypeError('affine_jet: %s is a tuple or a list of d arrays (ragged) or one packed array; got a '
                            'PackedVectors (its .unpack() is the ragged form, its .array the packed one)'
                            % ('ww' if j == 0 else 'direction %d' % (j - 1)))
    m = len(directions)
    if m == 0:
        return ww if is_ndarray(ww) else tuple(ww)"""),
    ])
    # The dual-jet docstrings of K1 that name only unpack_vectors (probe_dual_jet_to_jet's) gain the frontend's fix;
    # derivative_block_weight_to_taylor's own reader refuses a PackedVectors as it refuses a tuple:
    edit(root, p, [
        ("""    if block_weight is None or isinstance(block_weight, (tuple, list)):
        raise TypeError('derivative_block_weight_to_taylor: it converts a block weight chosen for derivative '""",
         """    if block_weight is None or isinstance(block_weight, (tuple, list)) or _is_packed_vectors(block_weight):
        raise TypeError('derivative_block_weight_to_taylor: it converts a block weight chosen for derivative '"""),
        ("""    mode, and a single array raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`
    (on a packed array the padding of a full weight would divide by zero).""",
         """    mode, and a single array raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.packing.unpack_vectors`
    (the frontend's ``PackedVectors`` its ``.unpack()``; on a packed array the padding of a full weight would divide
    by zero)."""),
    ])


jets(sys.argv[1])
F.write()
