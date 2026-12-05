"""K3 part A, step 4: the refusers (plan §1 step 4; prose §0, §2, §3, §5.1 to §5.6, §5.4 (d), §5.7 (f), (g), §5.14,
§7; note §3.2 to §3.7, §3.13, D1, D2, D13, D14, D17 to D24).

The order on every path that reads an index: the container, then the count, then the reader (whose return is the index
from then on), then the use; on the 18 faces the layer check before everything.

    python3 step4.py TREE
"""
import ast
import sys
import textwrap

from _edit import Files, fence, header, refill as _refill, sub, wrap

F = Files(sys.argv[1])
BOOL = ('a member is not of an integer dtype', 'a member is not of an integer dtype (a bool included)')   # §7
UNPACK = '; for one packed array use packing.unpack_vectors(packed, mode_sizes)'                         # C1, E2, A2


def refill(t, old, new):
    return _refill(t, old, new, keep_literals=True)


def sig(t, where):
    '''The signature of prose §3's block headed ``where`` (`file:line` `name`), pasted over the tree's.'''
    name = where.split('`')[-1]
    return sub(t, header(t, name), fence('#### `%s' % where).rstrip('\n') + '\n', where)


def add_import(t, after, line):
    return sub(t, after, after + line)


def comment_lines(code, col, text):
    '''A code line with its comment at column ``col``, the comment wrapped at 120 and continued under its first line
    (``#   ``), as the signature style continues a comment.'''
    width = 120 - col
    words = textwrap.wrap(text, width - 2, break_long_words=False, break_on_hyphens=False)
    out = [code.ljust(col) + '# ' + words[0]]
    rest = textwrap.wrap(' '.join(words[1:]), width - 4, break_long_words=False, break_on_hyphens=False)
    out += [' ' * col + '#   ' + w for w in rest]
    return '\n'.join(out)


def para_sub(t, first, last, old, new, subsequent=None):
    '''Replace ``old`` by ``new`` in the lines from the one holding ``first`` to the one holding ``last`` (each found
    once), re-wrapped at 120 with the first line's indentation: for a paragraph that ``refill`` cannot bound (a
    numpydoc entry, a markdown list item, whose continuation lines take ``subsequent``).'''
    lines = t.split('\n')
    i, = [k for k, line in enumerate(lines) if first in line]
    j = next(k for k in range(i, len(lines)) if last in lines[k])
    indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    joined = ' '.join(line.strip() for line in lines[i:j + 1])
    assert joined.count(old) == 1, ('para_sub', old[:80])
    lines[i:j + 1] = wrap(joined.replace(old, new), 120, True, initial_indent=indent,
                          subsequent_indent=indent if subsequent is None else subsequent)
    return '\n'.join(lines)


# =============================================================== backend/sampling_variables.py (§5.1, §3)
P = 't3toolbox/backend/sampling_variables.py'
t = F[P]
assert '_require_layout' not in t, 'built already'
t = add_import(t, 'import t3toolbox.backend.contractions as contractions\n',
               'import t3toolbox.backend.packing as packing\n')
t = sub(t, '\nimport functools\nimport typing as typ\n', '\nimport functools\nimport numbers\nimport typing as typ\n')
# (a) the module docstring, the entries kind
t = sub(t, """**The entries kind** is the apply kind at the unit vectors ``e_index``, with no jets (``order = ()`` only). Its sample
is the integer ``index``, ``(d,) + W``, which is neither counted for the dtype nor cast. Its rows are derived from the
apply kind's by one declared table of steps:
""", fence('**(a) The module docstring, the entries kind (`:194-196`).**'))
# (b) the stacks, and the paragraph added after them
t = refill(t, '(after its jet axes; for entries off ``index``)',
           '(after its jet axes; for entries off ``index[0]``, or the axes of a packed ``index`` after its first)')
t = sub(t, '\n\n**The uniform layout.** A uniform frame is',
        '\n\n' + fence('**(b) The module docstring, the stacks (`:294`)') + '\n**The uniform layout.** A uniform frame is')
# (c) _read_setting: the signature (§3), W off sample[0] for a ragged index, the comment (M8)
t = sub(t, """        stores:           typ.Dict[str, typ.Sequence[NDArray]],   # D, U, L, R; or on a corewise point D, L only
        sample:           typ.Any,                  # the input jets; or the entries kind's index, (d,)+W
        order:            typ.Tuple[int, ...],
""", fence('#### `backend/sampling_variables.py:1061` `_read_setting`'))
t = sub(t, """    if kind == 'entries':                               # the grid points, (d,) + W: no jets
        F_in, W = ((),) * len(D), tuple(np.shape(sample)[1:])
""", """    if kind == 'entries':                               # the grid points, len=d (ragged) or (d,)+W (uniform): no jets
        F_in = ((),) * len(D)
        W = tuple(np.shape(sample[0]) if isinstance(sample, (tuple, list)) else np.shape(sample)[1:])
""")
# (c') _uniform_index: the dtype first (R1u), its docstring
t = sub(t, '''    """The entries kind's index on a padded ``D``: as on the ragged layout, a numpy index outside ``[-N_i, N_i)``
    raises an ``IndexError`` (on the padded layout it would read a masked column, a silent zero), and a negative one
    counts from ``N_i``, not from the padded ``N``. A jax index (maybe traced) cannot be checked: one out of range
    reads a zero column."""
    sizes = np.asarray(shape).reshape((len(shape),) + (1,) * (np.ndim(index) - 1))
''', fence("**(c') `_uniform_index`**") + """    dtype = np.dtype(index.dtype) if is_ndarray(index) else np.asarray(index).dtype     # the dtype only: under jit too
    if not np.issubdtype(dtype, np.integer):                                            # bool is not an np.integer
        raise ValueError('sampling_variables: the entries index must be an integer array; got dtype %s' % dtype)
    sizes = np.asarray(shape).reshape((len(shape),) + (1,) * (np.ndim(index) - 1))
""")
# (d) _check_stacks: the signature (§3); the docstring re-filled from "operand." to "Its cost"
t = sub(t, """        stores:   typ.Dict[str, typ.Sequence[NDArray]],     # D, U, L, R; or on a corewise point D, L
        sample:   typ.Any,                                  # the input jets; or the entries kind's index
        Vc:       typ.Optional[typ.Sequence[NDArray]],
""", fence('#### `backend/sampling_variables.py:1100` `_check_stacks`'))
OLD_D = """    operand. ``y`` and the two weights are checked by ``_check_y``, ``_check_full_weight`` and ``_check_block_weight``
    (where they allow a size of 1, it is meant), the jet sizes by the checkers of :py:mod:`t3toolbox.backend.jets`. Its
    cost is about ``5d`` comparisons of short integer tuples per call, at trace time only under ``jit``. (A removable
"""
NEW_D = fence('**(d) `_check_stacks` (`:1103`, `:1116-1119`).**')
NEW_D = ' '.join(NEW_D.split()).replace('Its cost is about ``5d`` comparisons ...', '')
NEW_D = ('operand. ' + NEW_D + 'Its cost is about ``5d`` comparisons of short integer tuples per call, at trace time '
         'only under ``jit``. (A removable')
t = sub(t, OLD_D, '\n'.join('    ' + w for w in textwrap.wrap(NEW_D, 116, break_long_words=False,
                                                                 break_on_hyphens=False)) + '\n')
# (e) _data_space_arrays: the comment, the docstring; E4b a TypeError
t = sub(t, """        value:    typ.Any,                  # of the type of z: probe len=d (or a mode-leading array); else one array
""", comment_lines('        value:    typ.Any,', 44,
                   'of the type of z: probe len=d (ragged) or (d,)+... (uniform); else one array') + '\n')
t = sub(t, """    '''The arrays of a data-space object (``y``, the full weight) and the shape each must have: for probe exactly
    ``d`` arrays (a tuple, a list, or one array whose first axis is the mode), each ``F + W + C`` and the mode
    edge (``N_i`` ragged, ``N`` packed); for apply one array ``F + W + C``, for entries ``W + C``; a tuple or a
    list for apply or entries raises. Structural, static.'''
""", fence('**(e) `_data_space_arrays` (`:1181`, `:1184-1187`).**'))
t = sub(t, """        if isinstance(value, (tuple, list)):
            raise ValueError('sampling_variables: %s of the %s kind is one array, of the type of z; got a %s'""",
        """        if isinstance(value, (tuple, list)):
            raise TypeError('sampling_variables: %s of the %s kind is one array, of the type of z; got a %s'""")
# (f) _check_form: the docstring; E5, a held per-mode variable given as one array on a ragged frame
t = sub(t, """    '''``value`` has the form of ``expected``: one array of the shape ``expected`` (a tuple of ints), or a
    sequence of the length of ``expected`` (a tuple of such), entry by entry.'''
""", fence('**(f) `_check_form` (`:1344-1346`'))
# E5's words (decision 107): the count the variable has; "one per mode" and unpack_vectors only for the per-mode
# objects of the type of z, for which they are true (a bond variable has d + 1 arrays, a site variable one per core)
t = sub(t, "def _check_form(where: str, value: typ.Any, expected: typ.Any) -> None:\n",
        "def _check_form(where: str, value: typ.Any, expected: typ.Any, per: typ.Optional[str] = None) -> None:\n")
t = sub(t, """    if not isinstance(value, (tuple, list)) or len(value) != len(expected):
        raise ValueError('sampling_variables: the held %s must be a tuple of %d; got %s'""",
        """    if is_ndarray(value):                               # an indexed variable, held on a ragged frame: the container
        if per == 'mode':                               # of the type of z: the per-mode form unpack_vectors gives
            raise TypeError('sampling_variables: on a ragged frame the held %s (the c of a transpose, the r of a '
                            'Hessian) is a tuple or a list of %d arrays, one per mode%s; got one array (packed)'
                            % (where, len(expected), packing._UNPACK))
        raise TypeError('sampling_variables: on a ragged frame the held %s is a tuple or a list of %d %s; got one '
                        'array (packed)' % (where, len(expected), _PER[per]))
    if not isinstance(value, (tuple, list)) or len(value) != len(expected):
        raise ValueError('sampling_variables: the held %s must be a tuple of %d; got %s'""")
t = sub(t, """    for i, (item, shape) in enumerate(zip(value, expected)):
        _check_form('%s[%d]' % (where, i), item, shape)


def _check_held(held: 'HeldVariables', setting: _Setting) -> None:
    '''Every filled slot has the form and the shapes of the table. Structural: raises a ``ValueError``.'''
    for name in held.keys():
        _check_form(name, held[name], _expected(name, setting))
""", """    for i, (item, shape) in enumerate(zip(value, expected)):
        _check_form('%s[%d]' % (where, i), item, shape, 'site' if per == 'blocks' else None)


# What a held variable's tuple runs over, in the words of E5's message (a per-mode variable has its own message).
_PER = {'site': 'arrays, one per core',
        'bond': 'arrays, one per bond (the two ends included)',
        'blocks': 'tuples (the blocks of the Tucker cores, those of the TT cores)'}


def _per(name: str, kind: str) -> typ.Optional[str]:
    '''What a held variable's tuple runs over: its index in the shape table (``'mode'``, ``'site'``, ``'bond'``),
    ``'blocks'`` for the pair of ``g``, ``JtJp`` and ``Kp``; None for a variable held as one array.'''
    if name in ('g', 'JtJp', 'Kp'):
        return 'blocks'
    if name in ('f', 'r_block_sumsq', 'Jp_norm_sq'):
        return None
    index = _entry(name, kind)[0]
    return None if index == 'one' else index


def _check_held(held: 'HeldVariables', setting: _Setting) -> None:
    '''Every filled slot has the form and the shapes of the table. Structural: raises a ``ValueError`` (a ``TypeError``
    for an indexed variable given as one array on a ragged frame).'''
    for name in held.keys():
        _check_form(name, held[name], _expected(name, setting), _per(name, setting.kind))
""")
# (g) _require_layout, after frame_form
REQ = fence('**(g) `_require_layout` (new, after `frame_form`; private).**')
t = sub(t, """    return ('uniform' if uniform else 'ragged'), counts[uniform, len(frame)]


def sampling_variables(""", """    return ('uniform' if uniform else 'ragged'), counts[uniform, len(frame)]


""" + REQ + """    if frame_form(frame)[0] == layout:
        return
    if layout == 'ragged':
        raise TypeError("%s is the ragged layer's function: its point or frame is tuples of cores (a "
                        "TuckerTensorTrain's .data, a T3Frame's); got a uniform one (supercores); for a uniform object "
                        'call %s' % (function, twin))
    raise TypeError("%s is the uniform layer's function: its point or frame is supercores (a "
                    "UniformTuckerTensorTrain's .data, a UT3Frame's); got a ragged one (tuples of cores); for a ragged "
                    'object call %s' % (function, twin))


""" + fence("**(h) The oracle's own sums read the sample by the engine's rule") + """

def sampling_variables(""")
# (h) sampling_variables: the signature line of sample (§3), the texts
t = sub(t, """        sample:            typ.Any,                          # ww: P_in_i⊗V_i, the input jets, len=d,
                                                             #   elm_shape=F_in_i+W+(Ni,);
                                                             #   entries: index^d, shape=(d,)+W, int
""", fence('#### `backend/sampling_variables.py:1778` `sampling_variables`'))
H = '**(h) `sampling_variables`.**'
t = sub(t, """    The engine checks what it needs in order to run, and nothing more: an unknown kind or name raises; a jet shape
    that is not a tuple of nonnegative integers raises; an entries call with jets raises; a wanted variable whose
    argument is missing raises (``r`` without ``y`` or a held ``r``), and so does a held variable of the wrong
    shape. The stacks are checked: every core, ``Vc`` and every input has exactly the ``C`` of ``D[0]`` and the ``W`` of
    ``w[0]``, and every direction the ``K + C`` of the first (a size-1 axis would broadcast silently); ``y`` has
    ``z``'s shape but for ``C`` axes of 1, the full weight ``z``'s shape but for ``W`` and ``C`` axes of 1, the
    ``d`` arrays of a probe ``y`` or full weight agree in everything but the edge, and the block weight has the
    block shape exactly, or a ``ValueError`` (a block weight given as a tuple or a list: a ``TypeError``). It does
    not check the mode sizes of the sample against the frame's or the jet
    sizes (the checkers of :py:mod:`t3toolbox.backend.jets`), and nothing numerical: four inconsistent stores give a wrong answer, with no
    error.
""", fence(H, 0))
t = sub(t, """    sample: sequence of NDArray, or NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, with ``len(order)`` leading jet axes. For
        ``'entries'``, the grid points ``index``: integer, ``shape=(d,)+W`` (never cast, and not counted for the
        dtype). On the uniform layout the input jets may come packed, ``(d,)+F_in+W+(N,)``, or ragged (the engine packs
        them).
""", fence(H, 1))
t = para_sub(t, 'a stack): probe ``len=d`` (a tuple, a list, or one array', 'may come ragged (packed here) or packed,',
             'probe ``len=d`` (a tuple, a list, or one array whose first axis is the mode),',
             'probe ``len=d`` (a tuple or a list on the ragged layout),')
t = sub(t, """    Raises
    ------
    ValueError
        For what the engine cannot run, as listed above.
    TypeError
        If ``order`` is not a tuple of integers, or ``held`` is not a ``HeldVariables``.
""", fence(H, 2))
t = sub(t, """    The entries kind, at integer grid points ``index`` (``(d,) + W``, no jets): ``apply`` at the unit vectors.

    >>> from t3toolbox.backend.jets import index_to_one_hot
    >>> index = np.array([[0, 3, 3], [1, 1, 4], [5, 0, 2]])                # (d,) + W, W = (3,)
    >>> z, xi = sv.sampling_variables('entries', frame, index, ('z', 'xi'))
    >>> print(z.shape, [x.shape for x in xi])                             # the leaves are columns of D
    (3,) [(3, 2), (3, 3), (3, 2)]
    >>> (z1,) = sv.sampling_variables('apply', frame, index_to_one_hot(index, N), ('z',))
    >>> print(bool(np.allclose(z, z1)))
    True
""", fence(H, 3))
# the engine's ragged entry (note §3.4, D19, decision 100): the containers (E1, E2, E4), then the count (E3), then
# the reader, whose return is the index from then on (D23); the uniform count as before (until K5)
t = sub(t, """    if kind == 'entries':                               # the index's length d: what the engine reads the sample by
        d = len(frame[0])
        if np.ndim(sample) < 1 or np.shape(sample)[0] != d:
            raise ValueError""", """    d = len(frame[0])
    if not uniform:                                     # the ragged layout takes sequences only, refused on entry
        _require_ragged_sample(kind, sample, d)         # the container, then an index's count
        for what, given in (('y', y), ('the full weight', full_weight)):
            if kind == 'probe' and given is not None and packing._form(given) != 'ragged':
                raise TypeError('sampling_variables: on a ragged frame %s of the probe kind is a tuple or a list of d '
                                'arrays, one per mode%s; got %s' % (what, packing._UNPACK, packing._given(given)))
        if kind == 'entries':                           # then the members: read once, kept as a tuple
            sample = packing._require_index_members(sample, 'sampling_variables: ')
    elif kind == 'entries':                             # the index's length d: what the engine reads the sample by
        if np.ndim(sample) < 1 or np.shape(sample)[0] != d:
            raise ValueError""")
t = sub(t, """    values.update({name: xnp.asarray(inputs[name]) for name in (read & set(inputs)) & _INTEGER_ARGUMENTS})
""", """    values.update({name: inputs[name] if isinstance(inputs[name], tuple) else xnp.asarray(inputs[name])
                   for name in (read & set(inputs)) & _INTEGER_ARGUMENTS})     # a ragged index: the reader's tuple
""")
F[P] = t

# =============================================================== backend/sampling_steps.py: w_one_hot_step (§5.2)
P = 't3toolbox/backend/sampling_steps.py'
t = F[P]
t = add_import(t, 'import t3toolbox.backend.jets as jets\n', 'import t3toolbox.backend.packing as packing\n')
old = header(t, 'w_one_hot_step') + """    '''The entries kind's input vectors, by their definition: the one-hot vectors ``e_index[i]``
    (:py:func:`~t3toolbox.backend.jets.index_to_one_hot`, so its index semantics: a numpy index outside ``[-N_i, N_i)``
    raises an ``IndexError``, as the gather does), in the dtype of ``D`` (the result dtype, ``D`` being cast). Made only
    when ``'w'`` is wanted: nothing else reads it.'''
"""
t = sub(t, old, fence('### 5.2 `backend/sampling_steps.py`'))
t = sub(t, """    vectors = jets.index_to_one_hot(index, [np.shape(B)[-1] for B in D])
""", """    members = index if isinstance(index, (tuple, list)) else packing.unpack_index(index)     # uniform: (d,)+W
    vectors = jets.index_to_one_hot(members, [np.shape(B)[-1] for B in D])
""")
F[P] = t

# =============================================================== backend/jets.py: index_to_one_hot (§2, §5.3 (e), §3)
P = 't3toolbox/backend/jets.py'
t = F[P]
t = sub(t, '\nimport typing as typ\n', '\nimport numbers\nimport typing as typ\n')
t = sig(t, 'backend/jets.py:1596` `index_to_one_hot')
S2 = '## 2. `jets.index_to_one_hot`'
before, after = fence(S2, 1), para_sub(fence(S2, 2), 'has not one member per mode', 'has not one member per mode', *BOOL)
for b, a in zip(before.split('...\n'), after.split('...\n')):
    t = sub(t, b, a)
t = sub(t, """    >>> import numpy as np
    >>> from t3toolbox.backend.jets import index_to_one_hot
    >>> index = np.array([[0, 2], [1, -1]])                   # (d,) + W: d = 2, W = (2,)
    >>> e = index_to_one_hot(index, (3, 4))
    >>> print([x.shape for x in e], e[0].dtype)
    [(2, 3), (2, 4)] float64
    >>> print(e[0].tolist(), e[1].tolist())
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    An index outside the grid has no one-hot vector (structural gotcha):

    >>> index_to_one_hot(np.array([[0, 3], [1, 0]]), (3, 4))      # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    IndexError: index_to_one_hot: mode 0 has the index or indices [3], outside [-3, 3)
""", fence(S2, 3))
t = refill(t, 'The vectors are numpy for a numpy index and jax for a jax index (a traced one included),',
           'The vectors are numpy when every member is numpy (or a Python integer or list), and jax when a member is or '
           'holds a jax array (a traced one, or a list of traced scalars, included),')
t = refill(t, '``e_index + s pp``. It is also the sample of a tensor with some discrete modes beside continuous ones.',
           '``e_index + s pp``. It is also the sample of a tensor with some discrete modes beside continuous ones. The '
           "index is a tuple or a list of ``d`` members (a tuple of them is numpy's multi-index): one array of shape "
           '``(d,) + W`` is refused, ``tuple(index)`` makes it one.')
t = sub(t, """    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)
    if not is_ndarray(index):
        index = np.asarray(index)
    if not np.issubdtype(index.dtype, np.integer):
        raise ValueError('index_to_one_hot: the index is of an integer dtype; got %s' % (index.dtype,))
    if index.ndim < 1 or index.shape[0] != len(shape):
        raise ValueError('index_to_one_hot: the index has one row per mode, %d; got the shape %s'
                         % (len(shape), tuple(index.shape)))
""", """    if packing._form(index) != 'ragged':                # the container, the count, the members (read once)
        raise TypeError("index_to_one_hot: the index is a tuple or a list of d integer arrays, each of shape W "
                        "(numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got %s"
                        % packing._given(index))
    if len(index) != len(shape):
        raise ValueError('index_to_one_hot: the index has one member per mode, len(shape) = %d; got %d'
                         % (len(shape), len(index)))
    index = packing._require_index_members(index, 'index_to_one_hot: ')
    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)
""")
F[P] = t

# =============================================================== backend/packing.py: _check_against_z (§5.4 (d); K1, K2)
P = 't3toolbox/backend/packing.py'
t = F[P]
t = sub(t, """        value:     typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],   # y or the full weight: probe len=d,
                                                                                #   or one array; else one array
""", comment_lines('        value:     typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number],', 80,
                   'y or the full weight: probe len=d (read mode by mode) or packed (read whole); else one array')
        + '\n')
t = refill(t, 'for the old checkers of :py:mod:`~t3toolbox.backend.jets` and the batch\'s ``check`` that use it,',
           "for the batch's ``check``, which calls them,")
t = sub(t, """    ``expected`` says how ``value`` is read: one shape, ``value`` one array read whole (apply; entries; a probe object
    packed for a uniform frame, against ``(d,) + F + W + C + (N,)``); ``d`` shapes, a probe object read mode by mode (a
    tuple or a list of exactly ``d`` arrays, or one array along its first axis, of length exactly ``d``), each mode
    against its own edge. The caller reads the shapes: off a ragged sample (this module's checkers;
    ``jets._check_of_type_of_z``) or off the frame (the oracle). A ``ValueError`` naming the mode and the shapes. The
    engine states the same rule for itself, in its own words, in ``sampling_variables._check_y`` and
    ``_check_full_weight``.'''
""", fence('**(d) `_check_against_z`\'s docstring (`:828-847`).**'))
t = sub(t, """        if isinstance(value, (tuple, list)):
            count = len(value)
        else:
            count = int(np.shape(value)[0]) if np.ndim(value) >= 1 else None
        if count != d:
            raise ValueError('%s of the probe kind has exactly d = %d arrays, one per mode: a tuple, a list, or one '
                             'array whose first axis is the mode, of length d (a mode axis of 1 is not broadcast); got '
                             '%s' % (what, d, 'shape %s' % (tuple(np.shape(value)),) if count is None or not
                                     isinstance(value, (tuple, list)) else '%d arrays' % count))
""", """        if not isinstance(value, (tuple, list)):
            raise TypeError('%s of the probe kind is a tuple or a list of d arrays, one per mode (the ragged form)%s; '
                            'got %s' % (what, _UNPACK, _given(value)))
        if len(value) != d:
            raise ValueError('%s of the probe kind has exactly d = %d arrays, one per mode: a tuple or a list of '
                             'length d; got %d arrays' % (what, d, len(value)))
""")
t = sub(t, """            raise ValueError('%s of the %s kind is one array, of the type of z; got a %s of length %d'""",
        """            raise TypeError('%s of the %s kind is one array, of the type of z; got a %s of length %d'""")
F[P] = t

# =============================================================== backend/fitting.py (§5.7 (f), (g))
P = 't3toolbox/backend/fitting.py'
t = F[P]
t = refill(t, 'on a ragged frame every probe object mode by mode against ``N_i``, a mode-leading array included, as '
              'the engine reads it;',
           'on a ragged frame every probe object a tuple or a list, mode by mode against ``N_i``, as the engine reads '
           'it (one array: a ``TypeError``);')
t = refill(t, 'A ``ValueError`` (a ``TypeError`` for a block weight given as a tuple or a list)',
           'A ``ValueError`` (a ``TypeError`` for a wrong container: one array for a probe object on a ragged frame, a '
           'tuple or a list for apply or entries data or a block weight)')
t = refill(t, 'On a ragged frame, mode by mode (a tuple, a list, or one array read along its first axis):',
           'On a ragged frame, mode by mode:')
t = sub(t, """    if layout == 'ragged':                                  # mode by mode, a mode-leading array included
""", """    if layout == 'ragged':                                  # mode by mode: a tuple or a list
                                                            #   (the core refuses one array)
""")
t = sub(t, """        value:    typ.Any,                  # y or the full weight, of the type of z: probe a tuple or a list of d
                                            #   arrays, or one mode-leading array (packed or not); else one array; None
""", """        value:    typ.Any,                  # y or the full weight, of the type of z: probe a tuple or a list of d
                                            #   arrays (ragged), or one packed array; else one array; None
""")
t = refill(t, 'at ``1 + m`` in a mode-leading probe array', 'at ``1 + m`` in a packed probe array')
# (h) decision 111: the oracle's own sums read the sample by the engine's rule (prose §5.7 (h), revision 6)
H7 = '**(h) The oracle\'s own sums read the sample by the engine\'s rule'
t = sub(t, """        if 'y_block_sumsq' in want or 'f_resolution' in want:      # the terms once, for both sums
""", """        if 'y_block_sumsq' in want or 'f_resolution' in want:      # the terms once, for both sums
""" + fence(H7, 1))
t = refill(t, 'what the engine computes (``f``, ``r_block_sumsq``, ...) the engine masks, by a product.',
           'what the engine computes (``f``, ``r_block_sumsq``, ...) the engine masks, by a product. On a ragged frame '
           'these sums read the sample by the engine\'s rule, also when the engine is not asked (``y_block_sumsq`` '
           'alone): one array, an entries index or packed input jets, is the engine\'s ``TypeError``, and an index of '
           'another count its ``ValueError``.')
F[P] = t

# =============================================================== backend/entries.py (§5.5, §5.6 (a'), §3, §7)
P = 't3toolbox/backend/entries.py'
t = F[P]
t = sub(t, '\nimport typing as typ\n', '\nimport numbers\nimport typing as typ\n')
t = add_import(t, 'import t3toolbox.backend.apply as apply\n', 'import t3toolbox.backend.packing as packing\n')
t = sub(t, """from ``apply`` (its ambient transpose), never the reverse. See ``docs/entries_apply_probe.md``.
""", """from ``apply`` (its ambient transpose), never the reverse. See ``docs/entries_apply_probe.md``.

""" + fence('### 5.5 `backend/entries.py`', 0).rstrip('\n') + '\n')
for where in ('backend/entries.py:35` `t3_entries', 'backend/entries.py:63` `t3_entries_ambient_transpose',
              'backend/entries.py:88` `tv_entries', 'backend/entries.py:115` `tv_entries_transpose',
              'backend/entries.py:157` `t3_entries_corewise_tangent',
              'backend/entries.py:196` `t3_entries_corewise_transpose',
              'backend/entries.py:238` `t3_entries_corewise_hessian', 'backend/entries.py:287` `dense_entries'):
    t = sig(t, where)
t = sub(t, '    >>> index = np.array([[0, 3, 1], [4, 0, 2], [5, 1, 0]])                     # (d,) + W, W = (3,)\n',
        fence('**(b) The signature comments**', 0), count=6)
t = sub(t, """    >>> z = entries.t3_entries(x, index)
    >>> print(z.shape)
    (3,)
    '''
""", """    >>> z = entries.t3_entries(x, index)
    >>> print(z.shape)
    (3,)

""" + fence('**(b) The signature comments**', 1) + """    '''
""")
t = sub(t, """    ``index`` alone do not determine. Returns CP factors (see the apply version).
    '''
""", """    ``index`` alone do not determine. Returns CP factors (see the apply version).

""" + fence('**(d) `t3_entries_ambient_transpose`**') + """    '''
""")
t = sub(t, """    use_jax = tree_contains_jax((c, index))
    xnp, _, _ = get_backend(False, use_jax)
    index = xnp.array(index)
""", """    if packing._form(index) != 'ragged':                # the container, the count, the members (read once)
        raise TypeError("t3_entries_ambient_transpose: the index is a tuple or a list of d integer arrays, each of "
                        "shape W (numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got %s"
                        % packing._given(index))
    if len(index) != len(shape):
        raise ValueError('t3_entries_ambient_transpose: the index has one member per mode, len(shape) = %d; got %d'
                         % (len(shape), len(index)))
    index = packing._require_index_members(index, 't3_entries_ambient_transpose: ')
    use_jax = tree_contains_jax((c, index))
    xnp, _, _ = get_backend(False, use_jax)
""")
# dense_entries (e)
E = '**(e) `dense_entries`** (`:291-376`).'
t = sub(t, '    """Entries of a dense tensor: ``T[index[0], ..., index[d-1]]``, one number per sample.\n',
        '    """Entries of a dense tensor: ``T[index]``, numpy\'s multi-index, one number per sample.\n')
THIRD = ("The argument ``T`` is the tensor. The index is numpy's multi-index, a tuple or a list of ``d`` integer arrays "
         "of one shape ``W``, read as every function of this module reads it (the module docstring), so "
         "``dense_entries(T, idx)`` is ``T[idx]`` for an unstacked ``T``; members of two shapes, which numpy's own "
         "indexing would broadcast, and bool members, which it would read as a mask, are refused. Index semantics are "
         "numpy's: a negative index wraps; an out-of-range index raises under numpy and **clamps silently under "
         "jax**.")
t = sub(t, """    The argument ``T`` is the tensor. Index semantics are numpy's: a negative index wraps; an out-of-range index
    raises under numpy and **clamps silently under jax**.
""", '\n'.join('    ' + w for w in textwrap.wrap(THIRD, 116, break_long_words=False, break_on_hyphens=False)) + '\n')
params, raises = (piece.strip('\n') + '\n' for piece in fence(E, 0).split('    ...\n'))
params = para_sub(params, 'The tensor. shape=C+', 'are the stack ``C``.', 'are the stack ``C``.',
                'are the stack ``C``. With fewer members than ``T`` has modes, the leading modes are read as a stack, '
                'and ``dense_entries(x.to_dense(), idx)`` differs from ``x.entries(idx)``, which requires ``d`` '
                'members.')                                                                   # §7 (D21)
t = sub(t, """    T: NDArray
        The tensor. shape=C+(N0,...,N(d-1)); ``d`` is the length of ``index``.
    index: NDArray
        The grid points, one row per mode. dtype=int, shape=(d,)+W
""", params)
t = sub(t, """    Raises
    ------
    ValueError
        If the index has more rows than the tensor has axes.
""", raises)
t = sub(t, """    Entries at a stack of grid points; value-match against indexing:

    >>> import numpy as np
    >>> import t3toolbox.backend.entries as t3e
    >>> np.random.seed(0)
    >>> T = np.random.randn(10, 11, 12)
    >>> index = np.array([[3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5]])     # (d,)+W, W=(4,)
    >>> z = t3e.dense_entries(T, index)
    >>> print(z.shape)                           # one number per sample: W
    (4,)
    >>> print(bool(np.allclose(z, T[index[0], index[1], index[2]])))
    True

    A stacked tensor: ``W`` outer, ``C`` inner:

    >>> import numpy as np
    >>> import t3toolbox.backend.entries as t3e
    >>> np.random.seed(0)
    >>> T = np.random.randn(2, 10, 11, 12)       # C=(2,) stack on the tensor
    >>> index = np.array([[3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5]])
    >>> z = t3e.dense_entries(T, index)
    >>> print(z.shape)                           # W + C
    (4, 2)
    >>> print(bool(np.allclose(z, T[:, index[0], index[1], index[2]].T)))
    True
""", fence(E, 1))
t = sub(t, """    >>> T = np.random.randn(10, 11, 12)
    >>> index = np.array([[3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5]])
    >>> pp = [np.random.randn(4, N) for N in (10, 11, 12)]
""", """    >>> T = np.random.randn(10, 11, 12)
    >>> index = ([3, 0, 9, 9], [1, 10, 4, 4], [0, 11, 2, 5])
    >>> pp = [np.random.randn(4, N) for N in (10, 11, 12)]
""")
t = sub(t, """    xnp, _, _ = get_backend(True, tree_contains_jax((T, index)))
    T = xnp.asarray(T)
    index = xnp.asarray(index)
    d = index.shape[0]
    if T.ndim < d:
        raise ValueError('dense_entries: an index with %d rows for a tensor with %d axes' % (d, T.ndim))
    n_C, n_W = T.ndim - d, index.ndim - 1
    z_CW = T[(Ellipsis,) + tuple(index[ii] for ii in range(d))]                 # indexing: no arithmetic
""", """    if packing._form(index) != 'ragged':                # the container, the count, the members (read once)
        raise TypeError("dense_entries: the index is a tuple or a list of d integer arrays, each of shape W (numpy's "
                        'multi-index); for one array of shape (d,)+W, pass tuple(index); got %s'
                        % packing._given(index))
    xnp, _, _ = get_backend(True, tree_contains_jax((T, index)))
    T = xnp.asarray(T)
    d = len(index)
    if d == 0 or d > T.ndim:                            # the axes before the last d are the stack C
        raise ValueError('dense_entries: the index has one member per mode, 1 <= d <= T.ndim = %d; got %d'
                         % (T.ndim, d))
    index = packing._require_index_members(index, 'dense_entries: ')
    n_C, n_W = T.ndim - d, index[0].ndim
    z_CW = T[(Ellipsis,) + index]                                               # numpy's multi-index: no arithmetic
""")
F[P] = t

# =============================================================== backend/probing.py, backend/apply.py (§5.6)
P, A = 't3toolbox/backend/probing.py', 't3toolbox/backend/apply.py'
PARA = ("Every function here is the ragged layer's: it takes the sample, ``c`` and the data as tuples or lists of "
        "arrays, one per mode (one array is a ``TypeError`` naming "
        ":py:func:`~t3toolbox.backend.packing.unpack_vectors`); and every one that takes a point or a frame, given a "
        "uniform one, raises a ``TypeError`` naming its twin in :py:mod:`~t3toolbox.backend.ut3_sampling` or "
        ":py:mod:`~t3toolbox.backend.utv_sampling` (each names it in its ``See Also``).")
PARA_APPLY = PARA.replace('takes the sample, ``c`` and the data as tuples or lists of arrays, one per mode',
                          'takes the sample as a tuple or a list of arrays, one per mode')
assert PARA_APPLY != PARA
wrap_para = lambda s: '\n'.join(wrap(s, 120, True)) + '\n'
t = F[P]
t = add_import(t, 'import t3toolbox.backend.contractions as contractions\n',
               'import t3toolbox.backend.packing as packing\n')
t = sub(t, """for the signature style (``docs/contributor/signature_style.md``).
\"\"\"
""", """for the signature style (``docs/contributor/signature_style.md``).

""" + wrap_para(PARA) + '"""\n')
t = sub(t, """def _dense_contract_one_mode(""", """def _require_per_mode(
        value:     typ.Any,                 # what a function with no point or frame was given for a per-mode argument
        function:  str,                     # the function, 'dense_probe', for the message
        what:      str,                     # 'the input jets ww are', 'c is'
) -> None:
    '''A per-mode argument of a function with no point or frame (an ambient transpose, a dense function), which reads
    no layer off an object: a tuple or a list of ``d`` arrays, else a ``TypeError`` naming the fix.'''
    if packing._form(value) != 'ragged':
        raise TypeError('%s: %s a tuple or a list of d arrays, one per mode%s; got %s'
                        % (function, what, packing._UNPACK, packing._given(value)))


def _dense_contract_one_mode(""")
t = sub(t, """    use_jax = tree_contains_jax((c, ww))
    xnp, _, _ = get_backend(False, use_jax)
    d = len(ww)
""", """    _require_per_mode(ww, 't3_probe_ambient_transpose', 'the input jets ww are')
    _require_per_mode(c, 't3_probe_ambient_transpose', 'c is')
    use_jax = tree_contains_jax((c, ww))
    xnp, _, _ = get_backend(False, use_jax)
    d = len(ww)
""")
t = sub(t, """    return tuple(_dense_jet(T, ww, order, ii, 'dense_probe') for ii in range(len(ww)))
""", """    _require_per_mode(ww, 'dense_probe', 'the input jets ww are')
    return tuple(_dense_jet(T, ww, order, ii, 'dense_probe') for ii in range(len(ww)))
""")
F[P] = t
t = F[A]
t = sub(t, """``probing``, never the reverse). Costs and the role in Riemannian least-squares:
``docs/entries_apply_probe.md``.
\"\"\"
""", """``probing``, never the reverse). Costs and the role in Riemannian least-squares:
``docs/entries_apply_probe.md``.

""" + wrap_para(PARA_APPLY) + '"""\n')
t = sub(t, """    use_jax = tree_contains_jax((c, ww))
    xnp, _, _ = get_backend(False, use_jax)
    c = xnp.asarray(c)
""", """    probing._require_per_mode(ww, 't3_apply_ambient_transpose', 'the input jets ww are')
    use_jax = tree_contains_jax((c, ww))
    xnp, _, _ = get_backend(False, use_jax)
    c = xnp.asarray(c)
""")
t = sub(t, """    return probing._dense_jet(T, ww, order, None, 'dense_apply')
""", """    probing._require_per_mode(ww, 'dense_apply', 'the input jets ww are')
    return probing._dense_jet(T, ww, order, None, 'dense_apply')
""")
F[A] = t
# (b) the ambient transposes' Raises; (c) the dense functions' TypeError line
RAISES_B = fence('**(b) The ambient transposes**')
t = F[P]
t = sub(t, """    the others = ``ww_k``), in the layout :py:func:`t3_conversions.t3_from_canonical` consumes.

    Examples
""", """    the others = ``ww_k``), in the layout :py:func:`t3_conversions.t3_from_canonical` consumes.

""" + RAISES_B + """
    Examples
""")
F[P] = t
t = F[A]
t = sub(t, """    Returns the CP ``factors`` (``c`` folded into the first), in the layout
    ``t3_conversions.t3_from_canonical`` consumes.
    '''
""", """    Returns the CP ``factors`` (``c`` folded into the first), in the layout
    ``t3_conversions.t3_from_canonical`` consumes.

""" + RAISES_B.replace(' (or, for probe, ``c``)', '') + """    '''
""")
F[A] = t
DENSE_TE = ('If ``order`` is not a tuple of integers (an integer is not a jet shape).',
            'If ``order`` is not a tuple of integers (an integer is not a jet shape), or ``ww`` is not a tuple or a list '
            '(one packed array: use :py:func:`~t3toolbox.backend.packing.unpack_vectors`).')
for rel in (P, A):
    F[rel] = para_sub(F[rel], DENSE_TE[0], DENSE_TE[0], *DENSE_TE)

# (a') the 18 faces: _require_layout first, a See Also naming the twin
SEE = fence("**(a') S6, ruled: a `See Also` naming the twin in each of the 18 faces**")
SEE_DESC = SEE.split('\n')[2].split(' : ', 1)[1]


def face(t, name):
    twin = ('ut3_sampling.u' if name.startswith('t3_') else 'utv_sampling.u') + name
    node = next(n for n in ast.parse(t).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = t.split('\n')
    call = "    sampling_variables._require_layout(%s, 'ragged', '%s', '%s')" % (node.args.args[0].arg, name, twin)
    if len(call) > 120:
        head = "    sampling_variables._require_layout(%s, 'ragged', '%s'," % (node.args.args[0].arg, name)
        call = head + '\n' + ' ' * len('    sampling_variables._require_layout(') + "'%s')" % twin
    lines[node.body[1].lineno - 1:node.body[1].lineno - 1] = call.split('\n')
    doc = node.body[0]
    k = next(i for i in range(doc.lineno - 1, doc.end_lineno) if lines[i] == '    Examples')
    assert 'See Also' not in '\n'.join(lines[doc.lineno - 1:doc.end_lineno]), name
    entry = textwrap.wrap('t3toolbox.backend.%s : %s' % (twin, SEE_DESC), 116, subsequent_indent='    ',
                          break_long_words=False, break_on_hyphens=False)
    lines[k:k] = ['    See Also', '    --------'] + ['    ' + e for e in entry] + ['']
    return '\n'.join(lines)


n_faces = 0
for rel, prefix in ((P, 'probe'), (A, 'apply'), ('t3toolbox/backend/entries.py', 'entries')):
    t = F[rel]
    for name in ('t3_%s', 'tv_%s', 'tv_%s_transpose', 't3_%s_corewise_tangent', 't3_%s_corewise_transpose',
                 't3_%s_corewise_hessian'):
        t = face(t, name % prefix)
        n_faces += 1
    F[rel] = t
assert n_faces == 18

# =============================================================== backend/sampling_definitions.py (§5.14; A1, A2,
# A7, A8, D1, D2, D2b, D3): the reference states the rule in its own lines (it imports nothing of the library)
P = 't3toolbox/backend/sampling_definitions.py'
t = F[P]
t = para_sub(t, '- ``sample``: the input jets ``ww``', '``ww[i]`` are jet axes, never the shape of the array.',
             "or for ``'entries'`` the grid points ``index`` (int, ``shape=(d,)+W``). ``order`` says how many leading "
             "axes of ``ww[i]`` are jet axes, never the shape of the array.",
             "or for ``'entries'`` the grid points ``index``, numpy's multi-index: a tuple or a list of ``d`` integer "
             "arrays of one shape ``W``. ``order`` says how many leading axes of ``ww[i]`` are jet axes, never the "
             "shape of the array. The sample is a tuple or a list on every kind; one array is refused (a "
             "``TypeError``).", subsequent='  ')
t = para_sub(t, '- ``frame``: ``(D, U, L, R)``, each', 'are one array, and so are ``eta_D`` and ``eta``.',
             "and so are ``eta_D`` and ``eta``.",
             "and so are ``eta_D`` and ``eta``. Unstacked: a stacked frame (``D[0]`` of more than two axes) is refused.",
             subsequent='  ')
t = para_sub(t, '``y`` and the full weight are **data-space objects**', 'The two weights multiply: the misfit is',
             'for probe exactly ``d`` arrays (a tuple, a list, or one array whose first axis is the mode),',
             'for probe exactly ``d`` arrays, a tuple or a list (one array is a ``TypeError``),')
t = refill(t, 'a frame that is not four stores, more sites than the einsum letters allow.',
           'a frame that is not four stores or that is stacked, more sites than the einsum letters allow, a sample '
           'that is not a tuple or a list, an index whose count is not ``d`` or whose members are not each one array '
           '(numpy cannot read an uneven nested list) of an integer dtype (not bool) and of one shape, a probe ``y`` '
           'or full weight that is not a tuple or a list, an apply or entries one that is (stated here in the '
           "reference's own lines: it uses nothing of the library but the ``dense_*`` functions).")
LINE_C = fence('**(c) The doctests** `:992` and `:2646`')
t = sub(t, '    >>> index = np.array([[3, 0, 1], [4, 4, 2], [0, 5, 5]])                # (d,)+W, W=(3,)\n', LINE_C, count=2)
t = sub(t, "    >>> print(bool(np.allclose(sdef.z('entries', frame, index), T[index[0], index[1], index[2]])))\n",
        "    >>> print(bool(np.allclose(sdef.z('entries', frame, index), T[index])))\n")
t = sub(t, "    >>> sdef.z('entries', frame, np.array([[3], [4], [0]]), order=(1,))  # doctest: +IGNORE_EXCEPTION_DETAIL\n",
        "    >>> sdef.z('entries', frame, ([3], [4], [0]), order=(1,))            # doctest: +IGNORE_EXCEPTION_DETAIL\n")
t = sub(t, """    D, U, L, R = (list(store) for store in frame)
    d = len(D)
    if d > len(_BOND) - 1:
        raise ValueError('the definitions are for small problems: at most %d sites, got %d' % (len(_BOND) - 1, d))
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, sample)))

    m, box = len(order), tuple(n + 1 for n in order)
    if kind == 'entries':
        index = xnp.asarray(sample)
        ww = [xnp.eye(D[i].shape[1], dtype=D[i].dtype)[index[i]] for i in range(d)]     # the unit vectors e_index
    else:
        ww = list(sample)
""", """    D, U, L, R = (list(store) for store in frame)
    d = len(D)
    if d > len(_BOND) - 1:
        raise ValueError('the definitions are for small problems: at most %d sites, got %d' % (len(_BOND) - 1, d))
    if np.ndim(D[0]) != 2:
        raise ValueError('the dense reference has no stack C (D[0] has shape %s): apply it to each element of the '
                         'stack' % (np.shape(D[0]),))
    xnp, _, _ = get_backend(False, tree_contains_jax((frame, sample)))
    if not isinstance(sample, (tuple, list)):           # the sample: a tuple or a list on every kind
        given = 'one array' if hasattr(sample, 'shape') else 'a %s' % type(sample).__name__
        if kind == 'entries':
            raise TypeError("the dense reference: the index is a tuple or a list of d integer arrays, each of shape W "
                            "(numpy's multi-index); for one array of shape (d,)+W, pass tuple(index); got %s" % given)
        raise TypeError('the dense reference: the input jets ww are a tuple or a list of d arrays, one per mode; for '
                        'one packed array use packing.unpack_vectors(packed, mode_sizes); got %s' % given)

    m, box = len(order), tuple(n + 1 for n in order)
    if kind == 'entries':                               # the count, then each member: one integer array, one shape
        if len(sample) != d:
            raise ValueError('the dense reference: the index has one member per mode, d = %d; got %d'
                             % (d, len(sample)))
        index = []
        for i, given in enumerate(sample):
            try:
                index.append(xnp.asarray(given))
            except (TypeError, ValueError):
                raise ValueError('the dense reference: index[%d] is not one array of integers (numpy cannot read it)'
                                 % i) from None
        for i, member in enumerate(index):
            if not np.issubdtype(member.dtype, np.integer):                            # bool is not an np.integer
                raise ValueError('the dense reference: index[%d] is an integer array (not bool); got dtype %s'
                                 % (i, member.dtype))
            if member.shape != index[0].shape:
                raise ValueError('the dense reference: index[%d] has shape %s, where index[0] has %s: one shape W, '
                                 'not broadcast' % (i, member.shape, index[0].shape))
        ww = [xnp.eye(D[i].shape[-1], dtype=D[i].dtype)[index[i]] for i in range(d)]    # the unit vectors e_index
    else:
        ww = list(sample)
""")
t = sub(t, """        if isinstance(value, (tuple, list)):
            raise ValueError('%s of the %s kind is one array, got a %s' % (what, S.kind, type(value).__name__))
        return value
    count = len(value) if isinstance(value, (tuple, list)) else (np.shape(value)[0] if np.ndim(value) else 0)
""", """        if isinstance(value, (tuple, list)):
            raise TypeError('the dense reference: %s of the %s kind is one array, got a %s'
                            % (what, S.kind, type(value).__name__))
        return value
    if not isinstance(value, (tuple, list)):
        raise TypeError('the dense reference: %s of the probe kind is a tuple or a list of d arrays, one per mode; for '
                        'one packed array use packing.unpack_vectors(packed, mode_sizes); got one array' % what)
    count = len(value)
""")
t = sub(t, """        value:  typ.Any,                    # of the type of z: probe d arrays (a tuple, a list, or one array whose
                                            #   first axis is the mode); apply and entries one array
""", """        value:  typ.Any,                    # of the type of z: probe d arrays, a tuple or a list; apply and
                                            #   entries one array
""")
t = para_sub(t, "read by the reference's own rule: for probe exactly", "(a mode axis of 1 is not broadcast).'''",
             'for probe exactly ``d`` of them, along the first axis of an array or the items of a tuple or a list (a '
             'mode axis of 1 is not broadcast).',
           'for probe exactly ``d`` of them, the items of a tuple or a list (one array is a ``TypeError``).')
t = sub(t, """    >>> sdef.f('probe', frame, ww, y=y, full_weight=per_mode.reshape(3, 1, 1))     # doctest: +IGNORE_EXCEPTION_DETAIL
""", """    >>> one_each = tuple(per_mode.reshape(3, 1, 1))                       # d arrays, each of shape (1, 1)
    >>> sdef.f('probe', frame, ww, y=y, full_weight=one_each)               # doctest: +IGNORE_EXCEPTION_DETAIL
""")
F[P] = t

F.write()
