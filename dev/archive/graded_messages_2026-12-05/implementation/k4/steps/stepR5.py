"""K4 part R, step R5: the design's O5 (note §9; decision 133): the ragged layer given the frontend's ``PackedVectors``
where the ragged form of a per-mode object is due names its ``.unpack()``. Prose §0, "The ragged layer given a
PackedVectors (O5)": rows O5a to O5d, their words and the order of the checks.

- ``backend/packing.py``: one private helper, ``_ragged_refusal_end(value)``, the end of every refusal where a tuple or
  a list of ``d`` arrays, one per mode, is due: for a ``PackedVectors`` (recognised by its type's name: the backend
  does not import the frontend) ``; got a PackedVectors (its .unpack() is the ragged form)``, for anything else the
  words of today (``_UNPACK``, then ``_given``), unchanged. Used at every site that told ``_UNPACK``: the sample's
  checker (``_require_input_jets``, so ``check_vectors`` and every ragged frontend method's ``ww``), the two data
  checkers' probe objects; ``probing._require_per_mode`` (the ambient transposes' ``ww`` and ``c``, the dense
  functions); the engine's input jets and probe ``y`` / full weight on a ragged frame.
- ``backend/sampling_variables.py``: a held per-mode variable (the ``c`` of a probe transpose, held ``Jp``; the ``c`` of
  a probe Hessian, held ``r``; any held ``z``-type variable) is refused on entry on a ragged frame when it is not a
  tuple or a list, beside ``y`` and the full weight, with the words ``_check_form`` gave a bare array (unchanged for
  it), so that a ``PackedVectors`` ``c`` (F9) meets a ``TypeError`` naming ``.unpack()``, not ``_read_setting``'s
  ``'PackedVectors' object is not subscriptable`` (the corewise transpose) or ``_check_form``'s ``ValueError`` (the
  Hessian). ``_check_form``'s per-mode branch, now unreachable, is removed with its docstring clause; the module
  docstring and ``check_vectors``' say what a ``PackedVectors`` is told.
- ``optimizers.py`` (the translation of the 2026.5.0 call form, part R's ``_old_sample_ragged`` and ``_old_fit``): a
  sample array or probe data that is neither a tuple, a list nor an array (a ``PackedVectors``, a dict) is refused
  with what it is (``_old_given``): T2's ending on a ragged start, T3 on a uniform start (it met an ``IndexError``),
  T4 for the probe data on either (it met ``unpack_vectors``' words). The old form is not widened (D15): a
  ``PackedVectors`` is refused there, told its ``.unpack()``.
- ``tests/test_packed_frontend.py``: ``TestARaggedMethodGivenAPackedVectors`` (``new_tests/partR_o5.py.txt``): every row
  with a ``PackedVectors`` (the new words), with one bare array and a dict (the words of before), the old call form.

Every existing refusal of a bare array, a dict, a generator, ``None`` keeps its words (the ``_UNPACK`` clause, then
``_given``); only a ``PackedVectors`` gets new ones. The index refusals (``x.entries(pv)``: ``tuple(index)``) are not
touched: an index has no edge, and ``.unpack()`` is not its fix.

    python3 -B stepR5.py TREE
"""
import pathlib
import sys

from _edit import Files, PROSE, sub

F = Files(sys.argv[1])
PK, SV, PR = 't3toolbox/backend/packing.py', 't3toolbox/backend/sampling_variables.py', 't3toolbox/backend/probing.py'
assert '_ragged_refusal_end' not in F[PK], 'built already'

END = '; got a PackedVectors (its .unpack() is the ragged form)'
assert END in PROSE[PROSE.index('### The ragged layer given a PackedVectors (O5)'):], 'the prose row O5'

# ---- packing.py: the helper, after _UNPACK
t = F[PK]
t = sub(t, "_UNPACK = '; for one packed array use packing.unpack_vectors(packed, mode_sizes)'      # the fix a packed "
        "array is told\n",
        "_UNPACK = '; for one packed array use packing.unpack_vectors(packed, mode_sizes)'      # the fix a packed "
        "array is told\n"
        "\n"
        "\n"
        "def _ragged_refusal_end(\n"
        "        value:  typ.Any,                    # what a caller was given where the ragged form is due\n"
        ") -> str:                                   # how the refusal ends: the fix, then what was given\n"
        "    '''The end of a refusal where a per-mode object is due in the ragged form, a tuple or a list of ``d`` "
        "arrays, one\n"
        "    per mode: one packed array is told :py:func:`unpack_vectors`, and the frontend's ``PackedVectors`` its "
        "own\n"
        "    ``.unpack()``. The class is recognised by its type's name: the backend does not import the frontend.'''\n"
        "    if type(value).__name__ == 'PackedVectors':\n"
        "        return '%s'\n"
        "    return '%%s; got %%s' %% (_UNPACK, _given(value))\n" % END, 'the helper')
t = sub(t, "                        'form: check before packing, since a packed array has lost the widths N_i)%s; got %s'\n"
        "                        % (name, 'd' if shape is None else len(shape), form, _UNPACK, _given(vectors)))\n",
        "                        'form: check before packing, since a packed array has lost the widths N_i)%s'\n"
        "                        % (name, 'd' if shape is None else len(shape), form, _ragged_refusal_end(vectors)))\n",
        '_require_input_jets')
t = sub(t, "                            'check before packing, since a packed array has lost the widths N_i)%s; got %s'\n"
        "                            % (what, _UNPACK, _given(value)))\n",
        "                            'check before packing, since a packed array has lost the widths N_i)%s'\n"
        "                            % (what, _ragged_refusal_end(value)))\n", 'the data checker')
t = sub(t, "            raise TypeError('%s of the probe kind is a tuple or a list of d arrays, one per mode (the ragged "
        "form)%s; '\n"
        "                            'got %s' % (what, _UNPACK, _given(value)))\n",
        "            raise TypeError('%s of the probe kind is a tuple or a list of d arrays, one per mode (the ragged "
        "form)%s'\n"
        "                            % (what, _ragged_refusal_end(value)))\n", '_check_against_z')
t = sub(t, "    Raises a ``TypeError`` for anything but a tuple or a list, read before ``shape`` (a packed array: check before\n"
        "    packing, its widths are lost; the message names :py:func:`unpack_vectors`), a member that is neither an "
        "array nor a\n",
        "    Raises a ``TypeError`` for anything but a tuple or a list, read before ``shape`` (a packed array: check before\n"
        "    packing, its widths are lost; the message names :py:func:`unpack_vectors`, and for the frontend's "
        "``PackedVectors``\n"
        "    its ``.unpack()``), a member that is neither an array nor a\n", "check_vectors' docstring")
F[PK] = t

# ---- probing.py: the per-mode argument of a function with no point or frame
F[PR] = sub(F[PR], "        raise TypeError('%s: %s a tuple or a list of d arrays, one per mode%s; got %s'\n"
            "                        % (function, what, packing._UNPACK, packing._given(value)))\n",
            "        raise TypeError('%s: %s a tuple or a list of d arrays, one per mode%s'\n"
            "                        % (function, what, packing._ragged_refusal_end(value)))\n", '_require_per_mode')

# ---- sampling_variables.py
t = F[SV]
t = sub(t, "        raise TypeError('sampling_variables: on a ragged frame the input jets are a tuple or a list of %d arrays, "
        "one '\n"
        "                        'per mode%s; got %s' % (d, packing._UNPACK, packing._given(sample)))\n",
        "        raise TypeError('sampling_variables: on a ragged frame the input jets are a tuple or a list of %d arrays, "
        "one '\n"
        "                        'per mode%s' % (d, packing._ragged_refusal_end(sample)))\n", 'the engine sample')
t = sub(t, "                raise TypeError('sampling_variables: on a ragged frame %s of the probe kind is a tuple or a list "
        "of d '\n"
        "                                'arrays, one per mode%s; got %s' % (what, packing._UNPACK, "
        "packing._given(given)))\n",
        "                raise TypeError('sampling_variables: on a ragged frame %s of the probe kind is a tuple or a list "
        "of d '\n"
        "                                'arrays, one per mode%s' % (what, packing._ragged_refusal_end(given)))\n"
        "        for name in (() if held is None else held.keys()):     # a held variable of the type of z, likewise\n"
        "            if _per(name, kind) == 'mode' and packing._form(held[name]) != 'ragged':\n"
        "                raise TypeError('sampling_variables: on a ragged frame the held %s (the c of a transpose, the r "
        "of a '\n"
        "                                'Hessian) is a tuple or a list of %d arrays, one per mode%s'\n"
        "                                % (name, d, packing._ragged_refusal_end(held[name])))\n",
        'the engine y and full weight; the held per-mode variables')
t = sub(t, "    if is_ndarray(value):                               # an indexed variable, held on a ragged frame: the "
        "container\n"
        "        if per == 'mode':                               # of the type of z: the per-mode form unpack_vectors "
        "gives\n"
        "            raise TypeError('sampling_variables: on a ragged frame the held %s (the c of a transpose, the r of "
        "a '\n"
        "                            'Hessian) is a tuple or a list of %d arrays, one per mode%s; got one array (packed)'\n"
        "                            % (where, len(expected), packing._UNPACK))\n"
        "        raise TypeError(",
        "    if is_ndarray(value):                               # an indexed variable, held on a ragged frame: the "
        "container\n"
        "        raise TypeError(", "_check_form's per-mode branch")
t = sub(t, "    sequence of the length of ``expected`` (a tuple of such), entry by entry. A held indexed variable on a "
        "ragged\n"
        "    frame (``expected`` a tuple) given as one array is a ``TypeError`` stating its count and what its tuple runs "
        "over\n"
        "    (``per``: ``'mode'``, ``'site'``, ``'bond'``, or ``'blocks'`` for the pair of ``g``, ``JtJp`` and ``Kp``); "
        "only a\n"
        "    per-mode variable, of the type of ``z``, is pointed to :py:func:`~t3toolbox.backend.packing.unpack_vectors`, "
        "the\n"
        "    one form that function gives. A wrong length or shape is a ``ValueError``.'''\n",
        "    sequence of the length of ``expected`` (a tuple of such), entry by entry. A held indexed variable on a "
        "ragged\n"
        "    frame (``expected`` a tuple) given as one array is a ``TypeError`` stating its count and what its tuple runs "
        "over\n"
        "    (``per``: ``'site'``, ``'bond'``, or ``'blocks'`` for the pair of ``g``, ``JtJp`` and ``Kp``); a per-mode "
        "variable,\n"
        "    of the type of ``z``, is refused on entry in any form but a tuple or a list (:py:func:`sampling_variables`, "
        "beside\n"
        "    ``y``), and never reaches here as one array. A wrong length or shape is a ``ValueError``.'''\n",
        "_check_form's docstring")
t = sub(t, "array there is refused with a ``TypeError`` naming the fix: for vectors\n"
        ":py:func:`~t3toolbox.backend.packing.unpack_vectors`, since a packed array has lost the mode sizes; for an "
        "index\n",
        "array there is refused with a ``TypeError`` naming the fix: for vectors\n"
        ":py:func:`~t3toolbox.backend.packing.unpack_vectors`, since a packed array has lost the mode sizes (the "
        "frontend's\n"
        "``PackedVectors`` is told its ``.unpack()``); for an index\n", 'the module docstring')
F[SV] = t

# ---- optimizers.py: the old call form given a PackedVectors (O5 on the translation: rows T2's ending, T3, T4). Part
# R's _old_sample_ragged read anything that is not a tuple or a list as one packed array: on a uniform start a
# PackedVectors met np.shape(...)[-1] on a 0-d shape (IndexError), on a ragged start T2 said "got one array (packed)"
# of a PackedVectors or a dict; the old probe data met unpack_vectors' words, a function the user never called.
O = 't3toolbox/optimizers.py'
t = F[O]
t = sub(t, "def _old_sample_ragged(\n",
        "def _old_given(\n"
        "        value:  typ.Any,                    # an old sample's array or old probe data: not a tuple or a list\n"
        ") -> str:                                   # how the refusal ends: 'one array (packed)', 'a dict', ...\n"
        "    '''What the old call form was given where it takes a tuple or a list of ``d`` arrays (or, where it took "
        "one, a\n"
        "    packed array): the frontend's ``PackedVectors``, a form the old call never took, is told its "
        "``.unpack()``.'''\n"
        "    if isinstance(value, ut3.PackedVectors):\n"
        "        return 'a PackedVectors (its .unpack() is the ragged form)'\n"
        "    return 'one array (packed)' if common.is_ndarray(value) else 'a %s' % type(value).__name__\n"
        "\n"
        "\n"
        "def _old_sample_ragged(\n", '_old_given')
t = sub(t, "        if N is None:\n"
        "            raise TypeError('%s: the old call form takes a ragged sample on a TuckerTensorTrain, a tuple or a "
        "list of '\n"
        "                            'd arrays; got one array (packed)' % who)\n",
        "        if N is None:\n"
        "            raise TypeError('%s: the old call form takes a ragged sample on a TuckerTensorTrain, a tuple or a "
        "list of '\n"
        "                            'd arrays; got %s' % (who, _old_given(a)))\n"
        "        if not common.is_ndarray(a):\n"
        "            raise TypeError('%s: the old call form takes a sample on a UniformTuckerTensorTrain as a tuple or a '\n"
        "                            'list of d arrays, or one packed array; got %s' % (who, _old_given(a)))\n",
        'T2, T3')
for k, (old_if, ind) in enumerate((("        if kind == 'probe' and not isinstance(data, (tuple, list)):\n", '    '),
                                   ("    if base == 'probe' and not isinstance(data, (tuple, list)):\n", ''))):
    t = sub(t, old_if, old_if +
            ind + "        if not common.is_ndarray(data):\n" +
            ind + "            raise TypeError('%s: the old call form takes the probe data as a tuple or a list of d "
            "arrays, or '\n" +
            ind + "                            'one packed array; got %s' % (who, _old_given(data)))\n",
            'T4, site %d' % k)
F[O] = t

# ---- the tests: one class in tests/test_packed_frontend.py (D11), from new_tests/partR_o5.py.txt
P = 'tests/test_packed_frontend.py'
t = F[P]
t = sub(t, 'import t3toolbox.backend.fitting as fb\n',
        'import t3toolbox.backend.fitting as fb\nimport t3toolbox.backend.sampling_variables as sv\n', 'import sv')
t = sub(t, "\n\nif __name__ == '__main__':\n",
        '\n\n' + (pathlib.Path(__file__).resolve().parent / 'new_tests/partR_o5.py.txt').read_text().rstrip('\n') +
        "\n\n\nif __name__ == '__main__':\n", 'the O5 class')
F[P] = t
F.write()
