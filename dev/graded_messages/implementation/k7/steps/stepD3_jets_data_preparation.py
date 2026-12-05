"""K7 part D, step 3: ``t3toolbox/backend/jets.py`` and ``t3toolbox/backend/data_preparation.py`` (K7_DESIGN_NOTE.md
§2 D; prose_edits.md §0, §1.5, §1.6, §1.8).

- F5, F5b, F5c (prose §1.6, ``k7/proto_lib.py`` part ``F5``, verbatim): the new private reader
  ``jets._require_sample_members``, beside ``_require_ragged``; the four backend rescalings call it the line after
  their ``_require_ragged(sample, name, 'sample')`` (imported beside ``_require_same_count``); each one's ``Raises``
  gains the member that is not an array (a ``TypeError``) and the number (a ``ValueError``) (prose-only text).
- S4 (prose §1.8, part ``S4``, verbatim): the ends of C3, C4c and C8.
- G-3 (prose §1.5, part ``G3``): ``affine_jet``'s precondition sentence. Here the sentence starts a line of its own
  after "... the shapes of ``ww``." (the prototype joined it to that line's end; the words are the same).

    python3 -B stepD3_jets_data_preparation.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])

# ===================================================================================================== jets.py
P = 't3toolbox/backend/jets.py'
t = F[P]
t = sub(t, """def _require_probe_data(""", """def _require_sample_members(
        sample:  typ.Sequence[typ.Any],     # a ragged sample, its container already read (_require_ragged)
        name:    str,                       # the public function, for the messages
) -> None:
    '''Each member of a ragged sample by the layer's rule (``packing._is_member``): an array, else a ``TypeError``;
    a number is an array of shape (), with no mode edge to read, a ``ValueError``.'''
    for i, w_PWo in enumerate(sample):
        if not packing._is_member(w_PWo):
            raise TypeError('%s: sample (mode %d) is one array (numpy or jax) of shape F_in_i+W+(N_i,); got a %s'
                            % (name, i, type(w_PWo).__name__))
        if np.ndim(w_PWo) == 0:
            raise ValueError('%s: sample (mode %d) has shape (); an input jet has at least one axis, its mode edge last'
                             % (name, i))


def _require_probe_data(""", 'F5 the reader')
# S4: C3, C4c, C8
t = sub(t, """        raise TypeError('%s: %s is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors '
                        '(its .unpack() is the ragged form, its .array the packed one)' % (name, what))""",
        """        raise TypeError('%s: %s is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors '
                        '(its .unpack() is the ragged form)' % (name, what))""", 'S4 C3')
t = sub(t, """            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a PackedVectors (its '
                            '.array is the packed array)' % (name, what))""",
        """            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a PackedVectors (its '
                            '.array is the packed array, whose padding must be finite: this function holds no masks)'
                            % (name, what))""", 'S4 C4c')
t = sub(t, """            raise TypeError('affine_jet: %s is a tuple or a list of d arrays (ragged) or one packed array; got a '
                            'PackedVectors (its .unpack() is the ragged form, its .array the packed one)'""",
        """            raise TypeError('affine_jet: %s is a tuple or a list of d arrays (ragged) or one packed array; got a '
                            'PackedVectors (its .unpack() is the ragged form)'""", 'S4 C8')
# G-3: affine_jet
t = sub(t, '''    direction has the form and the shapes of ``ww``.

    Parameters
''', '''    direction has the form and the shapes of ``ww``.

    It holds no masks: on vectors packed for the uniform layout each padded slot of the result is the matching slot of
    the point or of a direction, so with zero padding in, the result's padding is zero (and junk in a padding stays in
    the padding: it reaches no real slot).

    Parameters
''', 'G3 affine_jet')
F[P] = t

# ======================================================================================== data_preparation.py
P = 't3toolbox/backend/data_preparation.py'
t = F[P]
t = sub(t, 'from t3toolbox.backend.jets import _require_same_count\n',
        'from t3toolbox.backend.jets import _require_same_count, _require_sample_members\n', 'F5b the import')
for fn in ('probe_rescale_direction', 'apply_rescale_direction', 'probe_rescale_coordinates',
           'apply_rescale_coordinates'):
    start = t.index("    name = '%s'\n" % fn)
    assert t.count("    name = '%s'\n" % fn) == 1, fn
    old = "    _require_ragged(sample, name, 'sample')\n"
    at = t.index(old, start)
    assert at - start < 400, (fn, at - start)                  # the call is the function's own, a few lines on
    t = t[:at] + old + '    _require_sample_members(sample, name)\n' + t[at + len(old):]
assert t.count('    _require_sample_members(sample, name)\n') == 4
# their Raises (prose §1.6: "a member of the sample that is not an array (a TypeError), or a number (a ValueError)")
t = sub(t, """        If ``order`` is not a tuple of integers, or ``sample`` or ``y`` is not a tuple or a list.
    ValueError
        If a jet shape entry is negative, the jet shape has no jet variable, ``sample`` or ``y`` has no mode, an array
        of ``y`` does not lead with ``F`` exactly and then have a mode axis, or ``length`` has neither one value nor
        ``m`` of them.
""", """        If ``order`` is not a tuple of integers, ``sample`` or ``y`` is not a tuple or a list, or a member of
        ``sample`` is not an array (numpy or jax).
    ValueError
        If a jet shape entry is negative, the jet shape has no jet variable, ``sample`` or ``y`` has no mode, a member
        of ``sample`` is a number (it has no mode edge), an array of ``y`` does not lead with ``F`` exactly and then
        have a mode axis, or ``length`` has neither one value nor ``m`` of them.
""", 'F5b probe_rescale_direction Raises')
t = sub(t, """        If ``order`` is not a tuple of integers, ``sample`` is not a tuple or a list, or ``y`` is a tuple, a list or a
        ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, the jet shape has no jet variable, ``sample`` has no mode, ``y`` does not lead
        with ``F`` exactly, or ``length`` has neither one value nor ``m`` of them.
""", """        If ``order`` is not a tuple of integers, ``sample`` is not a tuple or a list, a member of ``sample`` is not an
        array (numpy or jax), or ``y`` is a tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, the jet shape has no jet variable, ``sample`` has no mode, a member of
        ``sample`` is a number (it has no mode edge), ``y`` does not lead with ``F`` exactly, or ``length`` has neither
        one value nor ``m`` of them.
""", 'F5b apply_rescale_direction Raises')
t = sub(t, """        If ``order`` is not a tuple of integers, or ``sample``, ``y`` or ``scales`` is not a tuple or a list.
    ValueError
        If a jet shape entry is negative, ``sample``, ``y`` or ``scales`` has no mode, their counts differ, or an array
        of ``y`` does not lead with ``F`` exactly and then have a mode axis.
""", """        If ``order`` is not a tuple of integers, ``sample``, ``y`` or ``scales`` is not a tuple or a list, or a member
        of ``sample`` is not an array (numpy or jax).
    ValueError
        If a jet shape entry is negative, ``sample``, ``y`` or ``scales`` has no mode, their counts differ, a member of
        ``sample`` is a number (it has no mode edge), or an array of ``y`` does not lead with ``F`` exactly and then
        have a mode axis.
""", 'F5b probe_rescale_coordinates Raises')
t = sub(t, """        If ``order`` is not a tuple of integers, ``sample`` or ``scales`` is not a tuple or a list, or ``y`` is a
        tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, ``sample`` or ``scales`` has no mode, their counts differ, or ``y`` does not
        lead with ``F`` exactly.
""", """        If ``order`` is not a tuple of integers, ``sample`` or ``scales`` is not a tuple or a list, a member of
        ``sample`` is not an array (numpy or jax), or ``y`` is a tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, ``sample`` or ``scales`` has no mode, their counts differ, a member of
        ``sample`` is a number (it has no mode edge), or ``y`` does not lead with ``F`` exactly.
""", 'F5b apply_rescale_coordinates Raises')
F[P] = t
F.write()
