"""K7 part D, step 2: ``t3toolbox/backend/sampling_variables.py`` (K7_DESIGN_NOTE.md §2 D; prose_edits.md §0, §1.1,
§1.2, §1.3, §1.7).

- F1 to F4 (prose §1.1, ``k7/proto_lib.py`` part ``F14``, verbatim): ``frame_form`` reads each other store's
  container after the count; its docstring's paragraph (prose-only text, verbatim); the engine's ``Raises``.
- E7 (prose §1.2): ``_check_form``'s second ending, verbatim.
- E8, E9 (prose §1.3): the fixes name the frame's widths, verbatim; ``_require_uniform_engine_arguments``' docstring.
- F6 (prose §1.7, part ``F6``, verbatim): ``_require_ragged_engine_sample`` reads the input jets' members by
  ``packing._is_member``; its docstring; the engine's ``Raises``.

The engine's ``Raises`` ``TypeError`` item gains both clauses at its end (prose §1.1 and §1.7); the prose writes
F6's as a noun phrase ("a member of a ragged sample that is not an array"), written here as a clause to read with
the item's "If" ("a member of a ragged sample is not an array"). ``_require_index_members`` is named with its module
(``packing.``), where it lives.

    python3 -B stepD2_sampling_variables.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 't3toolbox/backend/sampling_variables.py'
t = F[P]

# ------------------------------------------------------------------------------------------- F1 to F4: frame_form
t = sub(t, '''    point, as ``core_directions``). Anything else raises a ``ValueError``.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling_variables import frame_form
''', '''    point, as ``core_directions``). Anything else raises a ``ValueError``.

    **Then each store's container**, the first excepted (it gave the layout): on the uniform layout every other store
    is one array (a list or a tuple of padded slices, or of ragged cores, is a ``TypeError`` naming ``np.stack`` and
    the converter of a whole ragged frame or point); on the ragged layout a tuple or a list (one array is a
    ``TypeError`` naming ``tuple(...)`` and the converter of a whole uniform frame or point). Every reader of a frame
    calls this first, so a mixed frame is refused before any shape is read.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling_variables import frame_form
''', 'F14 the docstring')
t = sub(t, """                         % (len(frame), 'uniform' if uniform else 'ragged'))
    return ('uniform' if uniform else 'ragged'), counts[uniform, len(frame)]
""", """                         % (len(frame), 'uniform' if uniform else 'ragged'))
    manifold = counts[uniform, len(frame)] == 'manifold'
    names = ('D', 'U', 'L', 'R') if manifold else ('B', 'G')
    for name, store in zip(names[1:], frame[1:len(names)]):     # the first store gave the layout: each other one's form
        if uniform and not is_ndarray(store):
            raise TypeError("sampling_variables: a uniform %s are supercores, one array each (its layout is read off "
                            "the first, %s); got %s as %s; stack padded slices with np.stack(%s), and convert a "
                            "ragged %s whole with %s"
                            % ("frame's stores" if manifold else "point's cores", names[0], name,
                               packing._given(store), name, 'frame' if manifold else 'point',
                               'ufv_conversions.t3frame_to_ut3frame' if manifold else 'ut3_conversions.t3_to_ut3'))
        if not uniform and not isinstance(store, (tuple, list)):
            raise TypeError("sampling_variables: a ragged %s are tuples or lists of d cores (its layout is read off "
                            "the first, %s); got %s as %s; for d cores of one shape pass tuple(%s), and convert a "
                            "uniform %s whole with %s"
                            % ("frame's stores" if manifold else "point's cores", names[0], name,
                               packing._given(store), name, 'frame' if manifold else 'point',
                               'ufv_conversions.ut3frame_to_t3frame' if manifold else 'ut3_conversions.ut3_to_t3'))
    return ('uniform' if uniform else 'ragged'), counts[uniform, len(frame)]
""", 'F14 the code')

# ---------------------------------------------------------------------------------- the engine's Raises (F14, F6)
t = sub(t, """        a sequence, or a per-mode argument (or, on a uniform frame, a direction or ``Vc``) is not in the form of the
        frame's layout: one array on a ragged frame, a tuple or a list on a uniform one.
""", """        a sequence, or a per-mode argument (or, on a uniform frame, a direction or ``Vc``) is not in the form of the
        frame's layout: one array on a ragged frame, a tuple or a list on a uniform one, or a store of the frame is in
        the other layout's form than its first (one array among the ragged layout's tuples, a tuple or a list among the
        uniform layout's supercores), or a member of a ragged sample is not an array.
""", 'the engine Raises')

# ---------------------------------------------------------------------------------------------- E7: _check_form
t = sub(t, """                            % (where, expected, 'its .array is the packed array' if per is not None else
                               'an apply or entries c has no mode axis: its .array is not one either'))
""", """                            % (where, expected, 'its .array is the packed array' if per is not None else
                               'the held %s has no mode axis; a PackedVectors holds a per-mode object' % where))
""", 'E7')

# --------------------------------------------------------------------------------------- E8, E9: the widths named
t = sub(t, """    converters for a direction (``packing._packed_refusal_end``: the frontend's ``PackedVectors`` is told its
    ``.array``); then the packed sample's rank, the mode axis, the jet axes and the edge at least (a ``ValueError``).
""", """    converters for a direction, with the frame's widths (``packing._packed_refusal_end``: the frontend's
    ``PackedVectors`` is told its ``.array``); then the packed sample's rank, the mode axis, the jet axes and the edge
    at least (a ``ValueError``).
""", 'E8 E9 the docstring')
t = sub(t, """    for names, given, fix in ((('V', 'H'), variations, "a UT3Variations' .data[:2] is (V, H), and "
                               'ufv_conversions.t3variations_to_ut3variations converts ragged variations'),
                              (('D_dot', 'L_dot'), core_directions, "a uniform tensor's .data[:2] is (D_dot, L_dot), "
                               'and ut3_conversions.t3_to_ut3 converts a ragged one')):
""", """    manifold = len(frame) == 6
    widths = dict(N=N, nD=np.shape(frame[0])[-2], nU=np.shape(frame[1 if manifold else 0])[-2],
                  rL=np.shape(frame[2 if manifold else 1])[-3], rR=np.shape(frame[3 if manifold else 1])[-3])
    for names, given, fix in ((('V', 'H'), variations, "a UT3Variations' .data[:2] is (V, H), and "
                               'ufv_conversions.t3variations_to_ut3variations(variations, N=%(N)d, nD=%(nD)d, '
                               'nU=%(nU)d, rL=%(rL)d, rR=%(rR)d) converts ragged variations at this frame\\'s widths'
                               % widths),
                              (('D_dot', 'L_dot'), core_directions, "a uniform tensor's .data[:2] is (D_dot, L_dot), "
                               'and ut3_conversions.t3_to_ut3(direction, N=%(N)d, n=%(nD)d, r=%(rL)d) converts a '
                               "ragged one at this frame's widths" % widths)):
""", 'E8 E9 the code')

# ------------------------------------------------------------------------------- F6: _require_ragged_engine_sample
t = sub(t, """    ``TypeError`` naming the fix), and an entries index of ``d`` members (a ``ValueError``); its members are read
    after. Also called by""", """    ``TypeError`` naming the fix), and an entries index of ``d`` members (a ``ValueError``); the input jets' members by
    ``packing._is_member`` (a ``TypeError``), the entries index's after (``packing._require_index_members``). Also
    called by""", 'F6 the docstring')
t = sub(t, """    if kind == 'entries' and len(sample) != d:
        raise ValueError('sampling_variables: the entries index has one member per mode, d = %d; got %d'
                         % (d, len(sample)))
""", """    if kind == 'entries' and len(sample) != d:
        raise ValueError('sampling_variables: the entries index has one member per mode, d = %d; got %d'
                         % (d, len(sample)))
    if kind != 'entries':                               # the input jets' members, by the layer's rule (F6)
        for i, w in enumerate(sample):
            if not packing._is_member(w):
                raise TypeError('sampling_variables: every input is one array (numpy or jax); w[%d] is a %s'
                                % (i, type(w).__name__))
""", 'F6 the code')

F[P] = t
F.write()
