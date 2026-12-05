"""K7 part D, step 1: ``t3toolbox/fitting.py`` (K7_DESIGN_NOTE.md §2 D; prose_edits.md §1.4, §1.6).

- G-1 (prose §1.4, ``k7/proto_lib.py`` part ``G1``, verbatim): ``_require_at_frame`` compares a uniform trial
  tangent's frame's mode sizes and rank masks first (structural: refused in safe mode, in unsafe mode and under
  ``jit``), then the four supercores masked by ``ufv_masking.ufv_apply_frame_masks``; the import of ``ufv_masking``.
- F5 (prose §1.6, part ``F5``): ``_sample_widths`` reads each member of the sample by
  ``jets._require_sample_members`` in place of its own loop; its docstring says so (prose-only text).
- The two frontend rescalings' ``Raises``: the ``TypeError`` item gains a member of the sample that is not an array
  (prose-only text; the ``ValueError`` item already names a member with no axis).

    python3 -B stepD1_fitting.py TREE
"""
import sys

from _edit import Files, sub

F = Files(sys.argv[1])
P = 't3toolbox/fitting.py'
t = F[P]

# ------------------------------------------------------------------------------------------------------------- G-1
t = sub(t, """    ``T3Tangent``'s same-tangent-space guard. On the uniform layer the compare is on the four supercores
    (``frame.data[:4]``) -- the full ``.data`` carries the int-tuple ``shape`` that safety's array compare
    cannot take -- mirroring ``UT3Tangent._check_same_tangent_space``.'''
    a, b = (frame.data[:4], p.frame.data[:4]) if _is_uniform_frame(frame) else (frame.data, p.frame.data)
""", """    ``T3Tangent``'s same-tangent-space guard. On the uniform layer, as in ``UT3Tangent``'s guard and
    ``stack_tangents``: the mode sizes and the rank masks compared first (structural, always: different masks are
    a different tangent space), then the four supercores masked (``ufv_masking.ufv_apply_frame_masks``), since the
    tangent space depends only on the real slots and frames equal up to don't-care padding are the same frame.'''
    if _is_uniform_frame(frame) and isinstance(p.frame, ubv.UT3Frame):
        if p.frame is not frame and (tuple(p.frame.shape) != tuple(frame.shape) or p.frame.masks != frame.masks):
            raise ValueError("trial tangent must live at the model's frame: its frame has %s, a different tangent "
                             'space' % ('other mode sizes (%s vs %s)' % (tuple(p.frame.shape), tuple(frame.shape))
                                        if tuple(p.frame.shape) != tuple(frame.shape) else 'other rank masks'))
        a, b = ufv_masking.ufv_apply_frame_masks(frame.data), ufv_masking.ufv_apply_frame_masks(p.frame.data)
    else:
        a, b = (frame.data[:4], p.frame.data[:4]) if _is_uniform_frame(frame) else (frame.data, p.frame.data)
""", 'G1 the guard')
t = sub(t, 'import t3toolbox.backend.ufv_conversions as ufv_conversions\n',
        'import t3toolbox.backend.ufv_conversions as ufv_conversions\n'
        'import t3toolbox.backend.ufv_masking as ufv_masking\n', 'G1 the import')

# -------------------------------------------------------------------------------------------- F5: _sample_widths
t = sub(t, '''    """The mode sizes read off a ragged sample, its form first: the container (``jets._require_ragged``: a single
    array names :py:func:`~t3toolbox.backend.packing.unpack_vectors`, a ``PackedVectors`` its ``.unpack()``), then
    each member's axis (a member with none, a number, has no width to read: a ``ValueError``)."""
    backend_jets._require_ragged(sample, name, 'sample')
    for i, w_PWo in enumerate(sample):
        if np.ndim(w_PWo) == 0:
            raise ValueError('%s: sample (mode %d) has shape (); an input jet has at least one axis, its mode edge last'
                             % (name, i))
    return''', '''    """The mode sizes read off a ragged sample, its form first: the container (``jets._require_ragged``: a single
    array names :py:func:`~t3toolbox.backend.packing.unpack_vectors`, a ``PackedVectors`` its ``.unpack()``), then
    each member by ``jets._require_sample_members`` (one that is not an array, a ``TypeError``; one with no axis, a
    number, has no width to read: a ``ValueError``)."""
    backend_jets._require_ragged(sample, name, 'sample')
    backend_jets._require_sample_members(sample, name)
    return''', 'F5 _sample_widths')

# ------------------------------------------------------------------------------- F5: the two rescalings' Raises
t = sub(t, '''        If ``sample``, ``y`` or ``scales`` is not a tuple or a list, or ``order`` is not a tuple of integers.
''', '''        If ``sample``, ``y`` or ``scales`` is not a tuple or a list, a member of ``sample`` is not an array (numpy
        or jax), or ``order`` is not a tuple of integers.
''', 'F5 probe_rescale_coordinates Raises')
t = sub(t, '''        If ``sample`` or ``scales`` is not a tuple or a list, ``y`` is a tuple, a list or a ``PackedVectors``, or
        ``order`` is not a tuple of integers.
''', '''        If ``sample`` or ``scales`` is not a tuple or a list, a member of ``sample`` is not an array (numpy or jax),
        ``y`` is a tuple, a list or a ``PackedVectors``, or ``order`` is not a tuple of integers.
''', 'F5 apply_rescale_coordinates Raises')

F[P] = t
F.write()
