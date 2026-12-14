"""K7 revision 1: the library changes of the design, applied to a scratch tree (never the working tree).

    python -B k7/proto_lib.py TREE [PARTS]      PARTS: comma-separated of G1,F14,F5,F6,S4 (default: all)

G1: fitting._require_at_frame masks the uniform frames and compares their mode sizes and masks first (m2).
F14: sampling_variables.frame_form refuses a store in the other layout's container (F1 to F4; O2).
F5: the sample's members by packing._is_member on the frontend rescalings and the four backend faces (O4, m5),
    through one private reader, jets._require_sample_members.
F6: the ragged sample's members by the same rule, in _require_ragged_engine_sample (the engine's entry and the
    oracle's sums-only route).
G3: the precondition sentences of affine_jet and the backend batch's data_metric (the texts of prose §1.5).
S4: the refusals of probe_data_metric and affine_jet that named a PackedVectors' .array (C3, C4, C8).
Each edit asserts that its old text occurs once."""
import sys

tree = sys.argv[1]
parts = set((sys.argv[2] if len(sys.argv) > 2 else 'G1,F14,F5,F6,S4,G3').split(','))
B = tree + '/t3toolbox/'


def edit(path, old, new):
    text = open(B + path).read()
    assert text.count(old) == 1, (path, text.count(old), old[:80])
    open(B + path, 'w').write(text.replace(old, new))


if 'G1' in parts:
    edit('fitting.py', """    ``T3Tangent``'s same-tangent-space guard. On the uniform layer the compare is on the four supercores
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
""")
    edit('fitting.py', 'import t3toolbox.backend.ufv_conversions as ufv_conversions\n',
         'import t3toolbox.backend.ufv_conversions as ufv_conversions\nimport t3toolbox.backend.ufv_masking as ufv_masking\n')

if 'F14' in parts:
    edit('backend/sampling_variables.py', """                         % (len(frame), 'uniform' if uniform else 'ragged'))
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
""")

if 'F5' in parts:
    edit('backend/jets.py', """def _require_probe_data(""", """def _require_sample_members(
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


def _require_probe_data(""")
    edit('fitting.py', """    backend_jets._require_ragged(sample, name, 'sample')
    for i, w_PWo in enumerate(sample):
        if np.ndim(w_PWo) == 0:
            raise ValueError('%s: sample (mode %d) has shape (); an input jet has at least one axis, its mode edge last'
                             % (name, i))
    return""", """    backend_jets._require_ragged(sample, name, 'sample')
    backend_jets._require_sample_members(sample, name)
    return""")
    p = 'backend/data_preparation.py'
    edit(p, 'from t3toolbox.backend.jets import _require_same_count\n',
         'from t3toolbox.backend.jets import _require_same_count, _require_sample_members\n')
    for fn in ('probe_rescale_direction', 'apply_rescale_direction', 'probe_rescale_coordinates',
               'apply_rescale_coordinates'):
        text = open(B + p).read()
        start = text.index("    name = '%s'\n" % fn)
        old = "    _require_ragged(sample, name, 'sample')\n"
        at = text.index(old, start)
        text = text[:at] + old + "    _require_sample_members(sample, name)\n" + text[at + len(old):]
        open(B + p, 'w').write(text)

if 'F6' in parts:
    edit('backend/sampling_variables.py', """    if kind == 'entries' and len(sample) != d:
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
""")

if 'S4' in parts:
    edit('backend/jets.py', """        raise TypeError('%s: %s is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors '
                        '(its .unpack() is the ragged form, its .array the packed one)' % (name, what))""",
         """        raise TypeError('%s: %s is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors '
                        '(its .unpack() is the ragged form)' % (name, what))""")
    edit('backend/jets.py', """            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a PackedVectors (its '
                            '.array is the packed array)' % (name, what))""",
         """            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a PackedVectors (its '
                            '.array is the packed array, whose padding must be finite: this function holds no masks)'
                            % (name, what))""")
    edit('backend/jets.py', """            raise TypeError('affine_jet: %s is a tuple or a list of d arrays (ragged) or one packed array; got a '
                            'PackedVectors (its .unpack() is the ragged form, its .array the packed one)'""",
         """            raise TypeError('affine_jet: %s is a tuple or a list of d arrays (ragged) or one packed array; got a '
                            'PackedVectors (its .unpack() is the ragged form)'""")
if 'G3' in parts:
    edit('backend/jets.py', '''    direction has the form and the shapes of ``ww``.
''', '''    direction has the form and the shapes of ``ww``. It holds no masks:
    on vectors packed for the uniform layout each padded slot of the result is the matching slot of the point or of a
    direction, so with zero padding in, the result's padding is zero (and junk in a padding stays in the padding: it
    reaches no real slot).
''')
    edit('backend/fitting.py', '''        stack of directions raises when the batch has a full weight; the block weight needs none).
''', '''        stack of directions raises when the batch has a full weight; the block weight needs none). It holds no masks:
        on a packed probe batch, with zero padding in ``r`` and finite padding in the full weight, the result's padding
        is zero (the frontend batch, which carries the mode sizes, selects the padding away).
''')
print('applied', sorted(parts))
