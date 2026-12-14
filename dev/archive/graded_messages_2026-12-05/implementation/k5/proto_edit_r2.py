#!/usr/bin/env python3
"""K5's prototype, revision 2 (applied after proto_edit.py and proto_edit_r1.py; design review round 1): one ending for
every packed-only refusal, `packing._packed_refusal_end` (F1); the uniform reader checks the directions and `Vc`
before anything reads them (F5), in the prose's words; `ut3_unscale_coordinates` selects the TT supercore too (F3).

    python3 proto_edit_r2.py TREE
"""
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1])


def edit(rel, old, new, count=1):
    path = ROOT / rel
    text = path.read_text()
    n = text.count(old)
    if n != count:
        raise SystemExit('%s: expected %d occurrence(s), found %d of:\n%s' % (rel, count, n, old))
    path.write_text(text.replace(old, new))


PK = 't3toolbox/backend/packing.py'
edit(PK, '''def _read_int(''', '''def _packed_refusal_end(
        value:  typ.Any,                    # what a caller was given where one array, the packed form, is due
        fix:    typ.Optional[str],          # the fix for anything else: the packer, with its arguments; None: none
) -> str:                                   # how the refusal ends: what was given, then the fix
    \'\'\'The end of a refusal where the packed form, one array, is due: the frontend's ``PackedVectors`` is told its
    ``.array`` (recognised by its type's name, as in :py:func:`_ragged_refusal_end`: the backend does not import the
    frontend); anything else is named, then the fix.\'\'\'
    if type(value).__name__ == 'PackedVectors':
        return '; got a PackedVectors (its .array is the packed array)'
    return '; got %s%s' % (_given(value), '' if fix is None else '; ' + fix)


def _read_int(''')

SV = 't3toolbox/backend/sampling_variables.py'
text = (ROOT / SV).read_text()
start, end = text.index('def _require_uniform_engine_arguments('), text.index('def sampling_variables(')
CORE = {'V': '(nU,N)', 'H': '(rL,nD,rR)', 'D_dot': '(nD,N)', 'L_dot': '(rL,nD,rL)'}
text = text[:start] + '''def _require_uniform_engine_arguments(kind, frame, sample, order, y, full_weight, variations, core_directions, Vc,
                                      held):
    \'\'\'The uniform layout takes the packed form only, refused on entry before any shape is read (prototype r2).\'\'\'
    N = frame_padded_width(frame)
    end = packing._packed_refusal_end
    if packing._form(sample) != 'packed':
        if kind == 'entries':
            raise TypeError("sampling_variables: on a uniform frame the entries index is one integer array, (d,)+W"
                            + end(sample, "pack numpy's multi-index with packing.pack_index(index)"))
        raise TypeError('sampling_variables: on a uniform frame the input jets are one packed array, (d,)+F_in+W+(N,)'
                        + end(sample, 'pack them once with packing.pack_vectors(ww, N=%d%s)'
                              % (N, ', len_P=%d' % len(order) if order else '')))
    if kind == 'probe':
        for what, name, given in (('y', 'y', y), ('the full weight', 'full_weight', full_weight)):
            if given is not None and packing._form(given) != 'packed':
                raise TypeError('sampling_variables: on a uniform frame %s of the probe kind is one packed array, '
                                '(d,)+F+W+C+(N,)%s' % (what, end(given, 'pack it with packing.pack_vectors(%s, N=%d)'
                                                                   % (name, N))))
    for name in (() if held is None else held.keys()):
        if _per(name, kind) == 'mode' and packing._form(held[name]) != 'packed':
            word = 'c' if name in ('Jp', 'r') else name
            raise TypeError('sampling_variables: on a uniform frame the held %s (the c of a transpose, the r of a '
                            'Hessian) is one packed array, (d,)+F+W+[K]+C+(N,)%s'
                            % (name, end(held[name], 'pack it with packing.pack_vectors(%s, N=%d)' % (word, N))))
    core = CORE_TABLE
    for names, given, fix in ((('V', 'H'), variations, "a UT3Variations' .data[:2] is (V, H), and "
                               'ufv_conversions.t3variations_to_ut3variations converts ragged variations'),
                              (('D_dot', 'L_dot'), core_directions, "a uniform tensor's .data[:2] is (D_dot, L_dot), "
                               'and ut3_conversions.t3_to_ut3 converts a ragged one')):
        if given is not None:
            for name, supercore in zip(names, given):
                if packing._form(supercore) != 'packed':
                    raise TypeError('sampling_variables: on a uniform frame the direction %s is one supercore, '
                                    '(d,)+K+C+%s%s' % (name, core[name], end(supercore, fix)))
    if Vc is not None and packing._form(Vc) != 'packed':
        raise TypeError('sampling_variables: on a uniform frame Vc is one supercore, (d,)+C+(nU,N)' + end(Vc, None))


'''.replace('CORE_TABLE', repr(CORE)) + text[end:]
(ROOT / SV).write_text(text)
edit(SV, '''        _require_uniform_engine_arguments(kind, frame, sample, order, y, full_weight, Vc, held)''',
     '''        _require_uniform_engine_arguments(kind, frame, sample, order, y, full_weight, variations, core_directions,
                                          Vc, held)''')

DP = 't3toolbox/backend/data_preparation.py'
edit(DP, '''        raise TypeError('ut3_unscale_coordinates: scales is one packed array of shape (d, N); got %s; pack it with '
                        'packing.pack_vectors(scales, N=%d)' % (packing._given(scales), N))''',
     '''        raise TypeError('ut3_unscale_coordinates: scales is one packed array, (d, N) = %s, one scale per coordinate%s'
                        % ((d, N), packing._packed_refusal_end(scales, 'pack it with packing.pack_vectors(scales, N=%d)'
                                                               % N)))''')
edit(DP, '''    return xnp.asarray(B, dtype=dtype) * scales_dCnN, tt_supercore, shape, masks''', '''    down, left = np.asarray(masks[0], dtype=bool), np.asarray(masks[1], dtype=bool)      # host: (d,)+C+(n,), (d+1,)+C+(r,)
    tt_mask = left[:-1][..., :, None, None] & down[..., None, :, None] & left[1:][..., None, None, :]
    gnp, _, _ = get_backend(False, is_jax_ndarray(tt_supercore))
    G = gnp.where(tt_mask, tt_supercore, gnp.zeros((), dtype=tt_supercore.dtype))            # the TT padding: zero
    return xnp.asarray(B, dtype=dtype) * scales_dCnN, G, shape, masks''')
print('proto_edit_r2: done')
