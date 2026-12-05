#!/usr/bin/env python3
"""K5's prototype, revision 1 (applied after proto_edit.py): the rules stated once (the engine's y / full weight
through `packing._check_against_z`, its block weight through `jets._read_block_weight`), `frame_padded_width`,
`pack_batch` on a ragged batch only, a PackedVectors named where the backend meets one.

    python3 proto_edit_r1.py TREE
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


SV = 't3toolbox/backend/sampling_variables.py'
# the engine's three statements of the data rules go; one private adapter on packing's core and jets' block reader
text = (ROOT / SV).read_text()
start, end = text.index('def _data_space_arrays('), text.index('def _entry(')
text = text[:start] + '''def _check_data_space(
        setting:   _Setting,
        value:     typ.Any,                 # y or the full weight, in the layout's form
        size_one:  typ.Tuple[str, ...],     # ('C',) for y, ('W', 'C') for the full weight
        what:      str,                     # 'the data y' | 'the full weight'
) -> None:
    \'\'\'y or the full weight against z's shapes read off the setting, by packing's rule core (prototype).\'\'\'
    kind, W, C = setting.kind, setting.W, setting.C
    F = setting.box if kind != 'entries' else ()
    body = F + W + C
    if kind != 'probe':
        expected, lead = body, 0
    elif setting.masks is None:
        expected, lead = tuple(body + (n,) for n in setting.sizes['N']), 0
    else:
        expected, lead = (setting.d,) + body + (setting.sizes['N'][0],), 1
    start = lead + len(F) + (0 if 'W' in size_one else len(W))
    loose = tuple(range(start, lead + len(F) + len(W) + len(C)))
    packing._check_against_z(kind, value, expected, loose, size_one, what,
                             '(F = %s, W = %s, C = %s)' % (setting.box, W, C))


''' + text[end:]
(ROOT / SV).write_text(text)
edit(SV, '''    for checker, given in ((_check_y, y), (_check_full_weight, full_weight)):
        if given is not None:                           # as given: ragged against N_i, packed against N
            edges = setting.sizes['N']                  # ragged N_i; uniform the padded N
            checker(setting, given, edges)
    if block_weight is not None:
        _check_block_weight(setting, block_weight)''', '''    for given, size_one, what in ((y, ('C',), 'the data y'), (full_weight, ('W', 'C'), 'the full weight')):
        if given is not None:
            _check_data_space(setting, given, size_one, what)
    jets._read_block_weight(block_weight, ((setting.d,) if kind == 'probe' else ()) + (setting.box if kind != 'entries'
                            else ()), kind, setting.order, 'sampling_variables')''')
edit(SV, 'from t3toolbox.backend.jets import _lowest_precision_dtype\n',
     'from t3toolbox.backend.jets import _lowest_precision_dtype\nimport t3toolbox.backend.jets as jets\n')

# frame_padded_width
edit(SV, '''def computed_names(''', '''def frame_padded_width(
        frame:  typ.Tuple,                  # a uniform frame or point (frame_form)
) -> int:                                   # N, the padded width of the supercores' mode axis
    \'\'\'The padded width N of a uniform frame or point (prototype).\'\'\'
    layout, _ = frame_form(frame)
    if layout != 'uniform':
        raise TypeError('frame_padded_width: a ragged frame has no padded width (its per-mode objects are a tuple or a '
                        'list of d arrays, never packed); got a ragged one (tuples of cores)')
    return int(np.shape(frame[0])[-1])


def computed_names(''')
edit(SV, """    'HeldVariables',""", """    'HeldVariables',
    'frame_padded_width',""")

# _check_form: an object that is not an array where one array is due (a PackedVectors named)
edit(SV, '''        if isinstance(value, (tuple, list)):
            raise TypeError('sampling_variables: the held %s is one array of shape %s; got a %s%s\'''',
     '''        if type(value).__name__ == 'PackedVectors':
            raise TypeError('sampling_variables: the held %s is one array of shape %s; got a PackedVectors (%s)'
                            % (where, expected, 'its .array is the packed array' if per == 'mode' else
                               'an apply or entries c has no mode axis: one array'))
        if isinstance(value, (tuple, list)):
            raise TypeError('sampling_variables: the held %s is one array of shape %s; got a %s%s\'''')

# pack_batch: a ragged batch only; N=None the largest width of its ragged members; no member: nothing to pack
UF = 't3toolbox/backend/uniform_fitting.py'
edit(UF, '''    kind, order = batch.kind, batch.order
    if kind == 'entries':                                   # nothing to pad: pack_index
        return dc.replace(batch, sample=packing.pack_index(batch.sample))
    members = [('the sample', batch.sample)]
    if kind == 'probe':
        members += [('y', batch.y), ('the full weight', batch.full_weight)]
    ragged = [(name, value) for name, value in members if isinstance(value, (tuple, list))]''',
     '''    kind, order = batch.kind, batch.order
    members = [('the sample', batch.sample)]
    if kind == 'probe':
        members += [('y', batch.y), ('the full weight', batch.full_weight)]
    present = [(name, value) for name, value in members if value is not None]
    if not present:
        raise ValueError('pack_batch: this batch has no per-mode member (no sample%s): there is nothing to pack'
                         % (', no y and no full weight' if kind == 'probe' else ''))
    for name, value in present:
        if packing._form(value) != 'ragged':
            raise TypeError('pack_batch: packs a ragged batch once, every per-mode member a tuple or a list of d '
                            'arrays; %s is %s' % (name, 'one array (packed already)' if packing._form(value) == 'packed'
                                                  else packing._given(value)))
    if kind == 'entries':                                   # nothing to pad: pack_index
        return dc.replace(batch, sample=packing.pack_index(batch.sample))
    ragged = present''')
edit(UF, '''    if N is None:
        N = (max(sizes['the sample']) if 'the sample' in sizes else int(np.shape(batch.sample)[-1]))''',
     '''    if N is None:
        N = max(max(widths) for widths in sizes.values())''')
edit(UF, '''    sample = packing.pack_vectors(batch.sample, N, len_P=len(order))''',
     '''    sample = None if batch.sample is None else packing.pack_vectors(batch.sample, N, len_P=len(order))''')

# the backend batch's reader of W names a PackedVectors' two ways back
FI = 't3toolbox/backend/fitting.py'
edit(FI, '''            raise TypeError('LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array '
                            'whose first axis is the mode (packed); got %s' % packing._given(self.sample))''',
     '''            raise TypeError('LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array '
                            'whose first axis is the mode (packed); got %s' % (
                                'a PackedVectors (its .unpack() is the ragged form, its .array the packed one)'
                                if type(self.sample).__name__ == 'PackedVectors' else packing._given(self.sample)))''')
print('proto_edit_r1: done')
