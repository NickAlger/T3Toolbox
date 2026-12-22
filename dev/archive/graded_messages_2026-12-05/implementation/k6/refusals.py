"""K6's refusal table, run: every row of k6/prose_edits.md §0 with its exception, its whole message, and its named fix
run against the ragged call it names (equal values).

Usage: PYTHONPATH=<tree> python -B refusals.py      (the tree after part R; on today's tree it records today's words)

A row is (id, the call, the exception expected, the message expected, the fix: a call whose result must equal the
reference call's, or None where the refusal has no fix to run). The record prints each row: PASS when the exception
type and the whole message match and the fix runs to the reference values; else what happened.
"""
import re
import sys

import numpy as np

import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.jets as jets
import t3toolbox.backend.packing as packing
import t3toolbox.fitting as fitting
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3

SHAPE = (4, 5, 6)
rng = np.random.default_rng(0)
order = (2,)
F = (3,)
y = [rng.standard_normal(F + (7, N)) for N in SHAPE]                 # probe data, F + W + (Ni,)
ya = rng.standard_normal(F + (7,))                                    # apply data, F + W
ww = [rng.standard_normal((2, 7, N)) for N in SHAPE]                  # input jets, F_in = (2,)
scales = [10.0 ** rng.uniform(-1, 1, size=N) for N in SHAPE]
packed_y, pv_y = packing.pack_vectors(y), ut3.PackedVectors.pack(y)
packed_ww, pv_ww = packing.pack_vectors(ww, len_P=1), ut3.PackedVectors.pack(ww, order=(1,))
packed_s, pv_s = packing.pack_vectors(scales), ut3.PackedVectors.pack(scales)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
UNPACK = '; for one packed array use packing.unpack_vectors(packed, mode_sizes); got one array (packed)'
PV_UNPACK = '; got a PackedVectors (its .unpack() is the ragged form)'
PV_BOTH = '; got a PackedVectors (its .unpack() is the ragged form, its .array the packed one)'


def same(a, b):
    if hasattr(a, 'data') and not isinstance(a, np.ndarray):      # a tensor: its cores
        return same(a.data, b.data)
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
    if a is None or b is None:
        return a is b
    return np.array_equal(np.asarray(a), np.asarray(b))


ROWS = []


def row(rid, call, error, words, fix=None, reference=None):
    ROWS.append((rid, call, error, words, fix, reference))


# --- J: the kind-first functions, a probe argument in another container (J1) -----------------------------------
PROBE_DATA = [('probe_derivatives_to_taylor', 'jets', lambda v: jets.probe_derivatives_to_taylor(order, v)),
              ('probe_taylor_to_derivatives', 'jets', lambda v: jets.probe_taylor_to_derivatives(order, v)),
              ('probe_data_block_norms', 'y', lambda v: prep.probe_data_block_norms(order, v)),
              ('probe_rescale_direction', 'y', lambda v: prep.probe_rescale_direction(order, ww, v, 2.0)),
              ('probe_rescale_coordinates', 'y', lambda v: prep.probe_rescale_coordinates(order, ww, v, scales)),
              ('fitting.probe_rescale_coordinates', 'y', lambda v: fitting.probe_rescale_coordinates(order, ww, v, scales))]
for name, what, f in PROBE_DATA:
    short = name.split('.')[-1]
    row('J1 %s packed' % name, lambda f=f: f(packed_y), TypeError,
        '%s: %s is a tuple or a list of d arrays, one per mode%s' % (short, what, UNPACK),
        lambda f=f: f(packing.unpack_vectors(packed_y, SHAPE)), lambda f=f: f(y))
    row('J1 %s PackedVectors' % name, lambda f=f: f(pv_y), TypeError,
        '%s: %s is a tuple or a list of d arrays, one per mode%s' % (short, what, PV_UNPACK),
        lambda f=f: f(pv_y.unpack()), lambda f=f: f(y))
    row('J2 %s empty' % name, lambda f=f: f([]), ValueError, '%s: %s has no mode (an empty list)' % (short, what))
    row('J3 %s a size-1 jet axis' % name, lambda f=f: f([y[0], y[1][:1], y[2]]), ValueError,
        '%s: %s (mode 1) has shape (1, 7, 5); it leads with the jet axes F = (3,) exactly, then has a mode edge'
        % (short, what))
# hostile padding: a packed array with nan and inf in its padding is refused; the fix, unpack_vectors, drops the padding,
# so the ragged call it makes is the clean one
hostile_y = packed_y.copy()
for i, N in enumerate(SHAPE):
    hostile_y[i, ..., N:] = np.where(np.arange(hostile_y.shape[-1] - N) % 2, np.nan, np.inf)
for name, f in (('probe_derivatives_to_taylor', lambda v: jets.probe_derivatives_to_taylor(order, v)),
                ('probe_data_block_norms', lambda v: prep.probe_data_block_norms(order, v))):
    row('J1 %s packed, nan and inf in the padding' % name, lambda f=f: f(hostile_y), TypeError,
        '%s: %s is a tuple or a list of d arrays, one per mode%s' % (name, 'jets' if 'jets' in name or 'taylor' in name
                                                                    else 'y', UNPACK),
        lambda f=f: f(packing.unpack_vectors(hostile_y, SHAPE)), lambda f=f: f(y))
# the sample and the scales of the rescalings (J9, J10)
for name, f in (('probe_rescale_direction', lambda s: prep.probe_rescale_direction(order, s, y, 2.0)),
                ('apply_rescale_direction', lambda s: prep.apply_rescale_direction(order, s, ya, 2.0)),
                ('probe_rescale_coordinates', lambda s: prep.probe_rescale_coordinates(order, s, y, scales)),
                ('apply_rescale_coordinates', lambda s: prep.apply_rescale_coordinates(order, s, ya, scales)),
                ('fitting.probe_rescale_coordinates', lambda s: fitting.probe_rescale_coordinates(order, s, y, scales)),
                ('fitting.apply_rescale_coordinates', lambda s: fitting.apply_rescale_coordinates(order, s, ya, scales))):
    short = name.split('.')[-1]
    row('J9 %s sample packed' % name, lambda f=f: f(packed_ww), TypeError,
        '%s: sample is a tuple or a list of d arrays, one per mode%s' % (short, UNPACK),
        lambda f=f: f(packing.unpack_vectors(packed_ww, SHAPE)), lambda f=f: f(ww))
    row('J9 %s sample PackedVectors' % name, lambda f=f: f(pv_ww), TypeError,
        '%s: sample is a tuple or a list of d arrays, one per mode%s' % (short, PV_UNPACK),
        lambda f=f: f(pv_ww.unpack()), lambda f=f: f(ww))
    row('J9 %s sample empty' % name, lambda f=f: f([]), ValueError, '%s: sample has no mode (an empty list)' % short)
for name, f in (('probe_rescale_coordinates', lambda s: prep.probe_rescale_coordinates(order, ww, y, s)),
                ('apply_rescale_coordinates', lambda s: prep.apply_rescale_coordinates(order, ww, ya, s))):
    row('J10 %s scales packed' % name, lambda f=f: f(packed_s), TypeError,
        '%s: scales is a tuple or a list of d arrays, one per mode%s' % (name, UNPACK),
        lambda f=f: f(packing.unpack_vectors(packed_s, SHAPE)), lambda f=f: f(scales))
    row('J10 %s scales PackedVectors' % name, lambda f=f: f(pv_s), TypeError,
        '%s: scales is a tuple or a list of d arrays, one per mode%s' % (name, PV_UNPACK),
        lambda f=f: f(pv_s.unpack()), lambda f=f: f(scales))
    row('J10 %s scales empty' % name, lambda f=f: f([]), ValueError, '%s: scales has no mode (an empty list)' % name)

# --- J4, J5, J6: the apply and entries faces ----------------------------------------------------------------------
APPLY_DATA = [('apply_derivatives_to_taylor', 'jets', 'apply', lambda v: jets.apply_derivatives_to_taylor(order, v),
               'probe_derivatives_to_taylor', lambda: jets.probe_derivatives_to_taylor(order, y),
               lambda v: jets.probe_derivatives_to_taylor(order, v)),
              ('apply_taylor_to_derivatives', 'jets', 'apply', lambda v: jets.apply_taylor_to_derivatives(order, v),
               'probe_taylor_to_derivatives', lambda: jets.probe_taylor_to_derivatives(order, y),
               lambda v: jets.probe_taylor_to_derivatives(order, v)),
              ('apply_data_block_norms', 'y', 'apply', lambda v: prep.apply_data_block_norms(order, v),
               'probe_data_block_norms', lambda: prep.probe_data_block_norms(order, y),
               lambda v: prep.probe_data_block_norms(order, v)),
              ('apply_rescale_direction', 'y', 'apply', lambda v: prep.apply_rescale_direction(order, ww, v, 2.0),
               'probe_rescale_direction', lambda: prep.probe_rescale_direction(order, ww, y, 2.0),
               lambda v: prep.probe_rescale_direction(order, ww, v, 2.0)),
              ('apply_rescale_coordinates', 'y', 'apply', lambda v: prep.apply_rescale_coordinates(order, ww, v, scales),
               'probe_rescale_coordinates', lambda: prep.probe_rescale_coordinates(order, ww, y, scales),
               lambda v: prep.probe_rescale_coordinates(order, ww, v, scales)),
              ('entries_data_block_norms', 'y', 'entries', lambda v: prep.entries_data_block_norms(v),
               'probe_data_block_norms', lambda: prep.probe_data_block_norms((), [a[0] for a in y]),
               lambda v: prep.probe_data_block_norms((), [a[0] for a in v]))]
for name, what, kind, f, twin, twin_call, twin_of in APPLY_DATA:
    for label, value, given, fixed in (('a list (probe data)', y, 'list', y), ('a tuple', tuple(y), 'tuple', tuple(y)),
                                       ('a PackedVectors', pv_y, 'PackedVectors', None)):
        row('J4 %s %s' % (name, label), lambda f=f, value=value: f(value), TypeError,
            '%s: %s of the %s kind is one array, never a tuple or a list; got a %s (for probe data, one array per '
            'mode, call %s%s)' % (name, what, kind, given, twin, ' on its .unpack()' if fixed is None else ''),
            lambda twin_of=twin_of, value=value, fixed=fixed: twin_of(value.unpack() if fixed is None else fixed),
            twin_call)
    if kind == 'apply':
        row('J5 %s a size-1 jet axis' % name, lambda f=f: f(ya[:1]), ValueError,
            '%s: %s has shape (1, 7); it leads with the jet axes F = (3,) exactly' % (name, what))

# --- J7, J8: the jet shape, the direction's jet variables, the length ---------------------------------------------
for name, f in (('probe_derivatives_to_taylor', lambda o: jets.probe_derivatives_to_taylor(o, y)),
                ('apply_data_block_norms', lambda o: prep.apply_data_block_norms(o, ya)),
                ('probe_rescale_coordinates', lambda o: prep.probe_rescale_coordinates(o, ww, y, scales))):
    row('J7 %s an integer order' % name, lambda f=f: f(2), TypeError,
        '%s: order is the jet shape, a tuple of maximum orders, one per jet variable (() for none, (n,) for one), '
        'got 2.' % name)
    row('J7 %s a negative order' % name, lambda f=f: f((-1,)), ValueError,
        '%s: every entry of the jet shape is >= 0, got (-1,).' % name)
for name, f in (('probe_rescale_direction', prep.probe_rescale_direction),
                ('apply_rescale_direction', prep.apply_rescale_direction)):
    data = y if name.startswith('probe') else ya
    row('J8 %s no jet variable' % name, lambda f=f, data=data: f((), ww, data, 2.0), ValueError,
        '%s needs a jet shape with at least one jet variable: with no jets a sample has no direction' % name)
    row('J8 %s two lengths for one variable' % name, lambda f=f, data=data: f(order, ww, data, (2.0, 3.0)),
        ValueError, '%s: length is one number, or one per jet variable (1); got shape (2,)' % name)

# --- C: K1's functions, the carried words -------------------------------------------------------------------------
for name, what, f in (('probe_jet_to_dual_jet', 'the jet', lambda v: jets.probe_jet_to_dual_jet(order, v, None, None)),
                      ('probe_dual_jet_to_jet', 'the dual jet', lambda v: jets.probe_dual_jet_to_jet(order, v, None, None)),
                      ('prepare_probe_derivative_data', 'y', lambda v: jets.prepare_probe_derivative_data(order, v)),
                      ('prepare_probe_derivative_data', 'validation',
                       lambda v: jets.prepare_probe_derivative_data(order, y, None, v))):
    row('C1 %s %s packed' % (name, what), lambda f=f: f(packed_y), TypeError,
        '%s: %s is a tuple or a list of d arrays, one per mode%s' % (name, what, UNPACK),
        lambda f=f: f(packing.unpack_vectors(packed_y, SHAPE)), lambda f=f: f(y))
    row('C1 %s %s PackedVectors' % (name, what), lambda f=f: f(pv_y), TypeError,
        '%s: %s is a tuple or a list of d arrays, one per mode%s' % (name, what, PV_UNPACK),
        lambda f=f: f(pv_y.unpack()), lambda f=f: f(y))
full = [np.ones(F + (1, N)) for N in SHAPE]
row('C2 probe_jet_to_dual_jet the full weight packed', lambda: jets.probe_jet_to_dual_jet(order, y, None, packing.pack_vectors(full)),
    TypeError, 'probe_jet_to_dual_jet: the full weight is in the form of the jet, a tuple or a list of d = 3 arrays%s' % UNPACK,
    lambda: jets.probe_jet_to_dual_jet(order, y, None, packing.unpack_vectors(packing.pack_vectors(full), SHAPE)),
    lambda: jets.probe_jet_to_dual_jet(order, y, None, full))
row('C3 probe_data_metric r a PackedVectors', lambda: jets.probe_data_metric(order, pv_y, None, None, None), TypeError,
    'probe_data_metric: r is a tuple or a list of d arrays (ragged) or one packed array%s' % PV_BOTH,
    lambda: jets.probe_data_metric(order, pv_y.array, None, None, None),
    lambda: jets.probe_data_metric(order, packed_y, None, None, None))
row('C4 probe_data_metric ragged r, the full weight a PackedVectors',
    lambda: jets.probe_data_metric(order, y, None, ut3.PackedVectors.pack(full), None), TypeError,
    'probe_data_metric: the full weight is in the form of r, a tuple or a list of d = 3 arrays%s' % PV_UNPACK,
    lambda: jets.probe_data_metric(order, y, None, ut3.PackedVectors.pack(full).unpack(), None),
    lambda: jets.probe_data_metric(order, y, None, full, None))
row('C4 probe_data_metric ragged r, the full weight packed (words kept)',
    lambda: jets.probe_data_metric(order, y, None, packing.pack_vectors(full), None), TypeError,
    'probe_data_metric: the full weight is in the form of r, a tuple or a list of d = 3 arrays; pack both, or neither')
row('C4 probe_data_metric packed r, the full weight a PackedVectors',
    lambda: jets.probe_data_metric(order, packed_y, None, ut3.PackedVectors.pack(full), None), TypeError,
    'probe_data_metric: the full weight is in the form of r, one packed array; got a PackedVectors (its .array is the '
    'packed array)',
    lambda: jets.probe_data_metric(order, packed_y, None, ut3.PackedVectors.pack(full).array, None),
    lambda: jets.probe_data_metric(order, packed_y, None, packing.pack_vectors(full), None))
for name, kind, f, twin in (('apply_data_metric', 'apply', lambda v: jets.apply_data_metric(order, v, None, None, None),
                             'probe_data_metric'),
                            ('entries_data_metric', 'entries', lambda v: jets.entries_data_metric(v, None, None, None),
                             'probe_data_metric'),
                            ('apply_jet_to_dual_jet', 'apply', lambda v: jets.apply_jet_to_dual_jet(order, v, None, None),
                             'probe_jet_to_dual_jet'),
                            ('apply_dual_jet_to_jet', 'apply', lambda v: jets.apply_dual_jet_to_jet(order, v, None, None),
                             'probe_dual_jet_to_jet'),
                            ('prepare_apply_derivative_data', 'apply',
                             lambda v: jets.prepare_apply_derivative_data(order, v), 'prepare_probe_derivative_data')):
    what = {'apply_jet_to_dual_jet': 'the jet', 'apply_dual_jet_to_jet': 'the dual jet',
            'prepare_apply_derivative_data': 'y'}.get(name, 'r')
    o = order if name != 'entries_data_metric' else ()          # bound now: the lambdas run after the loop
    probe_f = {'probe_data_metric': lambda v, o=o: jets.probe_data_metric(o, v, None, None, None),
               'probe_jet_to_dual_jet': lambda v: jets.probe_jet_to_dual_jet(order, v, None, None),
               'probe_dual_jet_to_jet': lambda v: jets.probe_dual_jet_to_jet(order, v, None, None),
               'prepare_probe_derivative_data': lambda v: jets.prepare_probe_derivative_data(order, v)}[twin]
    data = y if name != 'entries_data_metric' else [a[0] for a in y]
    for label, value, given, fixed in (('a tuple', tuple(data), 'tuple', tuple(data)),
                                       ('a PackedVectors', ut3.PackedVectors.pack(data), 'PackedVectors', None)):
        row('C5 %s %s %s' % (name, what, label), lambda f=f, value=value: f(value), TypeError,
            '%s: %s of the %s kind is one array, never a tuple or a list; got a %s (for probe data, one array per '
            'mode, call %s%s)' % (name, what, kind, given, twin, ' on its .unpack()' if fixed is None else ''),
            lambda probe_f=probe_f, value=value, fixed=fixed: probe_f(value.unpack() if fixed is None else fixed),
            lambda probe_f=probe_f, data=data: probe_f(data))
row('C5 apply_data_metric the full weight a PackedVectors',
    lambda: jets.apply_data_metric(order, ya, None, pv_y, None), TypeError,
    'apply_data_metric: the full weight of the apply kind is one array, never a tuple or a list; got a PackedVectors '
    '(for probe data, one array per mode, call probe_data_metric on its .unpack())')
for name, f, shape in (('probe_data_metric', lambda b: jets.probe_data_metric(order, y, b, None, None), (3, 3)),
                       ('apply_data_metric', lambda b: jets.apply_data_metric(order, ya, b, None, None), (3,))):
    row('C7 %s the block weight a PackedVectors' % name, lambda f=f: f(ut3.PackedVectors.pack([np.ones(3)] * 3)),
        TypeError, '%s: the block weight is one array of the block shape %s (a number for entries), the same on both '
        'layouts, never a tuple or a list; got a PackedVectors' % (name, shape))
row('C7 derivative_block_weight_to_taylor a PackedVectors',
    lambda: jets.derivative_block_weight_to_taylor(order, ut3.PackedVectors.pack([np.ones(3)] * 3)), TypeError,
    'derivative_block_weight_to_taylor: it converts a block weight chosen for derivative residuals, one array, (d,)+F '
    'or F; got a PackedVectors (with no weight, prepare_probe_derivative_data and prepare_apply_derivative_data return '
    'the k! table)')
ww0 = [rng.standard_normal((7, N)) for N in SHAPE]
row('C8 affine_jet ww a PackedVectors', lambda: jets.affine_jet(ut3.PackedVectors.pack(ww0), ww0), TypeError,
    'affine_jet: ww is a tuple or a list of d arrays (ragged) or one packed array%s' % PV_BOTH,
    lambda: jets.affine_jet(ut3.PackedVectors.pack(ww0).unpack(), ww0), lambda: jets.affine_jet(ww0, ww0))
row('C8 affine_jet a direction a PackedVectors', lambda: jets.affine_jet(ww0, ut3.PackedVectors.pack(ww0)), TypeError,
    'affine_jet: direction 0 is a tuple or a list of d arrays (ragged) or one packed array%s' % PV_BOTH,
    lambda: jets.affine_jet(ww0, ut3.PackedVectors.pack(ww0).unpack()), lambda: jets.affine_jet(ww0, ww0))
row('C8 affine_jet no direction, ww a PackedVectors', lambda: jets.affine_jet(ut3.PackedVectors.pack(ww0)), TypeError,
    'affine_jet: ww is a tuple or a list of d arrays (ragged) or one packed array%s' % PV_BOTH,
    lambda: jets.affine_jet(ut3.PackedVectors.pack(ww0).array), lambda: jets.affine_jet(packing.pack_vectors(ww0)))

# --- D: the coordinate scales ---------------------------------------------------------------------------------------
HEAD = 'scales must be a tuple or a list with one array per mode (len=d=3, elm_shape=(Ni,))'
for name, f in (('check_coordinate_scales', lambda s: prep.check_coordinate_scales(s, SHAPE)),
                ('TuckerTensorTrain.unscale_coordinates', lambda s: x.unscale_coordinates(s)),
                ('fitting.probe_rescale_coordinates', lambda s: fitting.probe_rescale_coordinates(order, ww, y, s)),
                ('fitting.apply_rescale_coordinates', lambda s: fitting.apply_rescale_coordinates(order, ww, ya, s))):
    row('D1 %s packed' % name, lambda f=f: f(packed_s), TypeError, HEAD + UNPACK,
        lambda f=f: f(packing.unpack_vectors(packed_s, SHAPE)), lambda f=f: f(scales))
    row('D1 %s PackedVectors' % name, lambda f=f: f(pv_s), TypeError, HEAD + PV_UNPACK,
        lambda f=f: f(pv_s.unpack()), lambda f=f: f(scales))
    row('D1 %s a dict' % name, lambda f=f: f(dict(enumerate(scales))), TypeError, HEAD + "; for one packed array use "
        "packing.unpack_vectors(packed, mode_sizes); got a dict")
    row('D1 %s a member a list' % name, lambda f=f: f([scales[0], list(scales[1]), scales[2]]), TypeError,
        'scales[1] is one array of shape (N_1,) = (5,); got a list',
        lambda f=f: f([scales[0], np.asarray(list(scales[1])), scales[2]]), lambda f=f: f(scales))
    row('D1 %s one short (unchanged words)' % name, lambda f=f: f(scales[:2]), ValueError, HEAD + '; got length 2')
row('D2 t3_unscale_coordinates packed', lambda: prep.t3_unscale_coordinates(x.data, packed_s), TypeError,
    't3_unscale_coordinates: scales is a tuple or a list of d arrays, one per mode' + UNPACK,
    lambda: prep.t3_unscale_coordinates(x.data, packing.unpack_vectors(packed_s, SHAPE)),
    lambda: prep.t3_unscale_coordinates(x.data, scales))
row('D2 t3_unscale_coordinates PackedVectors', lambda: prep.t3_unscale_coordinates(x.data, pv_s), TypeError,
    't3_unscale_coordinates: scales is a tuple or a list of d arrays, one per mode' + PV_UNPACK,
    lambda: prep.t3_unscale_coordinates(x.data, pv_s.unpack()), lambda: prep.t3_unscale_coordinates(x.data, scales))
row('D2 t3_unscale_coordinates empty', lambda: prep.t3_unscale_coordinates(x.data, []), ValueError,
    't3_unscale_coordinates: scales has no mode (an empty list)')


# --- S2: per-mode arguments paired by index have one count; the frontend reads y's widths against the sample's -------
PAIRED = 'they are paired mode by mode'
for name, f in (('probe_rescale_coordinates', lambda s, v, c: prep.probe_rescale_coordinates(order, s, v, c)),
                ('fitting.probe_rescale_coordinates', lambda s, v, c: fitting.probe_rescale_coordinates(order, s, v, c))):
    short = name.split('.')[-1]
    row('S2 %s y one mode short' % name, lambda f=f: f(ww, y[1:], scales), ValueError,
        '%s: y has 2 arrays (modes) but sample has 3; %s' % (short, PAIRED), lambda f=f: f(ww, y, scales),
        lambda f=f: f(ww, y, scales))
row('S2 probe_rescale_coordinates scales one mode short',
    lambda: prep.probe_rescale_coordinates(order, ww, y, scales[:2]), ValueError,
    'probe_rescale_coordinates: scales has 2 arrays (modes) but sample has 3; %s' % PAIRED)
row('S2 probe_rescale_coordinates the sample one mode short',
    lambda: prep.probe_rescale_coordinates(order, ww[:2], y, scales), ValueError,
    'probe_rescale_coordinates: y has 3 arrays (modes) but sample has 2; %s' % PAIRED)
row('S2 apply_rescale_coordinates scales one mode short',
    lambda: prep.apply_rescale_coordinates(order, ww, ya, scales[:2]), ValueError,
    'apply_rescale_coordinates: scales has 2 arrays (modes) but sample has 3; %s' % PAIRED)
row('S2 t3_unscale_coordinates scales one mode short', lambda: prep.t3_unscale_coordinates(x.data, scales[:2]),
    ValueError, 't3_unscale_coordinates: scales has 2 arrays (modes) but x[0] (the Tucker cores) has 3; %s' % PAIRED)
row('S2 fitting.probe_rescale_coordinates y modes in another order',
    lambda: fitting.probe_rescale_coordinates(order, ww, [y[1], y[0], y[2]], scales), ValueError,
    'probe_rescale_coordinates: y (mode 0) has shape (3, 7, 5), whose last axis is not the mode size of the sample '
    'there, N_0 = 4', lambda: fitting.probe_rescale_coordinates(order, ww, y, scales),
    lambda: prep.probe_rescale_coordinates(order, ww, y, scales))

# --- F3 (added at part R's build, after the design's sign-off: decision 163 (3)): the frontend faces read the form of
# the sample's members before their widths (a number there raised a raw IndexError) ------------------------------------
for name, f, v in (('probe_rescale_coordinates', fitting.probe_rescale_coordinates, y),
                   ('apply_rescale_coordinates', fitting.apply_rescale_coordinates, ya)):
    row('F3 fitting.%s a number in the sample' % name, lambda f=f, v=v: f(order, [ww[0], 3.0, ww[2]], v, scales),
        ValueError, '%s: sample (mode 1) has shape (); an input jet has at least one axis, its mode edge last' % name,
        lambda f=f, v=v: f(order, ww, v, scales),
        lambda name=name, v=v: getattr(prep, name)(order, ww, v, scales))

# --- m4: t3_unscale_coordinates is the ragged layer's -----------------------------------------------------------------
import t3toolbox.backend.ut3_conversions as ut3_conversions
ux_data = ut3_conversions.t3_to_ut3(x.data)
row('M4 t3_unscale_coordinates a uniform x', lambda: prep.t3_unscale_coordinates(ux_data, scales), TypeError,
    "t3_unscale_coordinates is the ragged layer's function: x is a TuckerTensorTrain's .data (tuples of cores); got a "
    'uniform one (supercores); for a uniform tensor call ut3_unscale_coordinates',
    lambda: ut3_conversions.ut3_to_dense(prep.ut3_unscale_coordinates(ux_data, packing.pack_vectors(scales, N=6))),
    lambda: t3.TuckerTensorTrain(*prep.t3_unscale_coordinates(x.data, scales)).to_dense())

# --- S1: the geometry member's return, checked where the optimizers call it --------------------------------------------
import t3toolbox.backend.geometry as bgeo
import t3toolbox.backend.optimizers as bopt
from t3toolbox.backend.fitting import LeastSquaresBatch, LeastSquaresOracle
np.random.seed(0)
_shape = (5, 6, 5)
_ww = [np.random.randn(60, n) for n in _shape]
_batch = LeastSquaresBatch('probe', (), _ww, t3.TuckerTensorTrain.randn(_shape, (3, 4, 3), (1, 3, 3, 1)).probe(_ww))
_x_old = t3.TuckerTensorTrain.randn(_shape, (2, 2, 2), (1, 2, 2, 1))
_x0 = _x_old.resize(_shape, (3, 4, 3), (1, 3, 3, 1))


def _geometry(cut):
    class Member(bgeo.ManifoldGeometryOps):
        def aligned_padded_frame(self, *args, **kwargs):
            return cut(super().aligned_padded_frame(*args, **kwargs))
    Member.__name__ = Member.__qualname__ = 'MyGeometry'
    return Member()


PROTOCOL = ("; the Geometry protocol's member returns a tuple of four elements, (frame, centers, movements, seconds), "
            "seconds None unless timing=True (see t3toolbox.backend.optimizers.Geometry)")   # n1 (review r2): "a tuple"
for label, cut, error, given in (('two elements (2026.5.0)', lambda out: (out[0], out[2]), ValueError, 'a tuple of 2 elements'),
                                 ('three elements (P16)', lambda out: out[:3], ValueError, 'a tuple of 3 elements'),
                                 ('five elements', lambda out: out + (None,), ValueError, 'a tuple of 5 elements'),
                                 ('a list of four', lambda out: list(out), TypeError, 'a list')):
    row('S1 padded_start, a member returning %s' % label,
        lambda cut=cut: bopt.padded_start(_geometry(cut), LeastSquaresOracle(), _batch, _x0.data, _x_old.data),
        error, 'MyGeometry.aligned_padded_frame returned %s%s' % (given, PROTOCOL),
        lambda: bopt.padded_start(_geometry(lambda out: out), LeastSquaresOracle(), _batch, _x0.data, _x_old.data),
        lambda: bopt.padded_start(bgeo.ManifoldGeometryOps(), LeastSquaresOracle(), _batch, _x0.data, _x_old.data))
row('S1 newton_cg(padded_from=), a member returning three',
    lambda: bopt.newton_cg(_geometry(lambda out: out[:3]), LeastSquaresOracle(), _batch, _x0.data,
                           padded_from=_x_old.data, max_newton=1), ValueError,
    'MyGeometry.aligned_padded_frame returned a tuple of 3 elements%s' % PROTOCOL)


def main():
    passed = 0
    for rid, call, error, words, fix, reference in ROWS:
        try:
            call()
            got = 'no error'
        except Exception as e:                                             # noqa: BLE001
            got = (type(e), str(e))
        ok = got == (error, words)
        fixed = None
        if fix is not None:
            try:
                fixed = same(fix(), reference())
            except Exception as e:                                         # noqa: BLE001
                fixed = 'the fix raised %s: %s' % (type(e).__name__, e)
        ok = ok and fixed in (None, True)
        passed += ok
        print('%s  %-75s %s' % ('PASS' if ok else 'FAIL', rid, '' if ok else '\n      expected %s: %s\n      got      %s\n      fix: %s'
                                % (error.__name__, words, got if got == 'no error' else '%s: %s' % (got[0].__name__, got[1]), fixed)))
    print('%d of %d rows pass' % (passed, len(ROWS)))
    sys.exit(0 if passed == len(ROWS) else 1)


main()
