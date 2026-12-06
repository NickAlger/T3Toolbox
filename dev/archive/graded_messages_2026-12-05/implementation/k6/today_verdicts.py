"""What each function K6 touches accepts and returns on a tree: the table of verdicts and words.

Usage: PYTHONPATH=<tree> python -B today_verdicts.py > record.txt   (no argument: the tree on PYTHONPATH)

Each row calls one function with one kind of input and prints OK (the container and shapes returned) or the
exception's type and its whole message. Inputs: ragged (a tuple, a list), packed (one numpy array, a
PackedVectors), a single array where one per mode is due, a number, a wrong count, a size-1 jet axis (a broadcast
trap), a tuple where one array is due (apply), and for the scales checker each container. Nothing is compared:
the record is read by a person, and diffed between trees.
"""
import numpy as np

import t3toolbox.backend.jets as jets
import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.packing as packing
import t3toolbox.fitting as fitting
import t3toolbox.uniform_tucker_tensor_train as ut3

SHAPE = (4, 5, 6)
D = len(SHAPE)
rng = np.random.default_rng(0)


def describe(out):
    if isinstance(out, tuple):
        return 'tuple(%s)' % ', '.join(describe(o) for o in out)
    if isinstance(out, list):
        return 'list(%s)' % ', '.join(describe(o) for o in out)
    if hasattr(out, 'shape'):
        return '%s%s' % (type(out).__name__, tuple(out.shape))
    return type(out).__name__


def row(label, f):
    try:
        out = f()
        print('%-70s OK  %s' % (label, describe(out)))
    except Exception as e:                                    # noqa: BLE001 (the record is the point)
        print('%-70s %s: %s' % (label, type(e).__name__, e))


def probe_y(order, W=(7,)):
    F = tuple(n + 1 for n in order)
    return [rng.standard_normal(F + W + (N,)) for N in SHAPE]


def apply_y(order, W=(7,)):
    return rng.standard_normal(tuple(n + 1 for n in order) + W)


order = (2,)
y_list = probe_y(order)
y_tuple = tuple(y_list)
y_packed = packing.pack_vectors(y_list)
y_pv = ut3.PackedVectors.pack(y_list)
ww_list = [rng.standard_normal((3, 7, N)) for N in SHAPE]           # input jets F_in = (3,)
ww_packed = packing.pack_vectors(ww_list, len_P=1)
ww_pv = ut3.PackedVectors.pack(ww_list, order=order)
ya = apply_y(order)
scales = [10.0 ** rng.uniform(-1, 1, size=N) for N in SHAPE]

PROBE_INPUTS = [('list', y_list), ('tuple', y_tuple), ('packed array', y_packed), ('PackedVectors', y_pv),
                ('one mode short', y_list[:2]), ('a number', 3.0),
                ('size-1 jet axis (mode 1)', [y_list[0], y_list[1][:1], y_list[2]]),
                ('modes of other F', [y_list[0], y_list[1][:2], y_list[2]])]
APPLY_INPUTS = [('array', ya), ('a tuple of arrays', tuple(ya)), ('a list (probe y)', y_list), ('a number', 3.0),
                ('size-1 jet axis', ya[:1]), ('jet axis of other size', ya[:2])]

print('# today_verdicts: the functions K6 touches, on the tree on PYTHONPATH')
for name in ('derivatives_to_taylor', 'taylor_to_derivatives'):
    if not hasattr(jets, name):
        continue
    f = getattr(jets, name)
    print('\n## jets.%s' % name)
    for label, y in PROBE_INPUTS:
        row("%s('probe', %s, %s)" % (name, order, label), lambda: f('probe', order, y))
    for label, y in APPLY_INPUTS:
        row("%s('apply', %s, %s)" % (name, order, label), lambda: f('apply', order, y))
    row("%s('entries', (), W-array)" % name, lambda: f('entries', (), np.ones(7)))
    row("%s('entries', (1,), ...)" % name, lambda: f('entries', (1,), np.ones((2, 7))))
    row("%s('probe', 2, ...) (an int order)" % name, lambda: f('probe', 2, y_list))

if hasattr(prep, 'data_block_norms'):
    print('\n## data_preparation.data_block_norms')
    for label, y in PROBE_INPUTS:
        row("data_block_norms('probe', %s, %s)" % (order, label), lambda: prep.data_block_norms('probe', order, y))
    for label, y in APPLY_INPUTS:
        row("data_block_norms('apply', %s, %s)" % (order, label), lambda: prep.data_block_norms('apply', order, y))
    row("data_block_norms('entries', (), W-array)", lambda: prep.data_block_norms('entries', (), np.ones(7)))
    row("data_block_norms('entries', (), a tuple)", lambda: prep.data_block_norms('entries', (), (np.ones(7),)))
    row("data_block_norms('probe', (), packed, junk in padding)",
        lambda: prep.data_block_norms('probe', (), packing.pack_vectors([y[0] for y in y_list]) + 0 * 1))

if hasattr(prep, 'rescale_direction'):
    print('\n## data_preparation.rescale_direction (length 2.0)')
    for slabel, ww in (('ww list', ww_list), ('ww packed', ww_packed), ('ww PackedVectors', ww_pv)):
        for label, y in PROBE_INPUTS[:4]:
            row("rescale_direction('probe', %s, %s, y %s)" % (order, slabel, label),
                lambda: prep.rescale_direction('probe', order, ww, y, 2.0))
    row("rescale_direction('probe', ww list, y one mode short)",
        lambda: prep.rescale_direction('probe', order, ww_list, y_list[:2], 2.0))
    row("rescale_direction('probe', ww one mode short, y list)",
        lambda: prep.rescale_direction('probe', order, ww_list[:2], y_list, 2.0))
    for label, y in APPLY_INPUTS:
        row("rescale_direction('apply', %s, ww list, y %s)" % (order, label),
            lambda: prep.rescale_direction('apply', order, ww_list, y, 2.0))
    row("rescale_direction('apply', ww packed, y array)",
        lambda: prep.rescale_direction('apply', order, ww_packed, ya, 2.0))

if hasattr(prep, 'rescale_coordinates'):
    print('\n## data_preparation.rescale_coordinates (backend)')
    for slabel, ww in (('ww list', ww_list), ('ww packed', ww_packed), ('ww PackedVectors', ww_pv)):
        for label, y in PROBE_INPUTS[:4]:
            row("rescale_coordinates('probe', %s, %s, y %s)" % (order, slabel, label),
                lambda: prep.rescale_coordinates('probe', order, ww, y, scales))
    row("rescale_coordinates('probe', ww list, y one mode short)",
        lambda: prep.rescale_coordinates('probe', order, ww_list, y_list[:2], scales))
    row("rescale_coordinates('probe', ww list, y list, scales packed)",
        lambda: prep.rescale_coordinates('probe', order, ww_list, y_list, packing.pack_vectors(scales)))
    for label, y in APPLY_INPUTS:
        row("rescale_coordinates('apply', %s, ww list, y %s)" % (order, label),
            lambda: prep.rescale_coordinates('apply', order, ww_list, y, scales))
    print('\n## fitting.rescale_coordinates (frontend)')
    for slabel, ww in (('ww list', ww_list), ('ww packed', ww_packed), ('ww PackedVectors', ww_pv)):
        for label, y in PROBE_INPUTS[:4]:
            row("fitting.rescale_coordinates('probe', %s, %s, y %s)" % (order, slabel, label),
                lambda: fitting.rescale_coordinates('probe', order, ww, y, scales))
    row("fitting.rescale_coordinates('probe', ww list, y list, scales PackedVectors)",
        lambda: fitting.rescale_coordinates('probe', order, ww_list, y_list, ut3.PackedVectors.pack(scales)))
    row("fitting.rescale_coordinates('apply', ww list, y tuple)",
        lambda: fitting.rescale_coordinates('apply', order, ww_list, tuple(ya), scales))

print('\n## data_preparation.check_coordinate_scales')
for label, s in (('list', scales), ('tuple', tuple(scales)), ('packed array (d, N)', packing.pack_vectors(scales)),
                 ('PackedVectors', ut3.PackedVectors.pack(scales)), ('a dict', {0: scales[0]}),
                 ('a number', 2.0), ('a generator', (s for s in scales)), ('one short', scales[:2]),
                 ('a length of 1', [scales[0], np.ones(1), scales[2]])):
    row('check_coordinate_scales(%s, SHAPE)' % label, lambda: prep.check_coordinate_scales(s, SHAPE))
import t3toolbox.tucker_tensor_train as t3
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
for label, s in (('a PackedVectors', ut3.PackedVectors.pack(scales)), ('a packed array', packing.pack_vectors(scales))):
    row('TuckerTensorTrain.unscale_coordinates(%s)' % label, lambda: x.unscale_coordinates(s))
    row('t3_unscale_coordinates(x, %s)' % label, lambda: prep.t3_unscale_coordinates(x.data, s))

print('\n## jets: the probe helpers of K1 given a PackedVectors or an array (the carried refusal words)')
row('prepare_probe_derivative_data(order, PackedVectors)', lambda: jets.prepare_probe_derivative_data(order, y_pv))
row('prepare_probe_derivative_data(order, packed array)', lambda: jets.prepare_probe_derivative_data(order, y_packed))
row('prepare_probe_derivative_data(order, list, validation=PackedVectors)',
    lambda: jets.prepare_probe_derivative_data(order, y_list, validation=y_pv))
row('prepare_apply_derivative_data(order, PackedVectors)', lambda: jets.prepare_apply_derivative_data(order, y_pv))
row('probe_data_metric(order, PackedVectors, None, None, None)',
    lambda: jets.probe_data_metric(order, y_pv, None, None, None))
row('probe_data_metric(order, list, None, PackedVectors, None)',
    lambda: jets.probe_data_metric(order, y_list, None, y_pv, None))
row('probe_jet_to_dual_jet(order, PackedVectors, None, None)',
    lambda: jets.probe_jet_to_dual_jet(order, y_pv, None, None))
row('probe_jet_to_dual_jet(order, packed array, None, None)',
    lambda: jets.probe_jet_to_dual_jet(order, y_packed, None, None))
row('probe_dual_jet_to_jet(order, PackedVectors, None, None)',
    lambda: jets.probe_dual_jet_to_jet(order, y_pv, None, None))
row('apply_data_metric(order, PackedVectors, None, None, None)',
    lambda: jets.apply_data_metric(order, y_pv, None, None, None))
row('apply_jet_to_dual_jet(order, PackedVectors, None, None)',
    lambda: jets.apply_jet_to_dual_jet(order, y_pv, None, None))
row('entries_data_metric(PackedVectors, None, None, None)',
    lambda: jets.entries_data_metric(y_pv, None, None, None))
row('affine_jet(PackedVectors, PackedVectors)', lambda: jets.affine_jet(y_pv, y_pv))
row('index_to_one_hot(PackedVectors, SHAPE)', lambda: jets.index_to_one_hot(y_pv, SHAPE))
