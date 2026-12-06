# K7 revision 1 (O2, S5): a frame's or a point's store in the other layout's container, through every public reader
# that reaches frame_form, on a tree with proto_lib.py's F14 (and on today's tree for the "today" column); each named
# fix run to its end; a jax array and a tracer as a store read as one array.
# Run: PYTHONPATH=<tree> python -B k7/store_refusals.py
import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_frame_variations_format as ufvf
import t3toolbox.fitting as fitting
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.utv_sampling as utvs
import t3toolbox.backend.ut3_sampling as ut3s
import t3toolbox.backend.t3_conversions as t3c
import t3toolbox.backend.geometry as bgeo
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch

np.random.seed(0)
shape = (4, 5, 3)
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
frame = t3m.MANIFOLD.frame(x)
uf = ufvf.UT3Frame.from_t3frame(frame, N=7, nD=4, nU=4, rL=4, rR=4).data
ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4).data
rng = np.random.default_rng(0)
ww = [rng.standard_normal((6, n)) for n in shape]
y = [rng.standard_normal((6, n)) for n in shape]
pww, py = packing.pack_vectors(ww, N=7), packing.pack_vectors(y, N=7)

MIXED = {   # label -> (the mixed frame or point, its layout, the fix, the reference)
    'F1 uniform frame, U a list of padded slices': ((uf[0], list(uf[1])) + uf[2:], 'u',
                                                    (uf[0], np.stack(list(uf[1]))) + uf[2:], uf),
    'F1 uniform frame, L a list of ragged cores': ((uf[0], uf[1], list(frame.data[2])) + uf[3:], 'u', None, uf),
    'F2 uniform point, G a tuple of padded slices': ((ux[0], tuple(ux[1])) + ux[2:], 'u',
                                                     (ux[0], np.stack(tuple(ux[1]))) + ux[2:], ux),
    'F3 ragged frame, U one array of equal cores': None,        # filled below when the ragged U cores are equal
    'F3 ragged frame, U one padded supercore': ((frame.data[0], uf[1]) + frame.data[2:], 'r', None, frame.data),
    'F4 ragged point, G one supercore': ((x.data[0], ux[1]), 'r', None, x.data),
}
U = frame.data[1]
if len({np.shape(c) for c in U}) == 1:
    MIXED['F3 ragged frame, U one array of equal cores'] = ((frame.data[0], np.stack(U)) + frame.data[2:], 'r',
                                                            (frame.data[0], tuple(np.stack(U))) + frame.data[2:],
                                                            frame.data)
else:
    del MIXED['F3 ragged frame, U one array of equal cores']
    TIGHT = t3m.MANIFOLD.frame(t3.TuckerTensorTrain.randn((4, 4, 4), (2, 2, 2), (1, 2, 2, 1)))
    Ut = TIGHT.data[1]
    if len({np.shape(c) for c in Ut}) == 1:
        MIXED['F3 ragged frame, U one array of equal cores (a tight frame)'] = (
            (TIGHT.data[0], np.stack(Ut)) + TIGHT.data[2:], 'r', (TIGHT.data[0], tuple(np.stack(Ut))) + TIGHT.data[2:],
            TIGHT.data)


def readers(fr, layout):
    sample = pww if layout == 'u' else ww
    out = {
        'sampling_variables (z)': lambda: sv.sampling_variables('probe', fr, sample, ('z',)),
        'frame_shape': lambda: sv.frame_shape(fr),
        'frame_stack_shape': lambda: sv.frame_stack_shape(fr),
        'frame_padded_width': lambda: sv.frame_padded_width(fr),
        'LeastSquaresOracle.query (f)': lambda: LeastSquaresOracle().query(
            fr, LeastSquaresBatch('probe', (), sample, py if layout == 'u' else tuple(y)), ('f',))[0],
        'fitting._frontend_frame': lambda: fitting._frontend_frame(fr),
    }
    if layout == 'u':
        out['a twin (ut3_probe or utv_probe)'] = (lambda: ut3s.ut3_probe(fr, sample)) if len(fr) == 4 else None
        if len(fr) == 6:
            out['a twin (ut3_probe or utv_probe)'] = lambda: utvs.utv_probe(
                fr, (np.zeros((3, 4, 7)), np.zeros((3, 4, 4, 4))), sample)
            out['UniformManifoldGeometryOps.base_point'] = lambda: bgeo.UniformManifoldGeometryOps.from_point(
                ux).base_point(fr)
    return out


def verdict(f):
    try:
        out = f()
    except Exception as e:                                       # noqa: BLE001
        return '%s: %s' % (type(e).__name__, str(e).splitlines()[0][:170])
    return 'RUNS'


def same(a, b):
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(p, q) for p, q in zip(a, b))
    if hasattr(a, 'shape'):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


for label, row in MIXED.items():
    fr, layout, fix, ref = row
    print('==', label)
    for name, f in readers(fr, layout).items():
        print('   %-40s %s' % (name, verdict(f)))
    if fix is not None:
        a = sv.sampling_variables('probe', fix, pww if layout == 'u' else ww, ('z',))
        b = sv.sampling_variables('probe', ref, pww if layout == 'u' else ww, ('z',))
        print('   the fix run to its end (z), bitwise the reference:', same(a, b))

print('== a jax array and a tracer as a store')
try:
    import jax
    import jax.numpy as jnp
    juf = tuple(jnp.asarray(a) for a in uf[:4]) + uf[4:]
    print('   frame_form, jax stores:', sv.frame_form(juf))
    out = jax.jit(lambda D, U_, L, R: sv.sampling_variables('probe', (D, U_, L, R) + uf[4:], jnp.asarray(pww),
                                                            ('z',))[0])(*juf[:4])
    print('   the engine under jit, the four stores traced: runs, shape', tuple(out.shape))
except ImportError:
    print('   jax absent')
