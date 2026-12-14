"""K7 part ABC reviewer: the registry's junk landing, checked independently of its own test.
Real regions re-derived as PREFIX BOXES of the ragged cores' shapes (not the converter of ones), then for both junk
Envs: every padded slot of every input holds junk of the right kind, every real slot is bitwise the clean Env's, the
frontend objects hold the very arrays junked, and nothing is changed by running every row (crc before/after).
   PYTHONPATH=TREE python -B c_landing.py TREE"""
import sys, zlib, warnings, numpy as np
sys.path.insert(0, sys.argv[1] + '/tests')
import test_junk_coverage as J
import t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m
bad = []
def box(shape_padded, ragged_shapes, lead):
    m = np.zeros(shape_padded, bool)
    for k, s in enumerate(ragged_shapes):
        m[(k,) + tuple(slice(0, n) for n in s)] = True
    return m
def ragged():
    st = np.random.get_state(); np.random.seed(0)
    x = t3.TuckerTensorTrain.randn((4, 5, 3), (2, 3, 2), (1, 2, 2, 1))
    dr = t3.TuckerTensorTrain.randn((4, 5, 3), (2, 3, 2), (1, 2, 2, 1))
    fr = t3m.MANIFOLD.frame(x); tg = t3m.MANIFOLD.randn(fr); np.random.set_state(st)
    return x, dr, fr, tg
x, dr, fr, tg = ragged()
c = J.env(None, None)
mine = {}
for k, s in enumerate('BG'):
    mine['point.' + s] = box(c.u[k].shape, [a.shape for a in x.data[k]], 1)
    mine['direction.' + s] = box(c.cd[k].shape, [a.shape for a in dr.data[k]], 1)
for k, s in enumerate('DULR'):
    mine['frame.' + s] = box(c.uf[k].shape, [a.shape for a in fr.data[k]], 1)
for k, s in enumerate('VH'):
    mine['variations.' + s] = box(c.uv[k].shape, [a.shape for a in tg.variations.data[k]], 1)
for name, arr in (('sample', c.ww), ('c', c.c_probe), ('scales', c.scales), ('y', c.y_probe), ('full_weight', c.fw)):
    m = np.zeros(arr.shape, bool)
    for k, n in enumerate((4, 5, 3)):
        m[k, ..., :n] = True
    mine[name] = m
# the registry's own regions agree with the boxes
for name, (a, real) in {n: (a, r) for n, a, r, _ in J.env('hostile', 'hostile').landed}.items():
    if not np.array_equal(np.broadcast_to(real, a.shape), mine[name]):
        bad.append(('region differs from the prefix box', name))
clean_arrays = {'point.B': c.u[0], 'point.G': c.u[1], 'direction.B': c.cd[0], 'direction.G': c.cd[1],
                'frame.D': c.uf[0], 'frame.U': c.uf[1], 'frame.L': c.uf[2], 'frame.R': c.uf[3],
                'variations.V': c.uv[0], 'variations.H': c.uv[1], 'sample': c.ww, 'c': c.c_probe,
                'scales': c.scales, 'y': c.y_probe, 'full_weight': c.fw}
for name, a in clean_arrays.items():
    if np.any(a[~mine[name]] != 0): bad.append(('clean padding not zero', name))
def arrays_of(e):
    return {'point.B': e.u[0], 'point.G': e.u[1], 'direction.B': e.cd[0], 'direction.G': e.cd[1],
            'frame.D': e.uf[0], 'frame.U': e.uf[1], 'frame.L': e.uf[2], 'frame.R': e.uf[3],
            'variations.V': e.uv[0], 'variations.H': e.uv[1], 'sample': e.ww, 'c': e.c_probe,
            'scales': e.scales, 'y': e.y_probe, 'full_weight': e.fw}
def held_by_frontend(e):   # the arrays the frontend objects carry must be the junked ones
    pairs = [(e.ux.data[0], e.u[0]), (e.ux.data[1], e.u[1]), (e.pww.array, e.ww), (e.pc.array, e.c_probe),
             (e.pscales.array, e.scales), (e.py.array, e.y_probe), (e.fbatch.y.array, e.y_probe),
             (e.fbatch.sample.array, e.ww), (e.batch.sample, e.ww), (e.batch.y, e.y_probe)]
    pairs += [(e.ufr.data[k], e.uf[k]) for k in range(4)] + [(e.ut.variations.data[k], e.uv[k]) for k in range(2)]
    pairs += [(e.ut.frame.data[k], e.uf[k]) for k in range(4)]
    return all(np.array_equal(p, q, equal_nan=True) for p, q in pairs)
for cores in ('hostile', 'finite'):
    e = J.env('hostile', cores)
    if not held_by_frontend(e): bad.append(('frontend objects do not hold the junked arrays', cores))
    for name, a in arrays_of(e).items():
        pad, real = a[~mine[name]], a[mine[name]]
        kind = cores if name.split('.')[0] in ('point', 'direction', 'frame', 'variations') else 'hostile'
        if pad.size == 0: bad.append(('no padding', cores, name)); continue
        if not np.all(pad != 0): bad.append(('a padded slot without junk', cores, name))
        if kind == 'hostile' and not (np.isnan(pad).any() and np.isposinf(pad).any() and np.isneginf(pad).any()):
            bad.append(('hostile kind not all present', cores, name))
        if kind == 'hostile' and np.isfinite(pad).any(): bad.append(('a finite slot in hostile junk', cores, name))
        if kind == 'finite' and not np.all(np.isfinite(pad)): bad.append(('non-finite in finite junk', cores, name))
        if not np.array_equal(real, clean_arrays[name][mine[name]]): bad.append(('real slots differ', cores, name))
    print(cores, 'padded slots per input:', {n: int((~mine[n]).sum()) for n in mine})
# rows do not mutate their inputs
def crcs():
    return {(d, cr, n): zlib.crc32(np.ascontiguousarray(a).tobytes()) for (d, cr) in ((None, None), ('hostile', 'hostile'), ('hostile', 'finite'))
            for n, a in arrays_of(J.env(d, cr)).items()}
before = crcs()
import unittest
t = unittest.TestCase()
for table in (J.CASES, J.FRONTEND):
    for name, rows in table.items():
        for row in rows:
            J.run_case(t, name, row)
after = crcs()
bad += [('an input changed by running the rows', k) for k in before if before[k] != after[k]]
print('PROBLEMS:', bad if bad else 'none')
