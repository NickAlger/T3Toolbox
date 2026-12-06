"""K7 design: what today's tree does on the carried items (run with PYTHONPATH the tree). Record: carried_today_<commit>.txt"""
import numpy as np, traceback
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.packing as packing
import t3toolbox.backend.ufv_conversions as ufc
import t3toolbox.backend.ut3_conversions as u3c
import t3toolbox.frame_variations_format as fvf

def show(label, f):
    try:
        out = f()
        print('%-60s ->' % label, out)
    except Exception as e:
        print('%-60s -> %s: %s' % (label, type(e).__name__, str(e)[:300]))

np.random.seed(0)
shape = (4, 5, 3)
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x)
fr = t3m.MANIFOLD.frame(x) if hasattr(t3m.MANIFOLD, 'frame') else None
print('== 1. a store given as a sequence')
uf = ufc.t3frame_to_ut3frame(fr.data)
D, U, L, R = uf[:4]
ww = [np.random.randn(2, n) for n in shape]
pww = packing.pack_vectors(ww)
show('uniform frame, U as list of padded slices', lambda: np.array_equal(sv.sampling_variables('probe', (D, list(U), L, R) + uf[4:], pww, ('z',))[0], sv.sampling_variables('probe', uf, pww, ('z',))[0]))
show('uniform frame, L as list of ragged cores', lambda: sv.sampling_variables('probe', (D, U, list(fr.data[2]), R) + uf[4:], pww, ('z',)))
show('uniform point, G as list of padded slices', lambda: np.array_equal(sv.sampling_variables('probe', (ux.data[0], list(ux.data[1])) + ux.data[2:], pww, ('z',))[0], sv.sampling_variables('probe', ux.data, pww, ('z',))[0]))
show('uniform point, G as tuple of ragged cores', lambda: sv.sampling_variables('probe', (ux.data[0], tuple(x.data[1])) + ux.data[2:], pww, ('z',)))
show('ragged frame, U as one array (padded)', lambda: sv.sampling_variables('probe', (fr.data[0], U, fr.data[2], fr.data[3]), ww, ('z',)))
show('ragged point, G as a supercore', lambda: sv.sampling_variables('probe', (x.data[0], ux.data[1]), ww, ('z',)))
show('frame_form of uniform frame with list U', lambda: sv.frame_form((D, list(U), L, R) + uf[4:]))
print('== 2. entries at W = (0,)')
idx0 = tuple(np.zeros((0,), int) for _ in shape)
show('ragged engine z, f, g at W=(0,)', lambda: [np.shape(v) if not isinstance(v, tuple) else 'tuple' for v in sv.sampling_variables('entries', x.data, idx0, ('z', 'f'), y=np.zeros((0,)))])
show('uniform engine z, f at W=(0,)', lambda: [np.shape(v) for v in sv.sampling_variables('entries', ux.data, packing.pack_index(idx0), ('z', 'f'), y=np.zeros((0,)))])
show('uniform engine g at W=(0,): blocks zero', lambda: [float(np.abs(b).max(initial=0)) for b in sv.sampling_variables('entries', ux.data, packing.pack_index(idx0), ('g',), y=np.zeros((0,)))[0]])
show('frontend x.entries(W=0)', lambda: np.shape(x.entries(idx0)))
show('frontend ux.entries(W=0)', lambda: np.shape(ux.entries(packing.pack_index(idx0))))
show('pack_index / unpack_index W=0', lambda: [np.shape(a) for a in packing.unpack_index(packing.pack_index(idx0))])
show('check_index W=0', lambda: packing.check_index(idx0, shape))
show('probe ragged W=(0,)', lambda: [np.shape(v) for v in sv.sampling_variables('probe', x.data, [np.zeros((0, n)) for n in shape], ('z',))[0]])
show('probe uniform W=(0,)', lambda: np.shape(sv.sampling_variables('probe', ux.data, packing.pack_vectors([np.zeros((0, n)) for n in shape]), ('z',))[0]))
print('== 5. the dtype of the uniform one-hot w')
x32 = ut3.UniformTuckerTensorTrain.from_t3(x).to_numpy() if False else None
d32 = (ux.data[0].astype(np.float32), ux.data[1].astype(np.float32)) + ux.data[2:]
idx = tuple(np.array([0, 1]) for _ in shape)
show('uniform entries w dtype, float32 point', lambda: sv.sampling_variables('entries', d32, packing.pack_index(idx), ('w',))[0].dtype)
show('ragged entries w dtype, float32 point', lambda: [w.dtype for w in sv.sampling_variables('entries', tuple(tuple(c.astype(np.float32) for c in s) for s in x.data), idx, ('w',))[0]])
show('uniform entries w dtype, float64 point', lambda: sv.sampling_variables('entries', ux.data, packing.pack_index(idx), ('w',))[0].dtype)
show('uniform entries w dtype, float32 point, float64 y wanted f too', lambda: [np.asarray(v).dtype for v in sv.sampling_variables('entries', d32, packing.pack_index(idx), ('w', 'f'), y=np.zeros(2))])
print('== 6. 0/1 float masks')
fm = (ux.data[3][0].astype(float), ux.data[3][1].astype(float))
show('uniform probe with float 0/1 masks == bool masks', lambda: np.array_equal(sv.sampling_variables('probe', ux.data[:3] + (fm,), pww, ('z',))[0], sv.sampling_variables('probe', ux.data, pww, ('z',))[0]))
show('UniformTuckerTensorTrain with float masks', lambda: type(ut3.UniformTuckerTensorTrain(ux.data[0], ux.data[1], shape, ut3.UT3Masks(*fm))))
print('== 7. E7 words, a probe f held as a PackedVectors')
pv = ut3.PackedVectors.pack([np.zeros(n) for n in shape])
show('probe held f as PackedVectors', lambda: sv.sampling_variables('probe', ux.data, pww, ('f',), y=packing.pack_vectors([np.zeros((2, n)) for n in shape]), held=sv.HeldVariables(f=pv)))
print('== 7. E8/E9: the named fixes on a point padded wider than its default ranks')
uxw = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
direction = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
show('E9: ragged core_directions on the wide point', lambda: sv.sampling_variables('probe', uxw.data, packing.pack_vectors(ww, N=7), ('Jp',), core_directions=tuple(tuple(c) for c in direction.data)))
show('E9 fix as named (t3_to_ut3 default widths)', lambda: sv.sampling_variables('probe', uxw.data, packing.pack_vectors(ww, N=7), ('Jp',), core_directions=u3c.t3_to_ut3(direction.data)[:2]))
def e9_full():
    cd = u3c.t3_to_ut3(direction.data, N=7, n=4, r=4)[:2]
    (Jp,) = sv.sampling_variables('probe', uxw.data, packing.pack_vectors(ww, N=7), ('Jp',), core_directions=cd)
    (ref,) = sv.sampling_variables('probe', x.data, ww, ('Jp',), core_directions=direction.data)
    return all(np.allclose(Jp[i, ..., :n], ref[i]) for i, n in enumerate(shape))
show('E9 fix with the widths, equal to ragged', e9_full)
def e9_squash():
    big = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (2, 2, 2, 3))     # boundary ranks > 1
    cd = u3c.t3_to_ut3(big.data, N=7, n=4, r=4)[:2]
    return [np.shape(a) for a in cd]
show('t3_to_ut3 of a direction with boundary ranks > 1 (squash_tails)', e9_squash)
