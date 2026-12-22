import numpy as np, warnings; warnings.simplefilter('ignore')
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3, t3toolbox.uniform_manifold as ut3m
import t3toolbox.manifold as t3m
import t3toolbox.backend.sampling_variables as sv, t3toolbox.backend.packing as packing, t3toolbox.backend.data_preparation as dp
np.random.seed(0); rng = np.random.default_rng(0)
shape, N = (4, 5, 6), 7
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=N)
fr = ut3m.UNIFORM_MANIFOLD.frame(ux).data
rt = t3m.MANIFOLD.randn(t3m.MANIFOLD.frame(x))
ww = [rng.standard_normal((3, n)) for n in shape]
pv = ut3.PackedVectors.pack(ww, N=N); wp = pv.array
def row(label, f):
    try: f(); print(label, 'ACCEPTED')
    except Exception as e: print(label, type(e).__name__, str(e)[:230])
row('E1 PV', lambda: sv.sampling_variables('probe', fr, pv, ('z',)))
row('E2 PV', lambda: sv.sampling_variables('entries', fr, ut3.PackedVectors(np.zeros((3, 2), int), shape), ('z',)))
row('E3 PV', lambda: sv.sampling_variables('probe', fr, wp, ('r',), y=pv))
row('E4 PV', lambda: sv.sampling_variables('probe', fr, wp, ('f',), y=wp, full_weight=pv))
row('E5 PV', lambda: sv.sampling_variables('probe', fr, wp, ('JtJp',), held=sv.HeldVariables(Jp=pv)))
row('E8 ragged', lambda: sv.sampling_variables('probe', fr, wp, ('Jp',), variations=tuple(rt.variations.data[:2])))
row('E9 ragged', lambda: sv.sampling_variables('probe', fr, wp, ('Jp',), core_directions=tuple(x.data)))
row('E10 ragged', lambda: sv.sampling_variables('probe', fr, wp, ('z',), Vc=[np.ones((2, n)) for n in shape]))
row('S2 PV', lambda: dp.ut3_unscale_coordinates(ux.data, ut3.PackedVectors.pack([np.ones(n) for n in shape], N=N)))
B, G, sh, m = ux.data
real = np.zeros(G.shape, bool)
for i, c in enumerate(x.data[1]): real[(i,) + tuple(slice(0, k) for k in c.shape)] = True
for v in (np.inf, np.nan):
    out = dp.ut3_unscale_coordinates((B, np.where(real, G, v), sh, m), packing.pack_vectors([np.ones(n) for n in shape], N))
    print('F3', v, 'TT finite', bool(np.isfinite(out[1]).all()), 'padding zero', not out[1][~real].any(), 'real equal', np.array_equal(out[1][real], G[real]))
