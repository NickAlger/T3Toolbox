import numpy as np, warnings; warnings.simplefilter('ignore')
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3, t3toolbox.uniform_manifold as ut3m
import t3toolbox.backend.sampling_variables as sv, t3toolbox.backend.packing as packing
np.random.seed(0); rng = np.random.default_rng(0)
shape, N = (4, 5, 6), 7
ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)), N=N)
fr = ut3m.UNIFORM_MANIFOLD.frame(ux).data
fr32 = tuple(np.asarray(a, np.float32) for a in fr[:4]) + fr[4:]
ww = packing.pack_vectors([rng.standard_normal((3, n)).astype(np.float32) for n in shape], N)
y = packing.pack_vectors([rng.standard_normal((3, n)) for n in shape], N)
fw = packing.pack_vectors([rng.standard_normal((1, n)) for n in shape], N)
real = (np.arange(N) < np.asarray(shape)[:, None])[:, None, :]
out = {}
for v in (0.0, 1e200):
    out[v] = sv.sampling_variables('probe', fr32, ww, ('f', 'g'), y=np.where(real, y, v), full_weight=np.where(real, fw, v))
f0, f1 = out[0.0][0], out[1e200][0]
print('f dtype', f1.dtype, 'finite', bool(np.isfinite(f1)), 'equal to the clean', bool(f0 == f1))
