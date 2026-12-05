"""K7 design: a uniform frame whose two TT widths differ (rL padded to 3, rR to 5): the engine on every name that
reads H or the right store, against ragged; then the mutant that swaps where the two widths are read (in a copy of
the engine's reader, patched in-process) must refuse or differ. Run with PYTHONPATH the tree."""
import numpy as np
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.packing as packing
import t3toolbox.backend.ufv_conversions as ufc

np.random.seed(0)
shape = (4, 5, 3)
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
fr = t3m.MANIFOLD.frame(x)
tan = t3m.MANIFOLD.randn(fr)
uf = ufc.t3frame_to_ut3frame(fr.data, rL=3, rR=5)
uv = ufc.t3variations_to_ut3variations(tan.variations.data, rL=3, rR=5)
print('padded widths: L', uf[2].shape, 'R', uf[3].shape, 'H', uv[1].shape)
ww = [np.random.randn(6, n) for n in shape]
y = [np.random.randn(6, n) for n in shape]
names = ('z', 'Jp', 'g', 'JtJp')
got = sv.sampling_variables('probe', uf, packing.pack_vectors(ww), names, y=packing.pack_vectors(y), variations=uv[:2])
ref = sv.sampling_variables('probe', fr.data, ww, names, y=y, variations=tan.variations.data)
ok = all(np.allclose(got[0][i, :, :n], ref[0][i]) for i, n in enumerate(shape))
ok &= all(np.allclose(got[1][i, :, :n], ref[1][i]) for i, n in enumerate(shape))
print('values equal to ragged (z, Jp):', ok)
src = open(sv.__file__).read()
old = "        sizes = dict(rL=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),\n                     rR=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),"
new = "        sizes = dict(rL=(np.shape(R)[-3],) * d + (np.shape(R)[-1],),\n                     rR=(np.shape(L)[-3],) * d + (np.shape(L)[-1],),"
assert src.count(old) == 1
ns = {}
exec(compile(src.replace(old, new), sv.__file__, 'exec'), sv.__dict__)
try:
    sv.sampling_variables('probe', uf, packing.pack_vectors(ww), names, y=packing.pack_vectors(y), variations=uv[:2])
    print('mutant: ran')
except Exception as e:
    print('mutant: %s: %s' % (type(e).__name__, str(e)[:160]))
