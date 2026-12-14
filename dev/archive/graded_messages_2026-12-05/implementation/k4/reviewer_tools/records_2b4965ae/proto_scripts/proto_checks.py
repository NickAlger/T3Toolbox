import numpy as np, warnings, dataclasses as dc; warnings.simplefilter('ignore')
import jax, jax.numpy as jnp
import t3toolbox as t3t, t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox import PackedVectors as PV, fitting
np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4,5,6),(2,3,2),(1,2,2,1)); ux = ut3.UniformTuckerTensorTrain.from_t3(x)
ww = [np.random.randn(3,n) for n in x.shape]; y = [np.random.randn(3,n) for n in x.shape]
b = fitting.LeastSquaresBatch('probe', (), ww, y, block_weight=np.ones(3)*2).pack()
r = PV.pack(y); rj = dc.replace(r, array=np.where(np.arange(6) < np.array(x.shape)[:, None, None], r.array, 1e3))
m = b.data_metric(rj)
print('data_metric of junk-padded r: padding zero?', not any(np.any(m.array[i, :, n:]) for i, n in enumerate(x.shape)))
print('take keeps sizes:', b.take(np.array([0, 2])).sample.mode_sizes)
for what, fn in (('tree_map -> None', lambda: jax.tree_util.tree_map(lambda a: None, r)),
                 ('tree_map batch -> None', lambda: jax.tree_util.tree_map(lambda a: None, b)),
                 ('vmap over modes, W == d', lambda: jax.vmap(lambda p: ux.probe(p).array, in_axes=0)(r)),
                 ('unflatten object()', lambda: jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(r), [object()]))):
    try: out = fn(); print('%-28s OK %s' % (what, getattr(out, 'shape', type(out).__name__)))
    except Exception as e: print('%-28s RAISE %s: %s' % (what, type(e).__name__, str(e)[:110]))
z = ux.probe(PV.pack(ww)); yp = PV.pack(y)
c = dc.replace(z, array=(z.array - yp.array) / yp.array**2)
g = ux.probe_corewise_transpose(PV.pack(ww), c)
print('custom-loss walk, relative misfit: gradient finite?', all(np.isfinite(a).all() for a in g))
print('repr batch:', repr(b)[:120])
import t3toolbox.backend.fitting as bf
print('repr backend batch:', repr(bf.LeastSquaresBatch('apply', (), ww, np.zeros(3)))[:100])
# ragged point given a packed frontend batch: is there a way back?
print('frontend batch has unpack?', hasattr(b, 'unpack'))
