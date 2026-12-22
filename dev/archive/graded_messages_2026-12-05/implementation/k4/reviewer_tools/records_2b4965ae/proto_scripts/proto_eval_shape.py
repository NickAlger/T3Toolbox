import numpy as np, warnings; warnings.simplefilter('ignore')
import jax
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox import PackedVectors as PV
np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4,5,6),(2,3,2),(1,2,2,1)); ux = ut3.UniformTuckerTensorTrain.from_t3(x)
p = PV.pack([np.random.randn(3,n) for n in x.shape])
for what, fn in (('eval_shape of ux.probe', lambda: jax.eval_shape(lambda u, q: u.probe(q), ux, p)),
                 ('eval_shape of a UT3 method (precedent)', lambda: jax.eval_shape(lambda u: u.norm(), ux)),
                 ('lower with ShapeDtypeStruct leaves', lambda: jax.jit(lambda q: q.array.sum()).lower(jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), p)))):
    try: out = fn(); print('%-40s OK %s' % (what, type(out).__name__))
    except Exception as e: print('%-40s RAISE %s: %s' % (what, type(e).__name__, str(e)[:100]))
