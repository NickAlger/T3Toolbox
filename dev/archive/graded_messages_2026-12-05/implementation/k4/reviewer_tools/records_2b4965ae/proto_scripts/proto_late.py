import numpy as np, warnings, traceback; warnings.simplefilter('ignore')
import t3toolbox as t3t, t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox import PackedVectors as PV, fitting
import t3toolbox.backend.uniform_fitting as uf
np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4,5,6),(2,3,2),(1,2,2,1)); ux = ut3.UniformTuckerTensorTrain.from_t3(x)
ww = [np.random.randn(10,n) for n in x.shape]; ybad = [np.random.randn(9,n) for n in x.shape]   # y of W = (9,) against W = (10,)
calls = []
orig = uf.uniform_minimal
uf.uniform_minimal = lambda *a, **k: (calls.append('setup work'), orig(*a, **k))[1]
b = fitting.LeastSquaresBatch('probe', (), PV.pack(ww), PV.pack(ybad))
try:
    t3t.newton_cg(t3t.UNIFORM_MANIFOLD, t3t.LeastSquaresOracle(), b, ux, max_newton=1)
except Exception as e:
    print('raised', type(e).__name__, str(e)[:120]); print('after the setup work?', bool(calls))
try:
    b.check(ux.shape); print('b.check accepted')
except Exception as e:
    print('b.check:', type(e).__name__, str(e)[:120])
