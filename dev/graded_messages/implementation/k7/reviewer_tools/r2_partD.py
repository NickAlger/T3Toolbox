"""K7 design review round 2 (reviewer 2): part D checks, on a tree.   PYTHONPATH=<tree> python -B r2_partD.py
(1) F6's placement: a list member of a ragged probe sample, the oracle asked for the engine's 'f' and for its own sums
    only ('y_block_sumsq'): refused alike?  (2) F6 under jit: a ragged jax sample traced runs.
(3) G-1: a tangent at a frame of other rank masks, BUILT under unsafe(), then given to gn_hessian in safe mode, in
    unsafe mode, and under jax.jit (the model and the tangent pytrees): which refuses, by what words.
(4) G-1: the model's own gradient tangent (p.frame is frame) under unsafe: the masking cost on the hot path (timing).
(5) frame_form with a traced store under jit."""
import dataclasses, time, traceback
import numpy as np
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as um
import t3toolbox.uniform_frame_variations_format as ufvf
import t3toolbox.fitting as fitting
import t3toolbox.safety as safety
import t3toolbox.manifold as t3m
import t3toolbox.backend.sampling_variables as sv
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch


def v(f):
    try:
        out = f()
        return 'RUNS'
    except Exception as e:
        return '%s: %s' % (type(e).__name__, str(e)[:150])


np.random.seed(0)
shape = (4, 5, 3)
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
W = (6,)
ww = [np.random.randn(*W, n) for n in shape]
y = [np.random.randn(*W, n) for n in shape]
s = list(ww); s[1] = ww[1].tolist()
print('(1) oracle, list member: f            ', v(lambda: LeastSquaresOracle().query(x.data, LeastSquaresBatch('probe', (), tuple(s), tuple(y)), ('f',))))
print('(1) oracle, list member: y_block_sumsq', v(lambda: LeastSquaresOracle().query(x.data, LeastSquaresBatch('probe', (), tuple(s), tuple(y)), ('y_block_sumsq',))))
import jax, jax.numpy as jnp
frame = t3m.MANIFOLD.frame(x)
print('(2) ragged engine under jit, jax sample:', v(lambda: jax.jit(lambda w: sv.sampling_variables('probe', frame.data, w, ('z',))[0])(tuple(jnp.asarray(a) for a in ww))))

ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
batch = fitting.LeastSquaresBatch('probe', (), ut3.PackedVectors.pack(ww, N=7), ut3.PackedVectors.pack(y, N=7))
model = fitting.local_model(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), batch, ux)
F = model.frame
D = F.down_tucker_supercore
shrunk = [np.array(m, copy=True) for m in F.masks.data]
k = int(shrunk[0][1].sum()) - 1
shrunk[0][1, k] = False
mask_frame = dataclasses.replace(F, masks=ufvf.UT3FrameMasks(*shrunk),
                                 down_tucker_supercore=np.where(np.arange(D.shape[1])[None, :, None] == k,
                                                                np.where(np.arange(3)[:, None, None] == 1, 0.0, D), D))
with safety.unsafe():
    p = um.UT3Tangent(mask_frame, um.UNIFORM_MANIFOLD.randn(mask_frame).variations)
print('(3) other masks, safe  :', v(lambda: model.gn_hessian(p)))
with safety.unsafe():
    print('(3) other masks, unsafe:', v(lambda: model.gn_hessian(p)))
print('(3) other masks, jit   :', v(lambda: jax.jit(lambda m, q: m.gn_hessian(q))(model, p)))
g = model.gradient
with safety.unsafe():
    model.gn_hessian(g)
    t0 = time.perf_counter()
    for _ in range(200):
        model.gn_hessian(g)
    print('(4) gn_hessian at its own frame, unsafe: %.3f ms per call' % ((time.perf_counter() - t0) / 0.2))
print('(5) frame_form, jit, traced stores:', v(lambda: jax.jit(lambda *a: sv.frame_stack_shape(a + tuple(F.data[4:])) and a[0])(*F.data[:4])))
