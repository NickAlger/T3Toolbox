"""The maintainer's fit: jetted probes, ranks from ones, continuation_ranks, augmented_start (aligned with the projected gradient),
trust-region Newton-CG, Gauss-Newton then exact ('switch'). argv: today|new  ragged|uniform|shared"""
import sys, time, numpy as np
new, layer = sys.argv[1] == 'new', sys.argv[2]
if new:
    import patch_defaults; c, k = patch_defaults.apply()
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3, t3toolbox.manifold as t3m
from t3toolbox.fitting import affine_jet, ProbeBatch, augmented_start
from t3toolbox.optimizers import newton_cg
rng = np.random.default_rng(0); shape = (6, 6, 5, 4) if layer == 'shared' else (7, 6, 5, 4); d = 4; order = (d - 1,)
i = np.ogrid[tuple(slice(0, N) for N in shape)]
A = 1 / (1 + (.3*(i[0]+i[1]) if layer == 'shared' else .3*i[0] + 1.*i[1]) + .5*i[2] + 2.*i[3])
A3 = t3.TuckerTensorTrain.t3svd_dense(A)[0]
def jets(M):
    w, p = ([rng.standard_normal((M, N)) / np.sqrt(N) for N in shape] for _ in 'ab'); return affine_jet(w, p)
Jtr, Jva = jets(150), jets(60); ytr, yva = A3.probe(Jtr, order), A3.probe(Jva, order)
batch = ProbeBatch(order, Jtr, ytr); sharing = (0, 0, 1, 2) if layer == 'shared' else None
geom = t3m.MANIFOLD if sharing is None else t3m.shared(t3m.MANIFOLD, sharing)
val = lambda x: float(np.sqrt(sum(np.sum((a-b)**2) for a, b in zip(x.probe(Jva, order), yva)) / sum(np.sum(b**2) for b in yva)))
out = []; t = time.time()
x = t3.TuckerTensorTrain.zeros(shape, (1,)*d, (1,)*(d+1)); start = None
for level in range(7):
    x0 = x; b = batch; kw = {}
    if layer == 'uniform':
        x0 = ut3.UniformTuckerTensorTrain.from_t3(x); b = batch.pack(N=x0.N)
    if level:
        s, mov, _ = augmented_start(geom, b, old if layer != 'uniform' else ut3.UniformTuckerTensorTrain.from_t3(old), tk, tt)
        x0 = s.to_ut3() if layer == 'uniform' else s.to_t3(); kw = dict(start_base_point=s)
    x, st = newton_cg(geom, b, x0, hessian='switch', max_newton=25, gtol_rel=1e-3, **kw)
    if layer == 'uniform': x = x.to_t3()
    out.append(val(x)); print(x.tucker_ranks, x.tt_ranks, t3m.manifold_dim((shape, x.tucker_ranks, x.tt_ranks), sharing=sharing), st['newton_steps'], st['stop_reason'], '%.6e %.6e' % (out[-1], np.linalg.norm(x.to_dense()-A)/np.linalg.norm(A)), {h.get('hessian') for h in st['history']})
    old = x; tk, tt = x.continuation_ranks(tau=3., sharing=sharing)
    if (tk, tt) == (x.tucker_ranks, x.tt_ranks): break
np.save('fit_%s_%s.npy' % tuple(sys.argv[1:3]), np.concatenate([x.to_dense().ravel(), out])); print('%.0f s' % (time.time()-t))
