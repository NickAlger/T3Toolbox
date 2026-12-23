import sys, numpy as np, patch_defaults
if sys.argv[1] != 'today': patch_defaults.apply()
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3, t3toolbox.manifold as t3m, t3toolbox.fitting as fit
from t3toolbox.backend.algebra import ranks
from t3toolbox.optimizers import newton_cg
if sys.argv[1] == 'fixed':          # the layout checks name the environment they mean
    import t3toolbox.backend.algebra.augmented_frames as a, t3toolbox.backend.algebra.uniform_augmented_frames as ua, types
    f = ranks.compute_orthogonal_representation_ranks; ns = types.SimpleNamespace(**vars(ranks))
    ns.compute_orthogonal_representation_ranks = lambda *x: f(*x, left_boundary='ones', right_boundary='ones'); a.ranks = ua.ranks = ns
T, M = t3.TuckerTensorTrain, t3m.MANIFOLD; np.random.seed(0); s = (7, 6, 5); d = 3
ww = [np.random.randn(80, N) for N in s]; A = T.randn(s, (3,)*3, (1, 3, 3, 1)); bt = fit.ProbeBatch((), ww, A.probe(ww))
zero = T.zeros(s, (0,)*d, (1, 0, 0, 1))
for lay in ('ragged', 'uniform'):
    z, b = (zero, bt) if lay == 'ragged' else (ut3.UniformTuckerTensorTrain.from_t3(zero, N=7), bt.pack(N=7))
    try:
        s0 = fit.augmented_start(M, b, z, (2,)*3, (1, 2, 2, 1))[0]; x0 = s0.to_t3() if lay == 'ragged' else s0.to_ut3()
        m = fit.local_model(M, b, x0, base_point=s0); print(sys.argv[1], lay, 'cone reference %.10f' % float(M.norm(M.riesz(m.gradient))))
    except ValueError as e: print(sys.argv[1], lay, 'ValueError', str(e)[:130])
if sys.argv[1] == 'fixed':          # x + y sharing its legs, as a start
    x, y = T.randn(s, (1,)*3, (1,)*4), T.randn(s, (1,)*3, (1,)*4); j = x + y; G = list(j.data[1])
    G[0] = G[0][:1] + G[0][1:]; G[-1] = G[-1][..., :1] + G[-1][..., 1:]; q = T(j.data[0], tuple(G))
    print(q.tt_ranks, np.allclose(q.to_dense(), x.to_dense() + y.to_dense()), 'fit:', newton_cg(M, bt, q)[1]['stop_reason'])
