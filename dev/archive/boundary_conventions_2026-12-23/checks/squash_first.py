"""Closing by an argument against squashing first: where the two agree, and the exceptions of the survey."""
import numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m
from t3toolbox.backend.algebra import ranks
np.random.seed(0); T = t3.TuckerTensorTrain; op = dict(left_boundary=None, right_boundary=None)
x = T.randn((5, 6, 7), (3, 4, 3), (2, 3, 4, 3)); a, b = np.random.randn(2), np.random.randn(3); q = x.squash_tails(a, b)
same = lambda p, r: all(np.array_equal(i, j) for s, t in zip(p, r) for i, j in zip(s, t))
print('t3svd          ', same(x.t3svd(left_boundary=a, right_boundary=b)[0].data, q.t3svd(**op)[0].data))
print('base_point     ', same(t3m.MANIFOLD.base_point(x, a, b).frame.data, t3m.MANIFOLD.base_point(q, **op).frame.data))
l = x.left_orthogonalize_tt_cores() if hasattr(x, 'left_orthogonalize_tt_cores') else x
full = l.to_dense(a, b)
for name, r in (('argument', l.left_svd_tt_core(2, max_rank=1, right_boundary=b)[0]), ('squash first', l.squash_tails(None, b).left_svd_tt_core(2, max_rank=1)[0])):
    print('SVD at the last core, max_rank=1,', name, r.tt_ranks, 'error %.1e' % np.linalg.norm(r.to_dense(left_boundary=a) - full))
print('minimal ranks of (1,0,0,1):', [ranks.compute_minimal_ranks((5, 6, 7), (0, 0, 0), (1, 0, 0, 1), left_boundary=v, right_boundary=v)[1] for v in ('ones', None)])
z = T.randn((5, 6, 7), (2, 2, 2), (2, 2, 2, 2)); f = t3m.MANIFOLD.base_point(T.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))).frame
p, r = t3m.MANIFOLD.project_ambient(f, z), t3m.MANIFOLD.project_ambient(f, z.squash_tails())
print('a wide T3 projected at a frame with legs 1: today closes it silently; as squash first:', np.allclose(p.to_dense(), r.to_dense()))
