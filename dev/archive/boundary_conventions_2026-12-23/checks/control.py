import sys, time, numpy as np
if sys.argv[1] == 'new': import patch_defaults; patch_defaults.apply()
import t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m
from t3toolbox.fitting import ProbeBatch; from t3toolbox.optimizers import newton_cg
T = t3.TuckerTensorTrain; np.random.seed(0); s = (7, 6, 5)
w = T.randn(s, (3, 3, 3), (2, 3, 3, 2)); print('control: legs after t3svd of a (2,..,2):', w.t3svd()[0].tt_ranks, w.minimal_ranks)
z = T.zeros(s, (2, 2, 2), (1, 2, 2, 1)); print('zero: ', z.t3svd(rtol=1e-8)[0].tt_ranks, z.t3svd()[0].tt_ranks)
a, b = T.randn(s, (1,)*3, (1,)*4), T.randn(s, (1,)*3, (1,)*4); y = a + b; ww = [np.random.randn(60, N) for N in s]
bt = ProbeBatch((), ww, y.probe(ww))
for n, x0 in (('sum', y), ('sum truncated', y.t3svd(max_tt_ranks=2)[0])):
    try: print(n, x0.tt_ranks, 'fit ok', newton_cg(t3m.MANIFOLD, bt, x0)[1]['stop_reason'])
    except ValueError as e: print(n, x0.tt_ranks, 'refused:', str(e)[:90])
B = T.randn((60,)*4, (30,)*4, (1, 30, 30, 30, 1)); B.t3svd(); t = time.time(); [B.t3svd() for _ in range(5)]; print('t3svd %.3f s' % ((time.time()-t)/5))
