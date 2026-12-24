"""Is t3svd stable on a random T3 at the fit's sizes?  Round trip without truncation, then truncation, each against the input."""
import sys
import numpy as np
import t3toolbox.tucker_tensor_train as t3

d, N, n, r = (int(v) for v in sys.argv[1:5])
np.random.seed(77)
x = t3.TuckerTensorTrain.randn((N,) * d, (n,) * d, (1,) + (r,) * (d - 1) + (1,))
nx = float(x.norm())
y, s_tucker, s_tt = x.t3svd()
print('d %d N %d n %d r %d  |x| %.3e  structure after t3svd: %s' % (d, N, n, r, nx, str(y.structure[1:]) if hasattr(y, 'structure') else ''))
print('   round trip, no truncation:   |x - t3svd(x)| / |x| = %.2e    |t3svd(x)| / |x| = %.6f' % (float((x - y).norm()) / nx, float(y.norm()) / nx))
k = max(1, r // 2)
z, _, _ = x.t3svd(max_tt_ranks=k, max_tucker_ranks=k)
print('   truncated to %d:             |x - z| / |x| = %.4f    |z| / |x| = %.4f   (|z| <= |x| for a projection)' % (k, float((x - z).norm()) / nx, float(z.norm()) / nx))
xx = x + x                      # doubled ranks, the same tensor times 2: truncation back to (n, r) is exact
w, _, _ = xx.t3svd(max_tt_ranks=r, max_tucker_ranks=n)
print('   x + x truncated back:        |2x - w| / |2x| = %.2e' % (float((xx - w).norm()) / (2 * nx)))
print('   tt singular values at bond 1 (largest, smallest): %.3e %.3e;  at the middle: %.3e %.3e' % (
    s_tt[1][0], s_tt[1][-1], s_tt[d // 2][0], s_tt[d // 2][-1]))
print('   inner check: <x, x> via inner %.6e, norm^2 %.6e' % (float(x.inner(x)) if hasattr(x, 'inner') else float('nan'), nx ** 2))
