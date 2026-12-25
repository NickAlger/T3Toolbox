"""Scout script (read-only): W-sums are additive over chunks of W; shapes with an open leg; multi-axis W."""
import numpy as np
import t3toolbox.backend.sampling.sampling_variables as sv

rng = np.random.default_rng(0)
d, N, nD, nU, rL, rR = 3, (4, 5, 6), (2, 3, 2), (3, 2, 3), (2, 2, 3, 2), (2, 3, 2, 2)   # wide boundary legs
C, K, order, F_in = (2,), (2,), (1,), (2,)
F = (2,)
r = lambda *s: rng.standard_normal(s)
D = [r(*C, nD[i], N[i]) for i in range(d)]
U = [r(*C, rL[i], nU[i], rR[i + 1]) for i in range(d)]
L = [r(*C, rL[i], nD[i], rL[i + 1]) for i in range(d)]
R = [r(*C, rR[i], nD[i], rR[i + 1]) for i in range(d)]
frame = (D, U, L, R)
cen = ([r(*C, nU[i], N[i]) for i in range(d)], [r(*C, rL[i], nD[i], rR[i + 1]) for i in range(d)])
p = ([r(*K, *C, nU[i], N[i]) for i in range(d)], [r(*K, *C, rL[i], nD[i], rR[i + 1]) for i in range(d)])
W = 7
ww = [r(*F_in, W, N[i]) for i in range(d)]
y = [r(*F, W, *C, N[i]) for i in range(d)]
fw = [np.abs(r(*F, W, 1, N[i])) for i in range(d)]
bw = np.abs(r(d, *F))
want = ('f', 'g', 'r_block_norm_sq', 'y_norm_sq', 'y_block_norm_sq', 'Jp_norm_sq', 'JtJp')
def call(sl, kind='probe', sample=None, yy=None, fww=None, bww=None):
    cut = lambda arrs, ax: [a[(slice(None),) * ax + (sl,)] for a in arrs]
    return sv.sampling_variables('probe', frame, cut(ww, 1), want, order=order, y=cut(y, 1), full_weight=cut(fw, 1),
                                 block_weight=bw, centers=cen, coordinates=p)
def flat(v):
    return np.concatenate([np.ravel(a) for a in (sv._leaves(v))])
full = call(slice(None)); a = call(slice(0, 3)); b = call(slice(3, None))
for name, x, x1, x2 in zip(want, full, a, b):
    err = np.max(np.abs(flat(x) - flat(x1) - flat(x2))) / np.max(np.abs(flat(x)))
    print('probe  %-18s chunk-sum relative error %.1e' % (name, err))

# entries: scatter-add
index = tuple(rng.integers(0, N[i], size=W) for i in range(d))
ye = r(W, *C)
wantE = ('f', 'g', 'Jp_norm_sq', 'JtJp')
def callE(sl):
    return sv.sampling_variables('entries', frame, tuple(ix[sl] for ix in index), wantE, y=ye[sl], centers=cen, coordinates=p)
full = callE(slice(None)); a = callE(slice(0, 3)); b = callE(slice(3, None))
for name, x, x1, x2 in zip(wantE, full, a, b):
    err = np.max(np.abs(flat(x) - flat(x1) - flat(x2))) / np.max(np.abs(flat(x)))
    print('entries %-17s chunk-sum relative error %.1e' % (name, err))

# open legs: shapes
z, mu, nu, xi, eta = sv.sampling_variables('probe', frame, ww, ('z', 'mu', 'nu', 'xi', 'eta'), order=order, centers=cen,
                                           incoming_left='open', incoming_right='open')
print('open legs r0=%d rd=%d: z %s mu %s nu %s xi %s eta %s' % (rL[0], rR[-1], [a.shape for a in z], [a.shape for a in mu],
      [a.shape for a in nu], [a.shape for a in xi], [a.shape for a in eta]))
(g,) = sv.sampling_variables('probe', frame, ww, ('g',), order=order, centers=cen, incoming_left='open', incoming_right='open',
                             y=[r(*F, W, *C, rL[0], N[i], rR[-1]) for i in range(d)])
print('open legs: g blocks', [a.shape for a in g[0]], [a.shape for a in g[1]])
try:
    sv.sampling_variables('probe', frame, ww, ('z',), order=order, centers=cen, incoming_left='open', held=sv.HeldVariables(mu=mu))
except Exception as e:
    print('held chain with open leg ->', type(e).__name__, str(e)[:110])
# keep_W
(g,) = sv.sampling_variables('probe', frame, ww, ('g',), order=order, centers=cen, y=y, sum_over_samples=False)
print('sum_over_samples=False: g blocks', [a.shape for a in g[0]], [a.shape for a in g[1]])
