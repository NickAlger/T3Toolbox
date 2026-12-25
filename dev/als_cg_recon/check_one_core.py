"""Do the one-site calls give the engine's own Gauss-Newton product, restricted to one core? And at what cost?

Truth: JtJp of the whole chain at the frame, along a direction that is zero in every core but one ("the machinery as it
stands"). Cost: multiply-adds of every contraction, counted by wrapping numpy.einsum.   PYTHONPATH=<library> python ..."""
import sys, numpy as np
import t3toolbox.backend.algebra.t3_constructors as tc
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.sampling.sampling_variables as sv
import one_core as oc
from count_ops import cost

rng = np.random.default_rng(0); np.random.seed(0)
d, N, n, r, W = (int(a) for a in sys.argv[1:6]) if len(sys.argv) > 5 else (6, 12, 4, 5, 40)
shape = tuple(N + k % 3 for k in range(d))
x = tc.t3_corewise_randn(shape, tuple(n + k % 2 for k in range(d)), (1,) + tuple(r - k % 2 for k in range(d - 1)) + (1,))
frame, centers = fvc.t3_orthogonal_representations(x); D, U, L, R = frame; Vc, Hc = centers
print('d=%d N=%d n=%d r=%d W=%d' % (d, N, n, r, W))
print('%-8s %-6s %-7s %10s %14s %14s %7s' % ('kind', 'jets', 'core', 'rel err', 'whole chain', 'one site', 'ratio'))
for kind, order in (('apply', ()), ('apply', (3,)), ('entries', ()), ('probe', ()), ('probe', (3,))):
    F = tuple(k + 1 for k in order)
    ww = [rng.integers(0, s, W) for s in shape] if kind == 'entries' else [rng.standard_normal((2,) * len(order) + (W, s)) for s in shape]
    bw = 0.5 + rng.random(((d,) if kind == 'probe' else ()) + F)
    y = [np.zeros(F + (W, s)) for s in shape] if kind == 'probe' else np.zeros(F + (W,))
    xi, mu, nu, eta = sv.sampling_variables(kind, frame, ww, ('xi', 'mu', 'nu', 'eta'), order=order)
    held = sv.HeldVariables(xi=xi, mu=mu, nu=nu, eta=eta)
    if kind == 'probe':
        om = (bw ** 2).reshape(d, -1)
        (S_L, S_R), c_gram = cost(lambda: oc.gram_sweeps(D, L, R, xi, mu, nu, om, order))
    for core in ('TT', 'Tucker'):
        i = d // 2
        V = [np.zeros_like(v) for v in Vc]; H = [np.zeros_like(h) for h in Hc]
        P = rng.standard_normal((H if core == 'TT' else V)[i].shape); (H if core == 'TT' else V)[i] = P
        (JJ,), c0 = cost(lambda: sv.sampling_variables(kind, frame, ww, ('JtJp',), order=order, coordinates=(V, H), block_weight=bw, held=held))
        truth = JJ[1 if core == 'TT' else 0][i]
        if kind == 'probe' and core == 'Tucker':
            S_T, c_edge = cost(lambda: oc.gram_at_tucker_edge(S_L[i], S_R[i], U[i], mu[i], nu[i], order))
            got, c1 = cost(lambda: oc.tucker_operator_probe(P, eta[i], ww[i], S_T, om[i], order)); c_gram = c_edge
        elif kind == 'probe':
            got, c1 = cost(lambda: oc.tt_operator_probe(P, D[i], mu[i], xi[i], nu[i], S_L[i], S_R[i], om[i], order))
        elif core == 'TT':
            (q, got), c1 = cost(lambda: oc.tt_operator(P, mu[i], xi[i], nu[i], order, bw))
        else:
            (q, got), c1 = cost(lambda: oc.tucker_operator(P, eta[i], ww[i], order, bw, 'apply' if kind == 'apply' else 'entries'))
        print('%-8s %-6s %-7s %10.1e %14d %14d %7.1f' % (kind, order, core, np.linalg.norm(got - truth) / np.linalg.norm(truth), c0, c1, c0 / c1),
              ('  Grams, once: %d (%s)' % (c_gram, 'both sweeps' if core == 'TT' else 'this edge')) if kind == 'probe' else '')
