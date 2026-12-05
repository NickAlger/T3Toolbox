"""Compare two trace_gauge.py records: python compare_gauge.py a.npz b.npz"""
import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
rel = lambda p, q: np.linalg.norm(p - q) / max(np.linalg.norm(p), 1e-300)
names = ['D0', 'D1', 'D2', 'U0', 'U1', 'U2', 'L0', 'L1', 'L2', 'R0', 'R1', 'R2']
gnames = ['V0', 'V1', 'V2', 'H0', 'H1', 'H2']
k = 0
while 'pointdense_%d' % k in a.files:
    print('--- step %d (at the point x_%d)' % (k + 1, k))
    print('  point (dense)            rel diff %.1e' % rel(a['pointdense_%d' % k], b['pointdense_%d' % k]))
    print('  gradient (dense tangent) rel diff %.1e' % rel(a['gdense_%d' % k], b['gdense_%d' % k]))
    print('  Adam step (dense tangent) rel diff %.1e' % rel(a['udense_%d' % k], b['udense_%d' % k]))
    print('  frame cores rel diff:     ' + ' '.join('%s %.0e' % (nm, rel(a['frame_%d_%d' % (k, j)], b['frame_%d_%d' % (k, j)]))
                                             for j, nm in enumerate(names)))
    print('  gradient coords rel diff: ' + ' '.join('%s %.0e' % (nm, rel(a['g_%d_%d' % (k, j)], b['g_%d_%d' % (k, j)]))
                                             for j, nm in enumerate(gnames)))
    print('  moment m coords rel diff: ' + ' '.join('%s %.0e' % (nm, rel(a['m_%d_%d' % (k, j)], b['m_%d_%d' % (k, j)]))
                                             for j, nm in enumerate(gnames)))
    print('  |g| of H0 (gauge-forced zero): %.1e' % np.linalg.norm(a['g_%d_3' % k]))
    print('  singular values of the point''s Tucker cores: ' + ' | '.join(np.array2string(a['svB_%d_%d' % (k, j)], precision=15) for j in range(3)))
    print('  ... of its TT cores, left unfoldings: ' + ' | '.join(np.array2string(a['svGl_%d_%d' % (k, j)], precision=15) for j in range(3)))
    k += 1
print('final iterate rel diff %.1e' % rel(a['final'], b['final']))
