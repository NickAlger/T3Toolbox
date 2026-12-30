"""More cases for the engine copy, the setting on against off: the stacks K and C together, a C stack with one closing vector,
two axes of K, a closing vector that is zero, and a full weight. Uses the case function of e8."""
import itertools
import numpy as np
source = open(__file__.replace('e13_engine_stacks.py', 'e8_engine_on_off.py')).read()
exec(source[:source.index('total, largest = 0, 0.0')])

total, largest = 0, 0.0
for kind, order in (('probe', ()), ('apply', ()), ('entries', ()), ('probe', (1,)), ('apply', (1,))):
    for d, call in itertools.product((1, 2, 4), ('manifold', 'corewise')):
        for K, C, vector in (((2,), (2,), False), ((2,), (2,), True), ((), (2,), True), ((2, 3), (), False), ((3,), (2, 2), True)):
            worst, n = case(kind, order, d, call, K, C, vector, False)
            total, largest = total + n, max(largest, worst)
print('K and C together, a C stack with one closing vector, two axes of K or of C: %d comparisons of a variable, largest relative difference %.1e' % (total, largest))

# a closing vector that is zero, and a full weight, at a frame
N, nD, nU, rL, rR, W, d = 6, 3, 4, 3, 4, 5, 3
R = lambda *shape: rng.standard_normal(shape)
frame = (R(d, nD, N), R(d, rL, nU, rR), R(d, rL, nD, rL), R(d, rR, nD, rR))
centers, p = (R(d, nU, N), R(d, rL, nD, rR)), (R(d, nU, N), R(d, rL, nD, rR))
worst = 0.0
for kind in ('probe', 'apply'):
    sample = R(d, W, N)
    y = R(W) if kind == 'apply' else R(d, W, N)
    full = rng.uniform(0.5, 2.0, size=() if kind == 'apply' else (d, N))
    for ends in (dict(incoming_left=np.zeros(rL)), dict(incoming_right=np.zeros(rR)), dict(full_weight=full)):
        for names in (('f', 'g'), ('JtJp',), ('mu', 'nu', 'z')):
            args = dict(y=y, centers=centers, coordinates=p, **ends)
            off = sv(kind, frame, sample, names, close_ends_first=False, **args)
            on = sv(kind, frame, sample, names, close_ends_first=True, **args)
            assert all(np.all(np.isfinite(np.asarray(leaf))) for value in on for leaf in (value if isinstance(value, tuple) else (value,)))
            a = np.concatenate([np.ravel(leaf) for value in on for leaf in (value if isinstance(value, tuple) else (value,))])
            b = np.concatenate([np.ravel(leaf) for value in off for leaf in (value if isinstance(value, tuple) else (value,))])
            worst = max(worst, float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)) if np.max(np.abs(b)) > 0 else float(np.max(np.abs(a))))
print('a closing vector of zeros (everything finite), a full weight: largest difference %.1e' % worst)
