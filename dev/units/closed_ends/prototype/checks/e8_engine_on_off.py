"""The engine copy with close_ends_first: every public variable of every kind, with the setting on against off.
Uniform layout, numpy, every slot real (the engine takes no masks): random stores with rL != rR and nD != nU.
Ends closed by 'ones' and by one random vector; 1, 2, 3 and 5 sites; with and without jets, a stack of directions, a stack
of base points, blocks that keep the sample axes; at a frame and at a point."""
import itertools, sys
import numpy as np
import t3toolbox.backend.sampling.sampling_variables as svm

sv = svm.sampling_variables
assert 'close_ends_first' in sv.__code__.co_varnames, 'this is not the engine copy'
rng = np.random.default_rng(0)


def rel(a, b):
    if isinstance(a, svm.BoundaryMessage):
        return max(rel(x, y) for x, y in zip(a.parts, b.parts) if x is not None)
    if isinstance(a, (tuple, list)):
        return max(rel(x, y) for x, y in zip(a, b))
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)) if a.size else 0.0


def case(kind, order, d, call, K, C, vector, keep_W):
    N, nD, nU, rL, rR, W = 6, 3, 4, 3, 4, 5
    if call == 'corewise':
        nU, rR = nD, rL
    rG, F = max(rL, rR), tuple(n + 1 for n in order)
    R = lambda *shape: rng.standard_normal(shape)
    if call == 'manifold':
        frame = (R(d, *C, nD, N), R(d, *C, rL, nU, rR), R(d, *C, rL, nD, rL), R(d, *C, rR, nD, rR))
        centers = (R(d, *C, nU, N), R(d, *C, rL, nD, rR))
        coordinates = (R(d, *K, *C, nU, N), R(d, *K, *C, rL, nD, rR))
    else:
        frame, centers, coordinates = (R(d, *C, nD, N), R(d, *C, rL, nD, rL)), None, None
    core_directions = (R(d, *K, *C, nD, N), R(d, *K, *C, rG, nD, rG))
    if kind == 'entries':
        sample, y = rng.integers(0, N, size=(d, W)), R(W, *C)
    else:
        sample = R(d, *F, W, N)
        y = R(*F, W, *C) if kind == 'apply' else R(d, *F, W, *C, N)
    block_weight = rng.uniform(0.5, 2.0, size=((d,) if kind == 'probe' else ()) + F)
    boundaries = dict(incoming_left=R(rL), incoming_right=R(rR)) if vector else {}
    base = dict(order=order, y=y, block_weight=block_weight, centers=centers, sum_over_samples=not keep_W, **boundaries)
    argument_sets = [base, dict(base, core_directions=core_directions)]
    if call == 'manifold':
        argument_sets += [dict(base, coordinates=coordinates), dict(base, coordinates=coordinates, core_directions=core_directions)]
    worst, compared = 0.0, set()
    for name in svm._names(kind, '_' + call):
        for args in argument_sets:
            try:
                (off,) = sv(kind, frame, sample, (name,), close_ends_first=False, **args)
            except ValueError as error:
                if 'needs' in str(error) or 'core_directions' in str(error) or 'two' in str(error):
                    continue
                raise
            (on,) = sv(kind, frame, sample, (name,), close_ends_first=True, **args)
            e = rel(on, off)
            worst, _ = max(worst, e), compared.add(name)
            if e > 1e-10:
                print('    MISMATCH', kind, order, 'd =', d, call, 'K', K, 'C', C, name, sorted(k for k in args if k not in base), '%.1e' % e)
    return worst, len(compared)


total, largest = 0, 0.0
for kind, order in (('probe', ()), ('apply', ()), ('entries', ()), ('probe', (1,)), ('apply', (2,))):
    for d, call in itertools.product((1, 2, 3, 5), ('manifold', 'corewise')):
        for K, C, vector, keep_W in (((), (), False, False), ((), (), True, False), ((2,), (), True, False), ((), (2,), False, False), ((), (), True, True)):
            if keep_W and kind == 'entries':
                pass
            worst, n = case(kind, order, d, call, K, C, vector, keep_W)
            total, largest = total + n, max(largest, worst)
    print('%-7s order %-5s: every case done; largest relative difference so far %.1e over %d comparisons of a variable' % (kind, order, largest, total), flush=True)
