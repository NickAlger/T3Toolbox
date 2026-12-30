"""The engine copy with close_ends_first against the dense reference, and the cases where only one end qualifies.
Uniform layout, numpy, every slot real."""
import inspect, itertools
import numpy as np
import t3toolbox.backend.reference.sampling_definitions as ref
import t3toolbox.backend.sampling.sampling_variables as svm

sv = svm.sampling_variables
rng = np.random.default_rng(1)
R = lambda *shape: rng.standard_normal(shape)

# ---- 0. the end sites do run on their own cores: count the contractions of a closing vector into a core
calls = []
on_axis = svm._on_axis
svm._on_axis = lambda x, v, axis, xnp: (calls.append(axis), on_axis(x, v, axis, xnp))[1]


def rel(a, b):
    if isinstance(a, svm.BoundaryMessage):
        return max(rel(x, y) for x, y in zip(a.parts, b.parts) if x is not None)
    if isinstance(a, (tuple, list)):
        return max(rel(x, y) for x, y in zip(a, b))
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)) if a.size else 0.0


def problem(kind, order, d, N=5, nD=3, nU=2, rL=3, rR=4, W=4):
    F = tuple(n + 1 for n in order)
    frame = (R(d, nD, N), R(d, rL, nU, rR), R(d, rL, nD, rL), R(d, rR, nD, rR))
    centers = (R(d, nU, N), R(d, rL, nD, rR))
    coordinates = (R(d, nU, N), R(d, rL, nD, rR))
    rG = max(rL, rR)
    G_dot = R(d, rG, nD, rG)
    G_dot[:-1, :, :, rL:] = 0; G_dot[:, rL:] = 0; G_dot[-1, :, :, rR:] = 0     # zero where the point's cores have no slot
    core_directions = (R(d, nD, N), G_dot)
    if kind == 'entries':
        sample, y = rng.integers(0, N, size=(d, W)), R(W)
    else:
        sample = R(d, *F, W, N)
        y = R(*F, W) if kind == 'apply' else R(d, *F, W, N)
    return frame, sample, dict(order=order, y=y, centers=centers), coordinates, core_directions, (rL, rR, rG)


def ragged(uniform, rL, rR, rG, kind_of):                 # the uniform arrays as the reference takes them
    d = len(uniform[0])
    if kind_of == 'frame':
        return tuple(tuple(S[i] for i in range(d)) for S in uniform)
    if kind_of == 'pair':
        return tuple(tuple(S[i] for i in range(d)) for S in uniform)
    if kind_of == 'raw':                                  # G_dot[i]: (rL, nD, rL), the last (rL, nD, rR)
        D_dot, G_dot = uniform
        return (tuple(D_dot), tuple(G_dot[i][:rL, :, :(rL if i < d - 1 else rR)] for i in range(d)))


# ---- 1. against the dense reference
worst, count = 0.0, 0
for (kind, order), d, vector in itertools.product((('probe', ()), ('apply', ()), ('entries', ()), ('probe', (1,)), ('apply', (1,))), (1, 2, 4), (False, True)):
    frame, sample, base, coordinates, core_directions, (rL, rR, rG) = problem(kind, order, d)
    ends = dict(incoming_left=R(rL), incoming_right=R(rR)) if vector else {}
    r_frame = ragged(frame, rL, rR, rG, 'frame')
    r_sample = tuple(sample[i] for i in range(d))
    r_base = dict(order=order, centers=ragged(base['centers'], rL, rR, rG, 'pair'),
                  y=base['y'] if kind != 'probe' else tuple(base['y'][i] for i in range(d)), **ends)
    for name in svm._names(kind, '_manifold'):
        if not hasattr(ref, name) or name == 'w':
            continue
        for more, r_more in (({}, {}), (dict(coordinates=coordinates), dict(coordinates=ragged(coordinates, rL, rR, rG, 'pair'))),
                             (dict(core_directions=core_directions), dict(core_directions=ragged(core_directions, rL, rR, rG, 'raw')))):
            try:
                (got,) = sv(kind, frame, sample, (name,), close_ends_first=True, **base, **ends, **more)
            except ValueError as error:
                if 'needs' in str(error) or 'core_directions' in str(error):
                    continue
                raise
            accepted = inspect.signature(getattr(ref, name)).parameters
            try:
                want = getattr(ref, name)(kind, r_frame, r_sample, **{k: v for k, v in {**r_base, **r_more}.items() if k in accepted})
            except ValueError as error:                   # a route the reference does not define (Jp along a raw direction)
                if 'needs' in str(error):
                    continue
                raise
            if name in ('g', 'JtJp', 'Kp'):               # blocks: the reference's are ragged; the engine's at the widths
                got = tuple(tuple(part[i][tuple(slice(0, s) for s in np.shape(w))] for i, w in enumerate(wpart)) for part, wpart in zip(got, want))
            elif isinstance(want, (tuple, list)):
                got = tuple(got[i][tuple(slice(0, s) for s in np.shape(w))] for i, w in enumerate(want))
            e = rel(got, want)
            worst, count = max(worst, e), count + 1
            if e > 1e-6:
                print('   MISMATCH with the reference', kind, order, 'd =', d, 'vector' if vector else 'ones', name, sorted(more), '%.1e' % e)
print('against the dense reference: %d comparisons of a variable, largest relative difference %.1e (its Kp is a finite difference)' % (count, worst))

# ---- 2. one end only
worst, count = 0.0, 0
for (kind, order), d in itertools.product((('probe', ()), ('apply', ()), ('probe', (1,))), (1, 2, 4)):
    frame, sample, base, coordinates, core_directions, (rL, rR, rG) = problem(kind, order, d)
    W = 4
    F = tuple(n + 1 for n in order)
    cases = {
        'a vector for each sample on the left': dict(incoming_left=R(W, rL)),
        'a vector for each sample on the right': dict(incoming_right=R(W, rR)),
        'a message on the left': dict(incoming_left=svm.BoundaryMessage(plain=R(*F, W, rL), dot=R(*F, W, rR))),
        'a message on the right': dict(incoming_right=svm.BoundaryMessage(plain=R(*F, W, rR), dot=R(*F, W, rL))),
        'the left leg open': dict(incoming_left='open'),
        'the right leg open': dict(incoming_right='open'),
    }
    for label, ends in cases.items():
        open_leg = any(isinstance(v, str) and v == 'open' for v in ends.values())
        y = base['y']
        if open_leg:                                      # the data carry the open leg, as z does
            size, left = (rL, True) if 'incoming_left' in ends else (rR, False)
            if kind == 'apply':
                y = R(*F, W, size)
            else:
                y = R(d, *F, W, size, 5) if left else R(d, *F, W, 5, size)
        args = dict(base, y=y, coordinates=coordinates, **ends)
        for names in (('z',), ('f', 'g'), ('JtJp',), ('Jp',), ('mu', 'nu', 'eta')):
            off = sv(kind, frame, sample, names, close_ends_first=False, **args)
            on = sv(kind, frame, sample, names, close_ends_first=True, **args)
            e = rel(on, off)
            worst, count = max(worst, e), count + 1
            if e > 1e-10:
                print('   MISMATCH', kind, order, 'd =', d, label, names, '%.1e' % e)
    # an outgoing message wanted at an end: that end runs as the others
    for names in (('outgoing_left',), ('outgoing_right',), ('outgoing_left', 'outgoing_right', 'JtJp'), ('outgoing_right', 'f')):
        args = dict(base, coordinates=coordinates) if 'f' not in names else dict(base)
        if 'f' not in names:
            args.pop('y')
        off = sv(kind, frame, sample, names, close_ends_first=False, **args)
        on = sv(kind, frame, sample, names, close_ends_first=True, **args)
        e = rel(on, off)
        worst, count = max(worst, e), count + 1
        if e > 1e-10:
            print('   MISMATCH', kind, order, 'd =', d, names, '%.1e' % e)
    # held variables made one way and handed back the other; samples in chunks
    hold = ('xi', 'mu', 'nu', 'eta', 'r') if kind == 'probe' else ('xi', 'mu', 'r')
    for made, used in ((False, True), (True, False)):
        values = sv(kind, frame, sample, hold, close_ends_first=made, **base)
        held = svm.HeldVariables(**dict(zip(hold, values)))
        got = sv(kind, frame, sample, ('g', 'JtJp'), close_ends_first=used, held=held, coordinates=coordinates, **base)
        want = sv(kind, frame, sample, ('g', 'JtJp'), close_ends_first=False, coordinates=coordinates, **base)
        e = rel(got, want)
        worst, count = max(worst, e), count + 1
        if e > 1e-10:
            print('   MISMATCH held', kind, order, 'd =', d, made, used, '%.1e' % e)
print('one end only, outgoing messages, held handed across: %d comparisons, largest relative difference %.1e' % (count, worst))
print('closing vectors contracted into cores or chain entries: %d times' % len(calls))
