"""Scout 03e: per engine call of the optimization loop, the rows the engine runs, by driver
(left/right = a sweep over the sites carrying a W-sized message; site = a per-site map; whole/last/first = one step).
Reads the engine's own closure (_closure_facts), private rows included. Counts only."""
import collections
import numpy as np
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.optimization.fitting as bfit

np.random.seed(0)
shape = (4, 5, 6)
x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
frame, centers = fvc.t3_orthogonal_representations(x.data)
point = x.data
W = 3
ww = [np.random.randn(W, N) for N in shape]
index = tuple(np.random.randint(0, N, size=W) for N in shape)
samples = {'probe': ww, 'apply': ww, 'entries': index}
ys = {'probe': [np.random.randn(W, N) for N in shape], 'apply': np.random.randn(W), 'entries': np.random.randn(W)}
p = (tuple(np.zeros_like(a) for a in centers[0]), tuple(np.zeros_like(a) for a in centers[1]))
G = tuple(frame[2][:-1]) + (centers[1][-1],)
theta = (tuple(np.zeros_like(a) for a in frame[0]), tuple(np.zeros_like(a) for a in G))
pc = (tuple(np.zeros_like(a) for a in point[0]), tuple(np.zeros_like(a) for a in point[1]))
HOLD = bfit._HOLD_LIST


def rows(kind, fr, want, held=None, coordinates=None, core_directions=None, centers=None):
    rules = sv._closure_facts(kind, fr, tuple(want), (), ys[kind], coordinates, core_directions, centers, held, 'ones')[-1]
    c = collections.Counter(r.step[0] for r in rules)
    sweeps = [r.name for r in rules if r.step[0] in ('left', 'right')]
    return 'rows %2d: sweeps %d, site maps %d, other %d | sweeps: %s' % (
        len(rules), c['left'] + c['right'], c['site'], len(rules) - c['left'] - c['right'] - c['site'], ' '.join(sweeps))


for kind in ('probe', 'apply', 'entries'):
    print('=' * 110)
    print('KIND', kind)
    free = sv.computed_names(kind, frame, samples[kind], ('f',), y=ys[kind], centers=centers)
    held = sv.HeldVariables(**{n: () for n in HOLD if n in free})
    freec = sv.computed_names(kind, point, samples[kind], ('f',), y=ys[kind])
    heldc = sv.HeldVariables(**{n: () for n in HOLD if n in freec})
    print('  held after a build:', held.keys())
    print('  build GN (f)                 ', rows(kind, frame, ('f',) + held.keys(), centers=centers))
    print('  build exact (f, g)           ', rows(kind, frame, ('f', 'g') + held.keys(), centers=centers))
    print('  gradient (g | held)          ', rows(kind, frame, ('g',), held, centers=centers))
    print('  GN hvp (JtJp | held)         ', rows(kind, frame, ('JtJp',), held, coordinates=p, centers=centers))
    print('  exact hvp (JtJp, Kp | held)  ', rows(kind, frame, ('JtJp', 'Kp'), held, coordinates=p, core_directions=theta, centers=centers))
    print('  gn_quadratic (Jp_norm_sq)    ', rows(kind, frame, ('Jp_norm_sq',), held, coordinates=p, centers=centers))
    print('  curvature quadratic (Kp)     ', rows(kind, frame, ('Kp',), held, core_directions=theta, centers=centers))
    print('  f_resolution (f, y_norm_sq)  ', rows(kind, frame, ('f', 'y_norm_sq'), held, centers=centers))
    print('  display r_block_norm_sq held ', rows(kind, frame, ('r_block_norm_sq',), held, centers=centers))
    print('  display val (r_block_norm_sq)', rows(kind, frame, ('r_block_norm_sq',) + held.keys(), centers=centers))
    print('  trial point (f) @point       ', rows(kind, point, ('f',) + heldc.keys()))
    print('  zero reference (g) @frame    ', rows(kind, frame, ('g',) + held.keys(), centers=centers))
    print('  corewise gradient (g | held) ', rows(kind, point, ('g',), heldc))
    print('  corewise GN hvp (JtJp | held)', rows(kind, point, ('JtJp',), heldc, core_directions=pc))
