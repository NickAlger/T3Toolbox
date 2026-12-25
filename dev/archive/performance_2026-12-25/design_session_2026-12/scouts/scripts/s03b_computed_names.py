"""Scout 03b: what each engine call of the optimization loop computes (computed_names: a pure query), by kind.

The names are the engine's public variables; the ones with W are sweeps or per-sample arrays over the sample stack.
"""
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


def names(kind, fr, want, held=None, **kw):
    got = sv.computed_names(kind, fr, samples[kind], want, y=ys[kind], held=held, **kw)
    return sorted(got)


for kind in ('probe', 'apply', 'entries'):
    print('=' * 110)
    print('KIND', kind)
    build = names(kind, frame, ('f',), centers=centers)
    held_names = [n for n in HOLD if n in build]
    print('  build GN      want f             @frame, held none  ->', build, '| held after:', held_names)
    # a HeldVariables with the hold-list slots filled (values irrelevant to computed_names: only the filled slots)
    held = sv.HeldVariables(**{n: () for n in held_names})
    b2 = names(kind, frame, ('f', 'g'), centers=centers)
    print('  build exact   want f,g           @frame, held none  ->', b2)
    print('  gradient      want g             held hold-list     ->', names(kind, frame, ('g',), held, centers=centers))
    print('  GN hvp        want JtJp          held, coordinates  ->',
          names(kind, frame, ('JtJp',), held, centers=centers, coordinates=p))
    print('  exact hvp     want JtJp,Kp       held, coords+dirs  ->',
          names(kind, frame, ('JtJp', 'Kp'), held, centers=centers, coordinates=p, core_directions=theta))
    print('  gn_quadratic  want Jp_norm_sq    held, coordinates  ->',
          names(kind, frame, ('Jp_norm_sq',), held, centers=centers, coordinates=p))
    print('  curv quadratic want Kp           held, core dirs    ->',
          names(kind, frame, ('Kp',), held, centers=centers, core_directions=theta))
    print('  f_resolution  want f,y_norm_sq   held               ->',
          names(kind, frame, ('f', 'y_norm_sq'), held, centers=centers))
    print('  display       want r_block_norm_sq held             ->',
          names(kind, frame, ('r_block_norm_sq',), held, centers=centers))
    print('  display       want y_block_norm_sq no held, no centers ->', names(kind, frame, ('y_block_norm_sq',)))
    print('  trial point   want f             @corewise point    ->', names(kind, point, ('f',)))
    print('  corewise build want f; then g    @corewise point    ->', names(kind, point, ('f',)), '|',
          names(kind, point, ('g',), sv.HeldVariables(**{n: () for n in HOLD if n in names(kind, point, ('f',))})))
    print('  corewise hvp  want JtJp          held, core dirs    ->',
          names(kind, point, ('JtJp',), sv.HeldVariables(**{n: () for n in HOLD if n in names(kind, point, ('f',))}),
                core_directions=pc))
