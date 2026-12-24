"""Ragged against uniform on one synthetic apply fit: do the two layers reach the same answer when Newton is let to converge?

One run = one layout on one problem, through a rank ladder from a zero start (each level starts at the last, padded with
zeros), or from one random start at one level (--start random: for comparing the layers step by step).

Problem: a random T3 target (true ranks --true), optionally with every mode scaled by diag(1/i^decay); W unit-norm
Gaussian apply samples; noise = --noise times the data's rms. Printed per level:
  train = |z(X) - y| / |y| on the fitted (noisy) data;  val = |z(X) - z(T)| / |z(T)| on fresh samples without noise;
  trunc = |T - T_k| / |T| for T_k the T3-SVD truncation of the target to the level's ranks (a reference, quasi-optimal).
"""
import argparse, json, time
import numpy as np
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
import t3toolbox.fitting as fitting

ap = argparse.ArgumentParser()
ap.add_argument('--d', type=int, default=8); ap.add_argument('--N', type=int, default=32)
ap.add_argument('--true', type=int, default=6); ap.add_argument('--ladder', default='2,4,6')
ap.add_argument('--W', type=int, default=12500); ap.add_argument('--Wval', type=int, default=5000)
ap.add_argument('--noise', type=float, default=1e-3); ap.add_argument('--decay', type=float, default=0.0)
ap.add_argument('--layout', default='ragged', choices=('ragged', 'uniform'))
ap.add_argument('--max_newton', type=int, default=15); ap.add_argument('--gtol', type=float, default=1e-8)
ap.add_argument('--cg_maxiter', type=int, default=200); ap.add_argument('--hessian', default='gauss_newton')
ap.add_argument('--seed', type=int, default=0, help='the target'); ap.add_argument('--data_seed', type=int, default=0)
ap.add_argument('--start', default='zero', choices=('zero', 'random')); ap.add_argument('--jit', type=int, default=0)
ap.add_argument('--unit', type=int, default=0, help='1: the target scaled to norm 1')
ap.add_argument('--out', default=''); ap.add_argument('--tag', default='')
a = ap.parse_args()

shape = (a.N,) * a.d
ranks = lambda r: ((min(r, a.N),) * a.d, (1,) + (r,) * (a.d - 1) + (1,))
np.random.seed(a.seed)
target = t3.TuckerTensorTrain.randn(shape, *ranks(a.true))
if a.decay:
    scale = (1.0 + np.arange(a.N)) ** (-a.decay)                       # diag(1/i^decay) on every mode
    target = t3.TuckerTensorTrain(tuple(B * scale for B in target.data[0]), target.data[1])
T_norm = float(target.norm())
if a.unit:
    target = target * (1.0 / T_norm); T_norm = float(target.norm())

rng = np.random.default_rng(1000 + a.data_seed)
unit = lambda W: [w / np.linalg.norm(w, axis=1, keepdims=True) for w in (rng.standard_normal((W, a.N)) for _ in range(a.d))]
ww = unit(a.W)
y_clean = np.asarray(target.apply(ww)); y = y_clean + a.noise * np.sqrt(np.mean(y_clean ** 2)) * rng.standard_normal(y_clean.shape)
ww_val = unit(a.Wval); y_val = np.asarray(target.apply(ww_val))
batch = fitting.ApplyBatch((), ww, y)
run_batch = batch.pack() if a.layout == 'uniform' else batch
rel = lambda X, vv, yy: float(np.linalg.norm(np.asarray(X.apply(vv)) - yy) / np.linalg.norm(yy))
field = lambda row, name: row[name] if isinstance(row, dict) else getattr(row, name)

ROW_FIELDS = ('objective', 'gnorm', 'g0norm', 'forcing_eta', 'cg_iters', 'cg_converged', 'cg_truncated', 'cg_resid', 'ls_steps',
              'alpha', 'slope', 'pHp', 'delta_f', 'rho', 'step_rel')
ladder = [int(s) for s in a.ladder.split(',')]
if a.start == 'zero':
    X = t3.TuckerTensorTrain.zeros(shape, *ranks(ladder[0]))
else:
    np.random.seed(77); X = t3.TuckerTensorTrain.randn(shape, *ranks(ladder[0]))
    X = X * (0.3 * T_norm / float(X.norm()))
for level in ladder:
    t0 = time.perf_counter()
    X0 = X.resize(shape, *ranks(level))
    x0 = ut3.UniformTuckerTensorTrain.from_t3(X0) if a.layout == 'uniform' else X0
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, run_batch, x0, max_newton=a.max_newton, gtol_rel=a.gtol,
                                    cg_maxiter=a.cg_maxiter, hessian=a.hessian, use_jit=bool(a.jit))
    X = x.to_t3() if a.layout == 'uniform' else x
    wall = time.perf_counter() - t0
    trunc = target.t3svd(max_tt_ranks=level, max_tucker_ranks=min(level, a.N))[0]
    rows = stats['history']
    line = dict(tag=a.tag, layout=a.layout, level=level, train=rel(X, ww, y), val=rel(X, ww_val, y_val),
                trunc=float((target - trunc).norm()) / T_norm, newton_steps=int(stats['newton_steps']),
                accepted=int(stats['newton_accepted']), stop=stats['stop_reason'],
                cg_total=int(sum(field(r, 'cg_iters') or 0 for r in rows)),
                g_ratio=float(field(rows[-1], 'gnorm') / field(rows[-1], 'g0norm')),
                f=[float(field(r, 'objective')) for r in rows], wall_s=wall, args=vars(a),
                rows=[{k: (None if field(r, k) is None else float(field(r, k))) for k in ROW_FIELDS} for r in rows])
    print('%-8s level %2d  train %.3e  val %.3e  trunc %.3e  newton %3d  cg %5d  |g|/|g0| %.1e  stop %-12s %6.1f s'
          % (a.layout, level, line['train'], line['val'], line['trunc'], line['newton_steps'], line['cg_total'],
             line['g_ratio'], line['stop'], wall), flush=True)
    if a.out:
        with open(a.out, 'a') as fh:
            fh.write(json.dumps(line) + '\n')
