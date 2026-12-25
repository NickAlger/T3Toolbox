"""The compile ledger of a whole fit: a rank ladder with newton_cg on a synthetic target, as a user runs it today.

For each level it records the wall time, the number and the seconds of jax's compile events (jax.monitoring), and
the Newton steps. One process per run; one JSON line per level, appended to --out.

  python fit_ledger.py --d 6 --N 40 --true 6 --ladder 2,3,4,5,6 --W 20000 --pad level --jit 1 --out ledger.jsonl

--pad level : every level padded to its own ranks (what from_t3 does by default)
--pad max   : every level padded to the widths of the last level (ranks change, shapes do not)
--layout ragged : the ragged layer (no padding)
"""
import argparse, collections, json, socket, time
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.monitoring as monitoring

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
import t3toolbox.fitting as fitting

COUNT, SECONDS = collections.Counter(), collections.Counter()


def _listener(event, duration, **kw):
    name = event.rsplit('/', 1)[-1]
    COUNT[name] += 1
    SECONDS[name] += duration


monitoring.register_event_duration_secs_listener(_listener)

ap = argparse.ArgumentParser()
ap.add_argument('--d', type=int, default=4); ap.add_argument('--N', type=int, default=12)
ap.add_argument('--true', type=int, default=4); ap.add_argument('--ladder', default='2,3,4')
ap.add_argument('--W', type=int, default=2000); ap.add_argument('--noise', type=float, default=1e-3)
ap.add_argument('--pad', default='level', choices=('level', 'max')); ap.add_argument('--jit', type=int, default=1)
ap.add_argument('--layout', default='uniform', choices=('uniform', 'ragged'))
ap.add_argument('--dtype', default='float64'); ap.add_argument('--max_newton', type=int, default=15)
ap.add_argument('--out', default='ledger.jsonl'); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()

rng = np.random.default_rng(a.seed); np.random.seed(a.seed)
shape = (a.N,) * a.d
ranks = lambda r: ((min(r, a.N),) * a.d, (1,) + (r,) * (a.d - 1) + (1,))
target = t3.TuckerTensorTrain.randn(shape, *ranks(a.true))
ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in (rng.standard_normal((a.W, a.N)) for _ in range(a.d))]
y = np.asarray(target.apply(ww)); y = y + a.noise * np.sqrt(np.mean(y ** 2)) * rng.standard_normal(y.shape)
ww = [w.astype(a.dtype) for w in ww]; y = y.astype(a.dtype)
batch = fitting.ApplyBatch((), ww, y)
ladder = [int(s) for s in a.ladder.split(',')]
widths = dict(n=min(ladder[-1], a.N), r=ladder[-1])
run_batch = batch.pack() if a.layout == 'uniform' else batch

X = t3.TuckerTensorTrain.zeros(shape, *ranks(ladder[0]))
for level in ladder:
    COUNT.clear(); SECONDS.clear()
    t0 = time.perf_counter()
    X0 = X.resize(shape, *ranks(level))
    if a.layout == 'uniform':
        x0 = ut3.UniformTuckerTensorTrain.from_t3(X0, **(widths if a.pad == 'max' else {}))
    else:
        x0 = X0
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, run_batch, x0, max_newton=a.max_newton, use_jit=bool(a.jit))
    X = x.to_t3() if a.layout == 'uniform' else x
    jax.block_until_ready(jax.tree_util.tree_leaves(X.data))
    wall = time.perf_counter() - t0
    err = float(np.sqrt(np.mean((np.asarray(X.apply(ww)) - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
    line = dict(level=level, wall_s=wall, newton_steps=int(stats['newton_steps']), train_rel_err=err,
                events={k: [COUNT[k], SECONDS[k]] for k in sorted(COUNT)},
                args=vars(a), host=socket.gethostname(), device=str(jax.devices()[0]), jax=jax.__version__)
    with open(a.out, 'a') as f:
        f.write(json.dumps(line) + '\n')
    backend = [k for k in COUNT if 'backend_compile' in k]
    print('level %3d  wall %7.2f s  newton %2d  err %.2e  backend compiles %4d (%.2f s)  traces %4d (%.2f s)'
          % (level, wall, stats['newton_steps'], err, sum(COUNT[k] for k in backend), sum(SECONDS[k] for k in backend),
             sum(COUNT[k] for k in COUNT if 'trace' in k), sum(SECONDS[k] for k in SECONDS if 'trace' in k)), flush=True)
