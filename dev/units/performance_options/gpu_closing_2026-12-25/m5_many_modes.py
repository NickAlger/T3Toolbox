"""M5: a ragged fit with many modes: d modes of size 12, ranks 3, from the zero tensor; Gauss-Newton, use_jit=True.

  python m5_many_modes.py --kind jets --d 32 --compiled 1 --out results/m5.jsonl
"""
import argparse, collections, time
import numpy as np
import jax
import problems as pb
import t3toolbox.manifold as t3m, t3toolbox.fitting as fitting, t3toolbox.optimizers as optimizers
import t3toolbox.tucker_tensor_train as t3
ap = argparse.ArgumentParser(); ap.add_argument('--kind', default='jets'); ap.add_argument('--d', type=int, default=32)
ap.add_argument('--compiled', type=int, default=1); ap.add_argument('--W', type=int, default=3000); ap.add_argument('--max_newton', type=int, default=4)
ap.add_argument('--start', default='zero'); ap.add_argument('--out', default='results/m5.jsonl'); a = ap.parse_args()
COUNT, SECONDS = collections.Counter(), collections.Counter()
def listener(event, duration, **kw): name = event.rsplit('/', 1)[-1]; COUNT[name] += 1; SECONDS[name] += duration
jax.monitoring.register_event_duration_secs_listener(listener)
d, N, r = a.d, 12, 3
np.random.seed(0)
def random_point():
    x = t3.TuckerTensorTrain.randn((N,) * d, *pb.ranks(r, d, N))
    x = t3.TuckerTensorTrain(tuple(B * ((1.0 + np.arange(N)) ** -2.0) for B in x.data[0]), x.data[1])
    return x * (1.0 / float(x.norm()))
target = random_point()
ww = pb.unit_vectors(a.W, d, N, 1000); rng = np.random.default_rng(3000)
noisy = lambda y: y + 1e-3 * np.sqrt(np.mean(y ** 2)) * rng.standard_normal(y.shape)
if a.kind == 'jets':
    ww = [np.stack(two) for two in zip(ww, pb.unit_vectors(a.W, d, N, 2000))]
    batch = fitting.ProbeBatch((1,), ww, [np.stack([noisy(s) for s in y]) for y in target.probe(ww, (1,))])
else:
    batch = fitting.ApplyBatch((), ww, noisy(target.apply(ww)))
batch = pb.on_device(batch)
x0 = (t3.TuckerTensorTrain.zeros((N,) * d, *pb.ranks(r, d, N)) if a.start == 'zero' else random_point()).to_jax()
runs = []
for _ in range(3):
    COUNT.clear(); SECONDS.clear(); t = time.perf_counter()
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=a.max_newton, use_jit=True, plan=fitting.Plan(compiled=bool(a.compiled)))
    pb.ready(x.data[:2]); wall = time.perf_counter() - t
    total = lambda C, word: sum(C[k] for k in C if word in k)
    runs.append(dict(wall=wall, compiles=total(COUNT, 'backend_compile'), compile_s=total(SECONDS, 'backend_compile'),
                     trace_s=total(SECONDS, 'trace_duration'), lower_s=total(SECONDS, 'mlir')))
rows = pb.rows_of(stats)
pb.write(a.out, **vars(a), runs=runs, rows=rows, newton=int(stats['newton_steps']), stop=stats['stop_reason'], peak=pb.memory()['peak_bytes_in_use'])
print(a.kind, 'd', d, 'compiled', a.compiled, runs, 'newton', stats['newton_steps'], stats['stop_reason'], [r['objective'] for r in rows], [r['cg_iters'] for r in rows], flush=True)
