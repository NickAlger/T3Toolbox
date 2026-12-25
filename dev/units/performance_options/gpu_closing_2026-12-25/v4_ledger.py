"""V4: the compile ledger of a whole fit through a rank ladder (after design_session_2026-12/harness/fit_ledger.py).

  python v4_ledger.py --ladder medium --layout ragged --chunk 0 --out results/v4.jsonl
--chunk 0: the default plan. --chunk B: Plan(chunk_ndim=1) with batch.chunked(B); B = the number of samples gives one chunk, i.e.
           today's contraction sizes with one compiled program per engine call.
Each level is fitted TWICE from the same start: the first run has the compiles, the second is the steady state.
"""
import argparse, collections, json, time
import numpy as np
import jax, jax.monitoring as monitoring
import problems as pb
import t3toolbox.manifold as t3m
import t3toolbox.fitting as fitting
import t3toolbox.optimizers as optimizers

COUNT, SECONDS = collections.Counter(), collections.Counter()
def listener(event, duration, **kw):
    name = event.rsplit('/', 1)[-1]; COUNT[name] += 1; SECONDS[name] += duration
monitoring.register_event_duration_secs_listener(listener)

LADDERS = {'small': ((2, 3, 4, 5, 6), 20000), 'medium': ((2, 4, 6, 8), 200000), 'large': ((4, 8, 12, 16), 1000000)}
ap = argparse.ArgumentParser()
ap.add_argument('--ladder', default='small', choices=tuple(LADDERS)); ap.add_argument('--layout', default='ragged')
ap.add_argument('--chunk', type=int, default=0); ap.add_argument('--compiled', type=int, default=1); ap.add_argument('--max_newton', type=int, default=15)
ap.add_argument('--out', default='results/v4.jsonl'); a = ap.parse_args()
levels, W = LADDERS[a.ladder]; d, N, _ = pb.SIZES[a.ladder]

flat = pb.make_batch(a.ladder, 'apply', W)
batch = flat.pack() if a.layout == 'uniform' else flat
plan = None
if a.chunk:
    batch, plan = batch.chunked(a.chunk), fitting.Plan(chunk_ndim=1)
if not a.compiled:
    plan = fitting.Plan(chunk_ndim=1 if a.chunk else None, compiled=False)
batch = pb.on_device(batch)
X = pb.zero_start(a.ladder, levels[0])

def fit(x0):
    COUNT.clear(); SECONDS.clear()
    t = time.perf_counter()
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=a.max_newton, use_jit=True, plan=plan)
    pb.ready(x.data[:2])
    wall = time.perf_counter() - t
    pick = lambda word: [sum(COUNT[k] for k in COUNT if word in k), sum(SECONDS[k] for k in SECONDS if word in k)]
    return x, stats, dict(wall=wall, compiles=pick('backend_compile'), traces=pick('trace_duration'), lowering=pick('mlir'))

for level in levels:
    X0 = X.resize((N,) * d, *pb.ranks(level, d, N))
    x0 = pb.as_layout(X0, a.layout).to_jax()
    x, stats, cold = fit(x0)
    _, stats2, warm = fit(x0)
    X = (x.to_t3() if a.layout == 'uniform' else x).to_numpy()
    r = X.apply(flat.sample) - flat.y                              # in numpy: it leaves the device's peak alone
    err = float(np.linalg.norm(r) / np.linalg.norm(flat.y))
    rows, rows2 = pb.rows_of(stats), pb.rows_of(stats2)
    pb.write(a.out, ladder=a.ladder, layout=a.layout, chunk=a.chunk, compiled=a.compiled, level=level, W=W, cold=cold, warm=warm, train=err,
             newton=int(stats['newton_steps']), newton_warm=int(stats2['newton_steps']), stop=stats['stop_reason'],
             cg=sum(r['cg_iters'] or 0 for r in rows), cg_warm=sum(r['cg_iters'] or 0 for r in rows2),
             peak=pb.memory()['peak_bytes_in_use'], rows=rows)
    print('%s %s compiled %d chunk %d level %d  cold %.1f s (%d compiles, %.1f s)  warm %.2f s (%d compiles)  newton %d cg %d  err %.3e'
          % (a.ladder, a.layout, a.compiled, a.chunk, level, cold['wall'], *cold['compiles'], warm['wall'], warm['compiles'][0],
             stats['newton_steps'], sum(r['cg_iters'] or 0 for r in rows), err), flush=True)
