"""measured_plan on the "large" problems of gpu_validation_2026-12-24/problems.py, against plan_within's plan.

  python measured_plan_gpu.py                       every case, each step in a process of its own
  python measured_plan_gpu.py --size small --budgets 2e8      a trial on a small machine
  python measured_plan_gpu.py --step search|within|measured --kind .. --layout .. --budget ..      one step of one case

'search' calls measured_plan and prints its table; 'within' and 'measured' then time the product under the plan it started from and under the
one it returned. The cases: applies with the Gauss-Newton product, and probes with first-order jets with the exact one; ragged and uniform. The
batch alone takes --fraction of the budget. It stays in host memory, so one copy, the chunked one, is on the device. Lines go to --out (JSONL).
"""
import argparse, dataclasses as dc, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
HESSIAN = {'apply': 'gauss_newton', 'jets': 'exact'}

ap = argparse.ArgumentParser()
ap.add_argument('--step', choices=('search', 'within', 'measured')); ap.add_argument('--size', default='large')
ap.add_argument('--kind', choices=tuple(HESSIAN)); ap.add_argument('--layout', choices=('ragged', 'uniform'))
ap.add_argument('--budget', type=float); ap.add_argument('--budgets', type=float, nargs='+', default=[16e9, 60e9])
ap.add_argument('--pairs', type=int, default=0); ap.add_argument('--fraction', type=float, default=0.3); ap.add_argument('--out', default='measured_plan.jsonl')
a = ap.parse_args()

if a.step is None:
    for budget in a.budgets:
        for kind in HESSIAN:
            for layout in ('ragged', 'uniform'):
                for step in ('search', 'within', 'measured'):
                    done = subprocess.run([sys.executable, os.path.abspath(__file__), '--step', step, '--size', a.size, '--kind', kind,
                                           '--layout', layout, '--budget', repr(budget), '--fraction', repr(a.fraction), '--out', a.out])
                    if done.returncode:
                        print('FAILED:', step, kind, layout, budget, flush=True)
                        break
    sys.exit()

import jax
jax.config.update('jax_enable_x64', True)
import problems as pb
import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m

case = dict(size=a.size, kind=a.kind, hessian=HESSIAN[a.kind], layout=a.layout, budget=a.budget, fraction=a.fraction, pairs=a.pairs)
unit = 65536 if a.size == 'large' else 1024
W = max(1, int(a.fraction * a.budget / pb.bytes_per_sample(a.size, a.kind)) // unit) * unit         # whole chunks: no padding
batch = pb.make_batch(a.size, a.kind, W)
batch = batch.pack() if a.layout == 'uniform' else batch
x = pb.as_layout(pb.make_target(a.size, seed=1), a.layout).to_jax()                                  # a point of full rank, not the target

if a.step == 'search':
    import t3toolbox.backend.optimization.fitting as fb
    began, count, plain = time.perf_counter(), [0], fb._product_seconds
    def timed_and_said(model, *rest):                          # one line per candidate as it is timed: where a search is when it is stopped
        seconds = plain(model, *rest)
        count[0] += 1
        print('  at %6.0f s: candidate %d, %.2f ms, pairs %s' % (time.perf_counter() - began, count[0], 1e3 * seconds, dict(model.plan.first_pairs)), flush=True)
        return seconds
    fb._product_seconds = timed_and_said
    compiles = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda event, seconds, **kw: compiles.append(seconds) if event == '/jax/core/compile/backend_compile_duration' else None)
    t = time.perf_counter()
    plan, B, table = fitting.measured_plan(t3m.MANIFOLD, batch, x, a.budget, hessian=HESSIAN[a.kind], pairs=bool(a.pairs))
    seconds = time.perf_counter() - t
    start = fitting.plan_within(t3m.MANIFOLD, batch, x, a.budget, hessian=HESSIAN[a.kind])[:2]
    print('\n%s\nW = %d: %.0f s, %d compiles taking %.0f s' % (case, W, seconds, len(compiles), sum(compiles)))
    for row in table:
        print('  %-14s %-60s %9.2f ms %7.2f GB  %s' % (row['setting'], row['value'], 1e3 * row['seconds'], row['memory'] / 1e9,
                                                      'kept' if row['kept'] else ''), flush=True)
    as_data = lambda plan, B: dict(B=B, chunk_ndim=plan.chunk_ndim, over_orders=plan.over_orders, sites_at_once=plan.sites_at_once, hold=plan.hold,
                                   first_pairs=dict(plan.first_pairs))
    pb.write(a.out, step='search', **case, W=W, seconds=seconds, compiles=len(compiles), compile_seconds=sum(compiles), table=table,
             within=as_data(*start), measured=as_data(plan, B))
    sys.exit()

searched = [line for line in map(json.loads, open(a.out)) if line['step'] == 'search' and all(line[k] == v for k, v in case.items())][-1]
settings = dict(searched[a.step])
B = settings.pop('B')
settings['hold'] = tuple(settings['hold'])
settings['first_pairs'] = {k: tuple(v) for k, v in settings['first_pairs'].items()}
batch = pb.on_device(batch if B is None else batch.chunked(B))
model = fitting.local_model(t3m.MANIFOLD, batch, x, hessian=HESSIAN[a.kind], plan=fitting.Plan(**settings)).backend
p = model.riesz(model.gradient)
product = jax.jit(lambda model, p: model.hvp(p))
times = pb.timed(lambda: product(model, p))
memory = jax.local_devices()[0].memory_stats() or {}                                                # none on a CPU
pb.write(a.out, step=a.step, **case, W=W, B=B, plan=settings, peak=memory.get('peak_bytes_in_use'), **times)
print('  under the plan of %-9s B = %s: %.2f ms (%.2f to %.2f)' % (a.step + ',', B, *(1e3 * times[k] for k in ('median', 'min', 'max'))), flush=True)
