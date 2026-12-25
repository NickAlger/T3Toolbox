"""V1: plan_within's account against the real peak of a fit, in two processes (plan, then run).

  python v1_plan_within.py plan --size large --kind apply --hessian exact --layout ragged --budget 16e9 --fraction 0.45 --out F
  python v1_plan_within.py run  (the same arguments): reads the plan's line in F, appends the run's line to F.run

--fraction: the batch alone takes this share of the budget (it sets the number of samples).
'run' = newton_cg(max_newton=3, use_jit=True) from the zero tensor with the plan and the chunks; its real peak is read right after.
Then, at the fitted point, one Hessian product (jitted model.hvp) is timed at B, B/2 and 2B.
"""
import argparse, dataclasses as dc, gc, json, sys, time
import numpy as np
import jax, jax.numpy as jnp
import problems as pb
import t3toolbox.manifold as t3m
import t3toolbox.fitting as fitting
import t3toolbox.optimizers as optimizers

ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=('plan', 'run'))
ap.add_argument('--size', default='medium'); ap.add_argument('--kind', default='apply', choices=('apply', 'jets'))
ap.add_argument('--hessian', default='gauss_newton'); ap.add_argument('--layout', default='ragged')
ap.add_argument('--budget', type=float, default=4e9); ap.add_argument('--fraction', type=float, default=0.45)
ap.add_argument('--out', default='results/v1.jsonl'); ap.add_argument('--times', type=int, default=1)
ap.add_argument('--multiple', type=int, default=0, help='round the samples down to a multiple of this (0: an odd number of samples)')
a = ap.parse_args()
case = {k: getattr(a, k) for k in ('size', 'kind', 'hessian', 'layout', 'budget', 'fraction')}
if a.multiple:
    case['fraction'] = '%g, W even' % a.fraction
W = int(round(a.fraction * a.budget / pb.bytes_per_sample(a.size, a.kind), -3)) + 7          # B does not divide it
if a.multiple:
    W = W // a.multiple * a.multiple

t0 = time.perf_counter()
batch = pb.make_batch(a.size, a.kind, W)
if a.layout == 'uniform':
    batch = batch.pack()
x0 = pb.as_layout(pb.zero_start(a.size), a.layout)
data_s = time.perf_counter() - t0

if a.mode == 'plan':
    x0, jbatch = x0.to_jax(), pb.on_device(batch)
    t0 = time.perf_counter()
    try:
        plan, B, account = fitting.plan_within(t3m.MANIFOLD, jbatch, x0, memory=a.budget, hessian=a.hessian)
        out = dict(B=B, hold=plan.hold, chunk_ndim=plan.chunk_ndim, account={k: int(v) for k, v in account.items()}, error=None)
    except ValueError as e:
        out = dict(B=None, hold=None, chunk_ndim=None, account=None, error=str(e))
    pb.write(a.out, **case, W=W, plan_s=time.perf_counter() - t0, data_s=data_s, **out)
    print(case, W, out, flush=True)
    sys.exit()

line = [l for l in map(json.loads, open(a.out)) if all(l[k] == v for k, v in case.items())][-1]
if line['error']:
    sys.exit('no plan: ' + line['error'])
plan, B = fitting.Plan(chunk_ndim=line['chunk_ndim'], hold=tuple(line['hold'])), line['B']
gc.collect()
before = pb.memory()
chunks = batch if B is None else batch.chunked(B)
t0 = time.perf_counter()
x, stats = optimizers.newton_cg(t3m.MANIFOLD, chunks, x0, max_newton=3, hessian=a.hessian, use_jit=True, plan=plan)
pb.ready(x.data[:2]); fit_s = time.perf_counter() - t0
after = pb.memory()
out = dict(W=W, B=B, hold=line['hold'], account=line['account'], real_peak=after['peak_bytes_in_use'], in_use_before=before['bytes_in_use'],
           peak_before=before['peak_bytes_in_use'], stats=after, fit_s=fit_s, rows=pb.rows_of(stats))
times = {}
if a.times and B is not None:
    hvp = jax.jit(lambda m, p: m.hvp(p))
    for size in (B, B // 2, 2 * B):
        if size > 2 * W:
            continue
        try:
            jb = pb.on_device(batch.chunked(size))
            model = fitting.local_model(t3m.MANIFOLD, jb, x, hessian=a.hessian, plan=plan).backend
            g = model.gradient
            times[size] = pb.timed(lambda: hvp(model, g))
        except Exception as e:                                           # out of memory at 2B: say so
            times[size] = dict(error=str(e)[:200])
        model = g = jb = None
        gc.collect()
pb.write(a.out + '.run', **case, **out, hvp_s=times)
print(case, W, B, 'pred %.3f GB  real %.3f GB  ratio %.3f' % (line['account']['total'] / 1e9, out['real_peak'] / 1e9,
      out['real_peak'] / line['account']['total']), {k: v.get('median') for k, v in times.items()}, flush=True)
