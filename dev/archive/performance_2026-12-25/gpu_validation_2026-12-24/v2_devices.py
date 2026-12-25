"""V2: the same fit on one GPU and split over four.  Needs the four GPUs visible.

  XLA_PYTHON_CLIENT_MEM_FRACTION=.95 python v2_devices.py --kind apply --hessian gauss_newton --W 4194304 --B 16384 --devices 4
"""
import argparse, dataclasses as dc, gc, time
import numpy as np
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import problems as pb
import t3toolbox.manifold as t3m
import t3toolbox.fitting as fitting
import t3toolbox.optimizers as optimizers

ap = argparse.ArgumentParser()
ap.add_argument('--size', default='large'); ap.add_argument('--kind', default='apply'); ap.add_argument('--hessian', default='gauss_newton')
ap.add_argument('--W', type=int, default=2 ** 22); ap.add_argument('--B', type=int, default=2 ** 14)
ap.add_argument('--devices', type=int, default=4); ap.add_argument('--max_newton', type=int, default=6)
ap.add_argument('--out', default='results/v2.jsonl'); a = ap.parse_args()

batch = pb.make_batch(a.size, a.kind, a.W).chunked(a.B)
make_peaks = [pb.memory(i)['peak_bytes_in_use'] for i in range(a.devices)]
t = time.perf_counter()
if a.devices == 1:
    mesh, batch = None, pb.on_device(batch)
else:
    mesh = Mesh(np.array(jax.devices()[:a.devices]), ('w',))
    split = NamedSharding(mesh, PartitionSpec(*[None] * len(batch.order), 'w'))
    put = lambda v: None if v is None else [jax.device_put(b, split) for b in v] if isinstance(v, (list, tuple)) else jax.device_put(v, split)
    batch = dc.replace(batch, sample=put(batch.sample), y=put(batch.y), full_weight=put(batch.full_weight))
pb.ready(batch); put_s = time.perf_counter() - t
gc.collect()
plan = fitting.Plan(chunk_ndim=1, mesh=mesh)
x0 = pb.zero_start(a.size)
fits = []
for _ in range(2):                                                         # the first compiles, the second is warm
    stamps = []
    t = time.perf_counter()
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=a.max_newton, hessian=a.hessian, use_jit=True, plan=plan,
                                    callback=lambda info: stamps.append(time.perf_counter()))
    pb.ready(x.data[:2])
    fits.append(dict(wall=time.perf_counter() - t, between_rows=list(np.diff(stamps)), rows=pb.rows_of(stats)))
stats_mem = [pb.memory(i) for i in range(a.devices)]
model = fitting.local_model(t3m.MANIFOLD, batch, x, hessian=a.hessian, plan=plan).backend
g = model.gradient
hvp = jax.jit(lambda m, p: m.hvp(p))
hvp_s = pb.timed(lambda: hvp(model, g), 11)
build_s = pb.timed(lambda: fitting.local_model(t3m.MANIFOLD, batch, x, hessian=a.hessian, plan=plan).backend.gradient, 5)
pb.write(a.out, **vars(a), put_s=put_s, make_peaks=make_peaks, fits=fits, hvp_s=hvp_s, build_gradient_s=build_s,
         peaks=[m['peak_bytes_in_use'] for m in stats_mem])
print(a.kind, a.hessian, a.devices, 'hvp', hvp_s['median'], 'build+gradient', build_s['median'], 'walls', [f['wall'] for f in fits],
      'peaks GB', [round(m['peak_bytes_in_use'] / 1e9, 2) for m in stats_mem], '\n', [r['objective'] for r in fits[1]['rows']],
      [r['cg_iters'] for r in fits[1]['rows']], flush=True)
