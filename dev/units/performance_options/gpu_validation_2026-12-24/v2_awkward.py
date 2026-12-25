"""V2: what a user meets when he shards a batch: the ways to get it slightly wrong, and what the library says.  Four GPUs."""
import dataclasses as dc, time
import numpy as np
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import problems as pb
import t3toolbox.manifold as t3m, t3toolbox.fitting as fitting, t3toolbox.optimizers as optimizers

mesh = Mesh(np.array(jax.devices()), ('w',))
def split(m): return NamedSharding(mesh, PartitionSpec(*[None] * m, 'w'))
def put_all(batch, weight=True):
    s = split(len(batch.order))
    put = lambda v: [jax.device_put(b, s) for b in v] if isinstance(v, (list, tuple)) else jax.device_put(v, s)
    out = dc.replace(batch, sample=put(batch.sample), y=put(batch.y))
    return dc.replace(out, full_weight=put(batch.full_weight)) if weight and batch.full_weight is not None else out
x0 = pb.zero_start('medium', 4)
plan = fitting.Plan(chunk_ndim=1, mesh=mesh)
def attempt(name, make, start=x0, plan=plan):
    try:
        x, stats = optimizers.newton_cg(t3m.MANIFOLD, make(), start, max_newton=3, use_jit=True, plan=plan)
        print('\n## %s: runs, objectives %s' % (name, ['%.10e' % r['objective'] for r in pb.rows_of(stats)]), flush=True)
    except Exception as e:
        print('\n## %s: %s\n%s' % (name, type(e).__name__, str(e)[:700]), flush=True)

flat = pb.make_batch('medium', 'apply', 40000)
jets = pb.make_batch('medium', 'jets', 8000)
attempt('one device, no mesh (the reference)', lambda: pb.on_device(flat.chunked(1000)), plan=fitting.Plan(chunk_ndim=1))
attempt('as documented (A = 40)', lambda: put_all(flat.chunked(1000)))
attempt('padding, the full weight split too (B = 1100, A = 37 -> not a multiple of 4)', lambda: put_all(flat.chunked(1100)))
attempt('padding, B = 1024, A = 40, weight split', lambda: put_all(flat.chunked(1024)))
attempt('padding, B = 1024, weight forgotten (numpy)', lambda: put_all(flat.chunked(1024), weight=False))
attempt('numpy batch, nothing split', lambda: flat.chunked(1000))
attempt('jax batch on one GPU, nothing split', lambda: pb.on_device(flat.chunked(1000)))
attempt('split along the chunk axis instead of the first', lambda: dc.replace(flat.chunked(1000), sample=[
    jax.device_put(w, NamedSharding(mesh, PartitionSpec(None, 'w'))) for w in flat.chunked(1000).sample],
    y=jax.device_put(flat.chunked(1000).y, NamedSharding(mesh, PartitionSpec(None, 'w')))))
attempt('flat batch W = (40000,) split, no chunks', lambda: put_all(flat), plan=fitting.Plan(mesh=mesh))
attempt('jets, one device', lambda: pb.on_device(jets.chunked(500)), plan=fitting.Plan(chunk_ndim=1))
attempt('jets as documented', lambda: put_all(jets.chunked(500)))
attempt('jets, chunked by the split array itself: split first, then chunk', lambda: put_all(flat).chunked(1000))
attempt('uniform: pack, chunk, split the .sample PackedVectors by device_put with (None, w)', lambda: dc.replace(
    flat.pack().chunked(1000), sample=jax.device_put(flat.pack().chunked(1000).sample, split(1)),
    y=jax.device_put(flat.chunked(1000).y, split(0))), start=pb.as_layout(x0, 'uniform'))
attempt('uniform, one device', lambda: pb.on_device(flat.pack().chunked(1000)), start=pb.as_layout(x0, 'uniform'),
        plan=fitting.Plan(chunk_ndim=1))
attempt('forgetting mesh= in the plan, batch split', lambda: put_all(flat.chunked(1000)), plan=fitting.Plan(chunk_ndim=1))
try:
    b = pb.on_device(flat); print('\n## plan_within with a mesh in the plan:', fitting.plan_within(t3m.MANIFOLD, b, x0.to_jax(), 4e9, plan=fitting.Plan(mesh=mesh))[1:])
except Exception as e:
    print('\n## plan_within with a mesh in the plan: %s\n%s' % (type(e).__name__, str(e)[:700]))
