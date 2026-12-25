"""V1, the difference: which program of a fit takes more than the account's queries.  XLA's own figures (scratch, value) for
the three queries of plan_within and for the CG solve the optimizer compiles around the product, under the plan of one V1 line.

  python v1_where.py --line 0 --src results/v1.jsonl
"""
import argparse, json
import jax, jax.numpy as jnp
import problems as pb
import t3toolbox.manifold as t3m, t3toolbox.fitting as fitting
import t3toolbox.backend.optimization.optimizers as bopt

ap = argparse.ArgumentParser(); ap.add_argument('--line', type=int, default=0); ap.add_argument('--src', default='results/v1.jsonl')
a = ap.parse_args()
l = [json.loads(s) for s in open(a.src)][a.line]
B, W = l['B'] or 4096, 2 * (l['B'] or 4096)                                 # two chunks: scratch depends on B, not on W
batch = pb.make_batch(l['size'], l['kind'], W - 1)
batch = pb.on_device((batch.pack() if l['layout'] == 'uniform' else batch).chunked(B))
x0 = pb.as_layout(pb.make_target(l['size'], 1), l['layout']).to_jax()
plan = fitting.Plan(chunk_ndim=1, hold=tuple(l['hold']))
model = fitting.local_model(t3m.MANIFOLD, batch, x0, hessian=l['hessian'], plan=plan).backend
g = model.gradient
def show(name, fn, *args):
    m = jax.jit(fn).lower(*args).compile().memory_analysis()
    print('%-10s scratch %8.1f MB  value %8.1f MB  arguments %8.1f MB' % (name, m.temp_size_in_bytes / 1e6, m.output_size_in_bytes / 1e6,
                                                                         m.argument_size_in_bytes / 1e6), flush=True)
print({k: l[k] for k in ('size', 'kind', 'hessian', 'layout', 'B', 'hold')}, 'working in the account %.1f MB' % (l['account']['working'] / 1e6))
show('product', lambda m, p: m.hvp(p), model, g)
show('gradient', lambda m: m.gradient, model)
show('cg', lambda m, r: bopt._cg_core(m, r, 1e-3, 50, True, 1.0), model, g)
