"""V1, the difference: at which call of the fit the device's peak grows.  Reruns the fit of one V1 line and prints, after each engine
query (fit_variables), CG solve and move to the device, the memory in use and the peak, where the peak grew.

  python v1_trace.py --size large --kind apply --hessian gauss_newton --layout uniform --budget 16e9
"""
import argparse, json, gc
import jax
import problems as pb
import t3toolbox.manifold as t3m, t3toolbox.fitting as fitting, t3toolbox.optimizers as optimizers
import t3toolbox.backend.optimization.fitting as bfit, t3toolbox.backend.optimization.optimizers as bopt

ap = argparse.ArgumentParser()
for k, v in dict(size='large', kind='apply', hessian='gauss_newton', layout='uniform').items(): ap.add_argument('--' + k, default=v)
ap.add_argument('--budget', type=float, default=16e9); ap.add_argument('--fraction', type=float, default=.45); a = ap.parse_args()
l = [l for l in map(json.loads, open('results/v1.jsonl')) if all(l[k] == v for k, v in vars(a).items())][-1]
top, account = [0], l['account']
def wrap(module, name, label):
    plain = getattr(module, name)
    def new(*args, **kw):
        out = plain(*args, **kw)
        leaves = jax.tree_util.tree_leaves(out)
        if not any(isinstance(v, jax.core.Tracer) for v in leaves):
            pb.ready(leaves); m = pb.memory()
            if m['peak_bytes_in_use'] > top[0] + 1e6:
                top[0] = m['peak_bytes_in_use']
                live = sum(v.nbytes for v in jax.live_arrays())            # what the arrays hold; 'in use' has the allocator's slack too
                print('%-46s live arrays %7.3f  in use %7.3f  peak %7.3f GB' % (label(args, kw), live / 1e9, m['bytes_in_use'] / 1e9, top[0] / 1e9), flush=True)
        return out
    setattr(module, name, new)
def label_fit(args, kw):
    layout = 'point' if len(args[0]) in (2,) or args[0].__class__ is tuple and len(args[0]) == 4 and isinstance(args[0][2], tuple) else 'frame'
    return 'fit_variables %s %s' % (args[2] if len(args) > 2 else kw['want'], layout)
wrap(bfit, 'fit_variables', label_fit); wrap(bopt, '_cg_solve', lambda a, k: 'CG solve'); wrap(bopt, '_prepare_jit_inputs', lambda a, k: 'inputs moved to the device')
batch = pb.make_batch(a.size, a.kind, l['W']); batch = batch.pack() if a.layout == 'uniform' else batch
batch = batch if l['B'] is None else batch.chunked(l['B'])
print(vars(a), {k: round(v / 1e9, 3) for k, v in account.items()}, 'after the data: in use, peak', [pb.memory()[k] / 1e9 for k in ('bytes_in_use', 'peak_bytes_in_use')])
optimizers.newton_cg(t3m.MANIFOLD, batch, pb.as_layout(pb.zero_start(a.size), a.layout), max_newton=3, hessian=a.hessian, use_jit=True,
                     plan=fitting.Plan(chunk_ndim=l['chunk_ndim'], hold=tuple(l['hold'])))
