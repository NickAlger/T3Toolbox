"""M4, the difference: at which part of the fit the device's peak grows. Prints it after each part of a Newton step (blocked until ready).

  python m4_trace.py --size large --hessian exact --layout ragged --W 196608 --B 8192 [--hold_none 1]
"""
import argparse
import jax
import problems as pb
import t3toolbox.manifold as t3m, t3toolbox.fitting as fitting, t3toolbox.optimizers as optimizers
import t3toolbox.backend.optimization.fitting as bfit, t3toolbox.backend.optimization.optimizers as bopt, t3toolbox.backend.optimization.geometry as bgeo
ap = argparse.ArgumentParser(); ap.add_argument('--size', default='large'); ap.add_argument('--kind', default='jets'); ap.add_argument('--hessian', default='exact')
ap.add_argument('--layout', default='ragged'); ap.add_argument('--W', type=int, default=196608); ap.add_argument('--B', type=int, default=8192)
ap.add_argument('--hold_none', type=int, default=0); ap.add_argument('--max_newton', type=int, default=3); a = ap.parse_args()
top, row = [0], [0]
def said(label, out):
    leaves = [v for v in jax.tree_util.tree_leaves(out) if isinstance(v, jax.Array)]
    if any(isinstance(v, jax.core.Tracer) for v in leaves): return out
    pb.ready(leaves); m = pb.memory()
    if m['peak_bytes_in_use'] > top[0] + 1e6:
        top[0] = m['peak_bytes_in_use']
        print('row %d %-34s live arrays %7.3f  in use %7.3f  peak %7.3f GB  largest allocation %7.3f' % (row[0], label, sum(v.nbytes for v in jax.live_arrays()) / 1e9, m['bytes_in_use'] / 1e9,
              top[0] / 1e9, m['largest_alloc_size'] / 1e9), flush=True)
    return out
def wrap(module, name, label):
    plain = getattr(module, name)
    setattr(module, name, lambda *args, **kw: said(label(args), plain(*args, **kw)))
wrap(bfit, 'fit_variables', lambda a: 'engine: %s' % (a[2],)); wrap(bopt, '_cg_solve', lambda a: 'CG'); wrap(bopt, '_prepare_jit_inputs', lambda a: 'inputs moved')
wrap(bgeo, '_member', lambda a: 'member %s' % a[2]); wrap(bfit, '_scored', lambda a: 'the objective at a point')
for name in ('_objective_resolution', '_initial_radius', '_resolve_g0_reference'): wrap(bopt, name, lambda a, name=name: name)
plain_program = bopt._one_program
bopt._one_program = lambda compiled, fn: (lambda *args, **kw: said('program ' + fn.__name__, plain_program(compiled, fn)(*args, **kw)))
batch = pb.make_batch(a.size, a.kind, a.W); batch = (batch.pack() if a.layout == 'uniform' else batch).chunked(a.B)
plan = fitting.Plan(chunk_ndim=1, **(dict(hold=()) if a.hold_none else {}))
def after(info): row[0] += 1; print('row done: cg %s accepted %s' % (info.cg_iters, info.tr_accepted), flush=True)
optimizers.newton_cg(t3m.MANIFOLD, batch, pb.as_layout(pb.zero_start(a.size), a.layout), max_newton=a.max_newton, hessian=a.hessian, use_jit=True, plan=plan, callback=after)
