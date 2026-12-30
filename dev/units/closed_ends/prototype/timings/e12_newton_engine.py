"""The library's newton_cg under jax with use_jit on the engine copy (lib_engine), in one process for each setting: the time
and the compiling of a first run, of a later run, and of a run at other ranks with the same padded widths.
Usage: e12_newton_engine.py setting d N width rank W kind hessian      (setting: off | on)"""
import sys, time
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import t3toolbox.backend.algebra.ut3_constructors as ut3c
import t3toolbox.backend.algebra.ut3_masking as ut3m
import t3toolbox.backend.algebra.ut3_operations as ut3o
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.sampling.ut3_sampling as ut3s
assert 'close_ends_first' in bfit.Plan.__dataclass_fields__, 'this is not the engine copy'
setting = sys.argv[1]
d, N, width, rank, W = (int(a) for a in sys.argv[2:7])
kind, hessian = sys.argv[7], sys.argv[8]
rng = np.random.default_rng(0)
np.random.seed(0)
shape = (N,) * d
geom = bgeo.UT3ManifoldGeometryOps(shape)
ww = rng.standard_normal((d, W, N)) / np.sqrt(N)


def problem(rank):                                     # a target of this rank, its data, and a start, at the padded widths
    nn, rr = (rank,) * d, (1,) + (rank,) * (d - 1) + (1,)
    (Bt, Gt), masks = ut3c.ut3_corewise_randn(shape, nn, rr)
    target = ut3m.ut3_apply_masks((Bt, Gt), shape, masks)
    if kind == 'apply':
        y = ut3s.ut3_apply(target, ww)
        batch = bfit.ApplyBatch((), ww, y + 1e-3 * np.std(y) * rng.standard_normal(y.shape))
    else:
        y = ut3s.ut3_probe(target, ww)
        batch = bfit.ProbeBatch((), ww, y + 1e-3 * np.std(y) * rng.standard_normal(y.shape))
    cores, masks0 = ut3c.ut3_corewise_randn(shape, nn, rr)
    x0 = (ut3o.ut3_widened(cores, n=width, r=width), ut3m.ut3_widened_masks(masks0, n=width, r=width))
    return batch, x0


def run(plan, batch, x0):
    t = time.perf_counter()
    x, stats = bopt.newton_cg(geom, batch, x0, hessian=hessian, max_newton=5, plan=plan, use_jit=True, timing=True)
    return stats, time.perf_counter() - t


def line(label, stats, seconds):
    T = stats['timing']
    compile_total = sum(v or 0.0 for v in T['compile'].values()) if T['compile'] else float('nan')
    phases = {k: v for k, v in T['phases'].items() if v}
    cg = sum(row['cg_iters'] or 0 for row in stats['history'])
    print('  %-28s %6.1f s  compile %6.1f s  CG iterations %3d  per CG iteration %7.2f ms   final loss %.6e'
          % (label, seconds, compile_total, cg, 1e3 * (T['cg_per_iteration'] or float('nan')), stats['losses'][-1]))
    return phases, compile_total


print('d = %d, N = %d, padded widths n = r = %d, W = %d, %s, %s, close_ends_first %s' % (d, N, width, W, kind, hessian, setting))
first, other = problem(rank), problem(rank - 2)
plan = bfit.Plan(close_ends_first=setting == 'on')
line('first run (compiles)', *run(plan, *first))
best = None
for k in range(3):
    stats, seconds = run(plan, *first)
    if best is None or stats['timing']['cg_per_iteration'] < best[0]['timing']['cg_per_iteration']:
        best = (stats, seconds)
phases, _ = line('again (best of 3)', *best)
_, compiled = line('other ranks, same widths', *run(plan, *other))
print('     compile seconds at the new ranks: %.2f' % compiled)
